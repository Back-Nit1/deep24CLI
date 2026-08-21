/**
 * Context assembly and compaction.
 *
 * Request assembly is always: `system prompt + latest summary + verbatim tail`.
 *
 * Compaction is **anchored and incremental**: each pass takes the previous summary
 * plus only the span about to be evicted, and extends it. It never re-summarizes
 * the whole history. Repeatedly summarizing a summary compounds drift — the
 * detail stated at turn 12 survives one pass, blurs at pass two, and is gone by
 * pass five. Anchoring means the old summary text is carried forward as input, so
 * a fact only decays if the summarizer actively drops it.
 *
 * The failure mode we are designing against is amnesia: losing *what we decided
 * and why*. That is what the SUMMARY_INSTRUCTIONS below are for, and what
 * `test/compact.test.ts` checks across 200 turns.
 */

import type { Store } from './store.js';
import type { ModelClient, ModelMessage, ModelRequest } from './model.js';
import { DEFAULT_SUMMARY_MODEL } from './model.js';
import type { Turn } from './types.js';
import {
  MESSAGE_OVERHEAD_TOKENS,
  compactAtTokens,
  countText,
  inputBudget,
  shouldCompact,
  type BudgetConfig,
} from './tokens.js';

/** Consecutive summarizer failures after which we stop trying. PROMPT.md §4.3. */
export const CIRCUIT_BREAKER_THRESHOLD = 3;

export const SUMMARY_INSTRUCTIONS = `You maintain a running summary of a long engineering session.

You are given the PRIOR SUMMARY and only the NEW TURNS that are about to be dropped
from the verbatim transcript. Extend the prior summary to cover the new turns.

Rules:
- Preserve everything in the prior summary that is still true. Do not re-summarize it,
  do not compress it further, and do not drop facts because they seem old.
- Preserve, above all else: stated goals and constraints; decisions made and decisions
  rejected (with the reason); files and artifacts touched; unresolved questions; and the
  current next step.
- Drop: pleasantries, restatements, and reasoning that led to a decision already recorded.
- Write plain declarative lines. No preamble, no headings, no commentary about summarizing.`;

export interface AssembledContext {
  system: string;
  messages: ModelMessage[];
  /** Estimated tokens this request would send. */
  estimatedTokens: number;
  /** upToSeq of the summary included, or null when none was. */
  summaryUpToSeq: number | null;
  /** seq of the oldest verbatim turn included, or null when none. */
  firstVerbatimSeq: number | null;
  /**
   * True when the tail had to be cut to fit the hard input budget — the degraded
   * path. Turns were dropped without being summarized; the caller must surface it.
   */
  truncated: boolean;
}

export type CompactionOutcome =
  | { kind: 'not_needed'; estimatedTokens: number }
  | { kind: 'nothing_to_evict'; estimatedTokens: number }
  | { kind: 'compacted'; upToSeq: number; evicted: number; beforeTokens: number; afterTokens: number }
  | { kind: 'failed'; error: Error; consecutiveFailures: number; breakerOpen: boolean };

export interface CompactorOptions {
  store: Store;
  budget: BudgetConfig;
  summarizer: ModelClient;
  systemPrompt: string;
  summaryModel?: string;
  /** Max tokens for the summarizer's own reply. */
  summaryMaxTokens?: number;
  onEvent?: (event: CompactionEvent) => void;
}

export interface CompactionEvent {
  type: 'compaction_start' | 'compaction_done' | 'compaction_failed' | 'breaker_open' | 'truncated';
  sessionId: string;
  detail: Record<string, unknown>;
}

export class Compactor {
  private readonly store: Store;
  private readonly summarizer: ModelClient;
  private readonly summaryModel: string;
  private readonly summaryMaxTokens: number;
  private readonly onEvent: (event: CompactionEvent) => void;
  readonly budget: BudgetConfig;
  readonly systemPrompt: string;

  /** Consecutive failures per session. Reset on any success. */
  private failures = new Map<string, number>();

  constructor(opts: CompactorOptions) {
    this.store = opts.store;
    this.budget = opts.budget;
    this.summarizer = opts.summarizer;
    this.systemPrompt = opts.systemPrompt;
    this.summaryModel = opts.summaryModel ?? DEFAULT_SUMMARY_MODEL;
    this.summaryMaxTokens = opts.summaryMaxTokens ?? 4_000;
    this.onEvent = opts.onEvent ?? (() => {});
  }

  /** True once the breaker has tripped for this session. */
  isBreakerOpen(sessionId: string): boolean {
    return (this.failures.get(sessionId) ?? 0) >= CIRCUIT_BREAKER_THRESHOLD;
  }

  consecutiveFailures(sessionId: string): number {
    return this.failures.get(sessionId) ?? 0;
  }

  /**
   * Build the next request. Only the summary and the turns after it are read from
   * disk — never the whole session. If the result would still overflow the hard
   * input budget, the oldest verbatim turns are dropped and `truncated` is set.
   */
  assemble(sessionId: string): AssembledContext {
    const summary = this.store.latestSummary(sessionId);
    const covered = summary?.upToSeq ?? 0;
    const lastSeq = this.store.stats(sessionId).lastSeq;

    const system = renderSystem(this.systemPrompt, summary?.content ?? null);
    const systemTokens = countText(system);

    let turns = this.store.turnsInRange(sessionId, covered + 1, lastSeq);
    const hardCap = inputBudget(this.budget) - systemTokens;
    let truncated = false;

    if (tokensOf(turns) > hardCap) {
      // Degraded path: hard truncation of the oldest turns. Only reachable when
      // the summarizer is broken or the tail alone exceeds the window.
      const kept: Turn[] = [];
      let running = 0;
      for (let i = turns.length - 1; i >= 0; i--) {
        const t = turns[i]!;
        const cost = t.tokenCount + MESSAGE_OVERHEAD_TOKENS;
        if (kept.length > 0 && running + cost > hardCap) break;
        kept.push(t);
        running += cost;
      }
      kept.reverse();
      truncated = kept.length < turns.length;
      turns = kept;
      if (truncated) {
        this.onEvent({
          type: 'truncated',
          sessionId,
          detail: { dropped: lastSeq - covered - kept.length, hardCap },
        });
      }
    }

    const messages = turns.map(toModelMessage);
    return {
      system,
      messages,
      estimatedTokens: systemTokens + tokensOf(turns),
      summaryUpToSeq: summary?.upToSeq ?? null,
      firstVerbatimSeq: turns[0]?.seq ?? null,
      truncated,
    };
  }

  /** Would the next request cross the threshold? */
  needsCompaction(context: AssembledContext): boolean {
    return shouldCompact(context.estimatedTokens, this.budget);
  }

  get compactAt(): number {
    return compactAtTokens(this.budget);
  }

  /**
   * Compact if the assembled context is over threshold.
   *
   * Keeps the newest `verbatimTailTokens` worth of turns raw and folds everything
   * between the current summary and that tail into an extended summary.
   */
  async compactIfNeeded(sessionId: string, signal?: AbortSignal): Promise<CompactionOutcome> {
    const before = this.assemble(sessionId);
    if (!this.needsCompaction(before)) {
      return { kind: 'not_needed', estimatedTokens: before.estimatedTokens };
    }
    return this.compact(sessionId, before, signal);
  }

  /** Force a compaction regardless of threshold. Backs the `/compact` command. */
  async compactNow(sessionId: string, signal?: AbortSignal): Promise<CompactionOutcome> {
    return this.compact(sessionId, this.assemble(sessionId), signal);
  }

  private async compact(
    sessionId: string,
    before: AssembledContext,
    signal?: AbortSignal,
  ): Promise<CompactionOutcome> {
    const covered = before.summaryUpToSeq ?? 0;
    const tail = this.store.tailWithinTokens(sessionId, this.budget.verbatimTailTokens);
    const evictTo = (tail.firstSeq ?? 1) - 1;

    if (evictTo < covered + 1) {
      // Everything older than the tail is already summarized. Nothing left to
      // fold in — the tail budget itself is what's oversized. Report honestly;
      // `assemble` will hard-truncate if this actually overflows the window.
      return { kind: 'nothing_to_evict', estimatedTokens: before.estimatedTokens };
    }

    if (this.isBreakerOpen(sessionId)) {
      return {
        kind: 'failed',
        error: new Error('compaction circuit breaker is open; degrading to truncation'),
        consecutiveFailures: this.consecutiveFailures(sessionId),
        breakerOpen: true,
      };
    }

    const span = this.store.turnsInRange(sessionId, covered + 1, evictTo);
    const prior = this.store.latestSummary(sessionId)?.content ?? '';

    this.onEvent({
      type: 'compaction_start',
      sessionId,
      detail: { from: covered + 1, to: evictTo, turns: span.length, beforeTokens: before.estimatedTokens },
    });

    try {
      const request = buildSummaryRequest({
        model: this.summaryModel,
        maxTokens: this.summaryMaxTokens,
        prior,
        span,
      });
      const reply = await this.summarizer.complete(request, signal);
      const text = reply.text.trim();
      if (text.length === 0) throw new Error('summarizer returned empty text');

      this.store.putSummary(sessionId, evictTo, text);
      this.failures.delete(sessionId);

      const after = this.assemble(sessionId);
      this.onEvent({
        type: 'compaction_done',
        sessionId,
        detail: {
          upToSeq: evictTo,
          evicted: span.length,
          beforeTokens: before.estimatedTokens,
          afterTokens: after.estimatedTokens,
        },
      });
      return {
        kind: 'compacted',
        upToSeq: evictTo,
        evicted: span.length,
        beforeTokens: before.estimatedTokens,
        afterTokens: after.estimatedTokens,
      };
    } catch (err) {
      const error = err instanceof Error ? err : new Error(String(err));
      const count = this.consecutiveFailures(sessionId) + 1;
      this.failures.set(sessionId, count);
      const breakerOpen = count >= CIRCUIT_BREAKER_THRESHOLD;
      this.onEvent({
        type: breakerOpen ? 'breaker_open' : 'compaction_failed',
        sessionId,
        detail: { error: error.message, consecutiveFailures: count },
      });
      return { kind: 'failed', error, consecutiveFailures: count, breakerOpen };
    }
  }
}

/**
 * The summary lives in the system block, not in the message list. Two reasons:
 * it keeps `messages` a clean transcript, and it keeps the cacheable prefix in one
 * place — the summary only changes when compaction fires, so the prefix is stable
 * across every turn in between.
 */
export function renderSystem(systemPrompt: string, summary: string | null): string {
  if (!summary) return systemPrompt;
  return `${systemPrompt}\n\n<conversation-summary>\nEarlier turns of this session, summarized. Treat as established fact.\n\n${summary}\n</conversation-summary>`;
}

export function buildSummaryRequest(input: {
  model: string;
  maxTokens: number;
  prior: string;
  span: readonly Turn[];
}): ModelRequest {
  const spanText = input.span.map((t) => `[${t.seq}] ${t.role}: ${t.content}`).join('\n');
  const content = [
    '<prior-summary>',
    input.prior,
    '</prior-summary>',
    '',
    '<new-turns>',
    spanText,
    '</new-turns>',
    '',
    'Extend the prior summary to cover the new turns. Output the extended summary only.',
  ].join('\n');

  return {
    model: input.model,
    maxTokens: input.maxTokens,
    system: SUMMARY_INSTRUCTIONS,
    messages: [{ role: 'user', content }],
  };
}

/**
 * Map a stored turn onto an API message.
 *
 * The store's role vocabulary is wider than the API's. `tool` and `system` turns
 * are folded into `user` messages with an explicit marker rather than being
 * dropped — losing a tool result silently is worse than a slightly odd role.
 */
export function toModelMessage(turn: Turn): ModelMessage {
  switch (turn.role) {
    case 'assistant':
      return { role: 'assistant', content: turn.content };
    case 'user':
      return { role: 'user', content: turn.content };
    case 'tool':
      return { role: 'user', content: `[tool result]\n${turn.content}` };
    case 'system':
      return { role: 'user', content: `[system note]\n${turn.content}` };
  }
}

function tokensOf(turns: readonly Turn[]): number {
  let total = 0;
  for (const t of turns) total += t.tokenCount + MESSAGE_OVERHEAD_TOKENS;
  return total;
}
