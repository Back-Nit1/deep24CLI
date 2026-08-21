/**
 * The turn loop.
 *
 * Ordering here is the whole point of the project, so it is spelled out:
 *
 *   1. write the user turn to disk (durable before anything else happens)
 *   2. compact if the next request would cross the threshold
 *   3. assemble system + summary + verbatim tail
 *   4. call the model
 *   5. write the assistant turn to disk
 *
 * A crash at any step loses at most the turn in flight. Nothing is batched, and
 * the process never holds the full transcript — step 3 reads only the summary and
 * the turns after it.
 */

import { performance } from 'node:perf_hooks';
import type { Store } from './store.js';
import { Compactor, type CompactionEvent, type CompactionOutcome } from './compact.js';
import { DEFAULT_MODEL, type ModelClient } from './model.js';
import type { Session, Turn } from './types.js';
import { budgetFor, budgetUsedPct, compactAtTokens, type BudgetConfig } from './tokens.js';

export const DEFAULT_SYSTEM_PROMPT =
  'You are a terminal coding assistant. Be concise. Prefer concrete, verifiable answers.';

export interface AgentOptions {
  store: Store;
  client: ModelClient;
  /** Defaults to `client` — override to route summarization to a cheaper model. */
  summarizer?: ModelClient;
  model?: string;
  summaryModel?: string;
  systemPrompt?: string;
  budget?: Partial<BudgetConfig>;
  /** Cap on the model's reply length. */
  maxTokens?: number;
  onEvent?: (event: AgentEvent) => void;
}

export type AgentEvent =
  | CompactionEvent
  | { type: 'turn_start'; sessionId: string; detail: Record<string, unknown> }
  | { type: 'turn_done'; sessionId: string; detail: Record<string, unknown> }
  | { type: 'turn_failed'; sessionId: string; detail: Record<string, unknown> };

export interface TurnResult {
  userTurn: Turn;
  assistantTurn: Turn;
  /** Estimated tokens sent on this turn's request. The headline benchmark metric. */
  promptTokens: number;
  /** Real prompt tokens, when the provider reported them. Null under the simulator. */
  actualPromptTokens: number | null;
  /** Wall clock around the model call only. */
  modelLatencyMs: number;
  /** Wall clock for the whole turn, including SQLite writes and assembly. */
  totalLatencyMs: number;
  compaction: CompactionOutcome | null;
  /** True when history was dropped without being summarized. */
  truncated: boolean;
}

export interface AgentStatus {
  sessionId: string;
  turnCount: number;
  lastSeq: number;
  /** What the next request would cost. This is the number on the status bar. */
  nextRequestTokens: number;
  budgetUsedPct: number;
  compactAtTokens: number;
  summaryUpToSeq: number | null;
  firstVerbatimSeq: number | null;
  compactionCount: number;
  lastCompactionAtSeq: number | null;
  breakerOpen: boolean;
}

export class Agent {
  readonly session: Session;
  readonly model: string;
  readonly maxTokens: number;
  private readonly store: Store;
  private readonly client: ModelClient;
  private readonly compactor: Compactor;
  private readonly onEvent: (event: AgentEvent) => void;
  private compactionCount = 0;
  private lastCompactionAtSeq: number | null = null;

  private constructor(session: Session, opts: AgentOptions) {
    this.session = session;
    this.store = opts.store;
    this.client = opts.client;
    this.model = opts.model ?? session.model ?? DEFAULT_MODEL;
    this.maxTokens = opts.maxTokens ?? 8_192;
    this.onEvent = opts.onEvent ?? (() => {});

    const budget = budgetFor(this.model, opts.budget ?? {});
    this.compactor = new Compactor({
      store: opts.store,
      budget,
      summarizer: opts.summarizer ?? opts.client,
      systemPrompt: opts.systemPrompt ?? DEFAULT_SYSTEM_PROMPT,
      ...(opts.summaryModel ? { summaryModel: opts.summaryModel } : {}),
      onEvent: (e) => this.onEvent(e),
    });
  }

  /** Start a new session. */
  static create(opts: AgentOptions & { cwd?: string; title?: string }): Agent {
    const model = opts.model ?? DEFAULT_MODEL;
    const session = opts.store.createSession({
      model,
      cwd: opts.cwd ?? process.cwd(),
      title: opts.title ?? null,
    });
    return new Agent(session, opts);
  }

  /** Rebuild a session from disk. Nothing is reconstructed from memory. */
  static resume(sessionId: string, opts: AgentOptions): Agent {
    return new Agent(opts.store.requireSession(sessionId), opts);
  }

  get budget(): BudgetConfig {
    return this.compactor.budget;
  }

  async send(userText: string, signal?: AbortSignal): Promise<TurnResult> {
    const startedAt = performance.now();
    const sessionId = this.session.id;

    // 1. Durable before anything else. If the process dies after this line, the
    //    user's message survives and `/resume` shows it.
    const userTurn = this.store.appendTurn(sessionId, { role: 'user', content: userText });
    this.onEvent({ type: 'turn_start', sessionId, detail: { seq: userTurn.seq } });

    // 2. Compact before assembling, so the request we build is the compacted one.
    let compaction: CompactionOutcome | null = await this.compactor.compactIfNeeded(sessionId, signal);
    if (compaction.kind === 'compacted') {
      this.compactionCount += 1;
      this.lastCompactionAtSeq = userTurn.seq;
    } else if (compaction.kind === 'not_needed' || compaction.kind === 'nothing_to_evict') {
      compaction = null;
    }

    // 3. Assemble: system + summary + verbatim tail. Nothing else is in memory.
    const context = this.compactor.assemble(sessionId);

    // 4. Model call, timed on its own so the benchmark can separate our overhead.
    const modelStartedAt = performance.now();
    let reply;
    try {
      reply = await this.client.complete(
        {
          model: this.model,
          system: context.system,
          messages: context.messages,
          maxTokens: this.maxTokens,
        },
        signal,
      );
    } catch (err) {
      const error = err instanceof Error ? err : new Error(String(err));
      this.onEvent({
        type: 'turn_failed',
        sessionId,
        detail: { seq: userTurn.seq, error: error.message },
      });
      throw error;
    }
    const modelLatencyMs = performance.now() - modelStartedAt;

    // 5. Assistant turn is durable before we return.
    const assistantTurn = this.store.appendTurn(sessionId, {
      role: 'assistant',
      content: reply.text,
    });

    const result: TurnResult = {
      userTurn,
      assistantTurn,
      promptTokens: context.estimatedTokens,
      actualPromptTokens: reply.usage?.inputTokens ?? null,
      modelLatencyMs,
      totalLatencyMs: performance.now() - startedAt,
      compaction,
      truncated: context.truncated,
    };

    this.onEvent({
      type: 'turn_done',
      sessionId,
      detail: {
        seq: assistantTurn.seq,
        promptTokens: result.promptTokens,
        modelLatencyMs: Math.round(result.modelLatencyMs),
        compacted: compaction?.kind === 'compacted',
      },
    });
    return result;
  }

  /** Manual `/compact`. */
  async compactNow(signal?: AbortSignal): Promise<CompactionOutcome> {
    const outcome = await this.compactor.compactNow(this.session.id, signal);
    if (outcome.kind === 'compacted') {
      this.compactionCount += 1;
      this.lastCompactionAtSeq = this.store.stats(this.session.id).lastSeq;
    }
    return outcome;
  }

  /** Everything the status bar needs, computed from disk. */
  status(): AgentStatus {
    const stats = this.store.stats(this.session.id);
    const context = this.compactor.assemble(this.session.id);
    return {
      sessionId: this.session.id,
      turnCount: stats.turnCount,
      lastSeq: stats.lastSeq,
      nextRequestTokens: context.estimatedTokens,
      budgetUsedPct: budgetUsedPct(context.estimatedTokens, this.budget),
      compactAtTokens: compactAtTokens(this.budget),
      summaryUpToSeq: context.summaryUpToSeq,
      firstVerbatimSeq: context.firstVerbatimSeq,
      compactionCount: this.compactionCount,
      lastCompactionAtSeq: this.lastCompactionAtSeq,
      breakerOpen: this.compactor.isBreakerOpen(this.session.id),
    };
  }

  /** Scrollback: page backwards off disk. */
  history(beforeSeq: number | null, limit: number) {
    return this.store.pageBackward(this.session.id, beforeSeq, limit);
  }
}
