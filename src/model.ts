/**
 * Model access.
 *
 * Two implementations behind one interface:
 *  - `AnthropicClient` — the real thing.
 *  - `MockClient` — deterministic, fixed-latency, no network, no API key. The
 *    benchmark's `--mock` mode depends on this, and so does every test. It is a
 *    simulator, not a stub that fakes a result we then report as real: nothing it
 *    produces is ever presented as a measurement of model quality.
 *
 * Note on repo layout: PROMPT.md §6 does not list `src/model.ts`. Added anyway,
 * because the alternative is putting the SDK client and the simulator inside
 * `agent.ts`, which would make the turn loop untestable without stubbing imports.
 * Flagging it rather than doing it silently.
 */

import Anthropic from '@anthropic-ai/sdk';
import { countText } from './tokens.js';

/** The primary model. Overridable per session. */
export const DEFAULT_MODEL = 'claude-opus-5';

/**
 * The summarizer. PROMPT.md §4.3: "the summarizer does not need the primary
 * model, route it to a smaller one". Haiku 4.5 is the cheapest current model.
 */
export const DEFAULT_SUMMARY_MODEL = 'claude-haiku-4-5';

export interface ModelMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface ModelRequest {
  model: string;
  system: string;
  messages: ModelMessage[];
  maxTokens: number;
}

export interface ModelReply {
  text: string;
  model: string;
  stopReason: string | null;
  /** Real token usage when the provider reports it; null for the simulator. */
  usage: { inputTokens: number; outputTokens: number } | null;
}

export interface ModelClient {
  readonly name: string;
  complete(req: ModelRequest, signal?: AbortSignal): Promise<ModelReply>;
}

export class AnthropicClient implements ModelClient {
  readonly name = 'anthropic';
  private readonly client: Anthropic;

  constructor(client = new Anthropic()) {
    this.client = client;
  }

  async complete(req: ModelRequest, signal?: AbortSignal): Promise<ModelReply> {
    const response = await this.client.messages.create(
      {
        model: req.model,
        max_tokens: req.maxTokens,
        system: req.system,
        messages: req.messages,
      },
      signal ? { signal } : {},
    );

    // A refusal is a successful HTTP response with no usable text. Surface it
    // rather than writing an empty assistant turn to disk.
    if (response.stop_reason === 'refusal') {
      // `stop_details` is populated only on a refusal, and is not on the
      // non-beta `Message` type in SDK 0.68 — read it defensively.
      const details = (response as { stop_details?: { explanation?: string } }).stop_details;
      throw new ModelRefusalError(details?.explanation ?? 'model declined the request');
    }

    const text = response.content
      .filter((b): b is Anthropic.TextBlock => b.type === 'text')
      .map((b) => b.text)
      .join('');

    return {
      text,
      model: response.model,
      stopReason: response.stop_reason,
      usage: {
        inputTokens: response.usage.input_tokens,
        outputTokens: response.usage.output_tokens,
      },
    };
  }
}

export class ModelRefusalError extends Error {
  override readonly name = 'ModelRefusalError';
}

export interface MockClientOptions {
  /** Simulated round trip, in ms. Kept small so a 200-turn bench run is quick. */
  latencyMs?: number;
  /** Approximate characters of reply text. Fixed size keeps runs comparable. */
  replyChars?: number;
  /** Seed for the reply text generator. Same seed, same bytes, every run. */
  seed?: number;
  /**
   * When set, replies to summarization requests by extending the prior summary
   * instead of emitting prose. See `summarize()` below.
   */
  summarizerMode?: boolean;
}

/**
 * Deterministic offline model.
 *
 * Latency is simulated, not measured — the benchmark's latency panel is therefore
 * measuring *our* overhead (assembly, tokenization, SQLite writes) with the model
 * held constant, which is exactly the variable this layer controls. The README
 * must say that plainly.
 */
export class MockClient implements ModelClient {
  readonly name = 'mock';
  private readonly latencyMs: number;
  private readonly replyChars: number;
  private readonly seed: number;
  private readonly summarizerMode: boolean;

  constructor(opts: MockClientOptions = {}) {
    this.latencyMs = opts.latencyMs ?? 2;
    this.replyChars = opts.replyChars ?? 600;
    this.seed = opts.seed ?? 1;
    this.summarizerMode = opts.summarizerMode ?? false;
  }

  async complete(req: ModelRequest, signal?: AbortSignal): Promise<ModelReply> {
    if (this.latencyMs > 0) await delay(this.latencyMs, signal);
    signal?.throwIfAborted();

    const text = this.summarizerMode
      ? summarizeDeterministically(req)
      : this.generateReply(req);

    return {
      text,
      model: req.model,
      stopReason: 'end_turn',
      usage: null,
    };
  }

  /** Reply length is fixed; content is seeded by the turn count so runs are stable. */
  private generateReply(req: ModelRequest): string {
    const rng = lcg(this.seed + req.messages.length);
    const words = ['plan', 'file', 'patch', 'index', 'commit', 'trace', 'branch', 'value', 'record'];
    const out: string[] = [`Reply to turn ${req.messages.length}.`];
    let chars = out[0]!.length;
    while (chars < this.replyChars) {
      const w = words[rng() % words.length]!;
      out.push(w);
      chars += w.length + 1;
    }
    return out.join(' ');
  }
}

/**
 * Deterministic stand-in for a summarizer.
 *
 * It is not pretending to be a language model. It implements the one property the
 * compaction tests need to check — that anchored incremental summarization carries
 * facts forward across many compactions instead of decaying them — by keeping the
 * prior summary intact and appending lines the workload marked as durable
 * (`GOAL:`, `CONSTRAINT:`, `DECISION:`, `FILE:`, `QUESTION:`, `NEXT:`).
 *
 * A real summarizer is asked for the same behaviour in prose. See `compact.ts`.
 */
export const DURABLE_LINE_RE =
  /^\s*(?:\[\d+\]\s*\w+:\s*)?(GOAL|CONSTRAINT|DECISION|REJECTED|FILE|QUESTION|NEXT):/i;

/** Coverage lines the mock rewrites each pass instead of accumulating. */
const COVERAGE_LINE_RE = /^Turns \d+-\d+:/;

function summarizeDeterministically(req: ModelRequest): string {
  const body = req.messages.map((m) => m.content).join('\n');
  const priorMatch = /<prior-summary>\n([\s\S]*?)\n<\/prior-summary>/.exec(body);
  const prior = priorMatch?.[1]?.trim() ?? '';
  const spanMatch = /<new-turns>\n([\s\S]*?)\n<\/new-turns>/.exec(body);
  const span = spanMatch?.[1] ?? '';

  const kept: string[] = [];
  for (const line of span.split('\n')) {
    if (DURABLE_LINE_RE.test(line)) kept.push(line.trim());
  }

  // Always emit a coverage line. A span with nothing durable in it is a normal
  // outcome, not a failure — and `Compactor` treats empty summarizer output as a
  // failure, correctly, because a real model returning nothing means something broke.
  const seqs = [...span.matchAll(/^\[(\d+)\]/gm)].map((m) => Number(m[1]));
  // Rewrite the coverage line rather than appending one per pass — a summarizer
  // that only ever grows is not doing its job, and it would quietly inflate the
  // prompt-token curve the benchmark is measuring.
  const priorLines = prior.split('\n').filter((l) => l.length > 0 && !COVERAGE_LINE_RE.test(l));
  const coverage =
    seqs.length > 0 ? `Turns 1-${Math.max(...seqs)}: earlier work, no open issues.` : '';

  return [...priorLines, ...kept, coverage].filter((p) => p.length > 0).join('\n');
}

function lcg(seed: number): () => number {
  let state = (seed >>> 0) || 1;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state >>> 8;
  };
}

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason);
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

/** Token estimate for a request as it would go on the wire. Shared by agent and bench. */
export function estimateRequestTokens(req: ModelRequest): number {
  let total = countText(req.system);
  for (const m of req.messages) total += countText(m.content) + 4;
  return total;
}
