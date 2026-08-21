/**
 * Token counting and budget math.
 *
 * ## Why `gpt-tokenizer` and not `@dqbd/tiktoken`
 *
 * The spec allows either; shipping both is forbidden. Chosen: `gpt-tokenizer`.
 *
 *  - Pure JS/TS. `@dqbd/tiktoken` ships a WASM blob that needs a loader step and
 *    behaves differently under Node ESM, vitest, and a bundled CLI. We run in all
 *    three.
 *  - It exposes `countTokens()`, which does not materialize the token array. We
 *    call this on the hot path once per turn, and on the bench 200 times per run.
 *  - No native build step, so `npm install` stays a single step for a reviewer.
 *
 * ## What this is NOT
 *
 * Anthropic's tokenizer is not public and does not match cl100k/o200k. The only
 * exact count for a Claude model comes from `POST /v1/messages/count_tokens`.
 * We deliberately do not use it on the hot path:
 *
 *  - it is a network round trip per turn, which would pollute the latency metric
 *    this project exists to measure;
 *  - `bench --mock` must run with no API key at all.
 *
 * So every number here is an *estimate* used for budget decisions, and the README
 * must say so. It is applied identically to the baseline and the harness config,
 * so the comparison the benchmark makes is still apples-to-apples. Use
 * `calibrationRatio()` when you have a real count and want to know how far off we are.
 */

import { countTokens as countBpe } from 'gpt-tokenizer';

/**
 * Per-message framing overhead on the wire (role markers, delimiters).
 * Small, but at 200 turns it is not nothing, and leaving it out makes the
 * budget optimistic in exactly the direction that truncates a response.
 */
export const MESSAGE_OVERHEAD_TOKENS = 4;

/** Known context windows, cached 2026-06-24. Verify via the Models API when it matters. */
const CONTEXT_WINDOWS: Record<string, number> = {
  'claude-opus-5': 1_000_000,
  'claude-sonnet-5': 1_000_000,
  'claude-haiku-4-5': 200_000,
};

/** Falls back to the smallest window we know about — under-estimating the window is the safe error. */
export const DEFAULT_CONTEXT_WINDOW = 200_000;

export function contextWindowFor(model: string): number {
  return CONTEXT_WINDOWS[model] ?? DEFAULT_CONTEXT_WINDOW;
}

/** Estimated token count of a single string. */
export function countText(text: string): number {
  if (text.length === 0) return 0;
  return countBpe(text);
}

/** Estimated token count of one message as it would be sent. */
export function countMessage(content: string): number {
  return countText(content) + MESSAGE_OVERHEAD_TOKENS;
}

/**
 * How far off our estimate was against a real count from the API.
 * `> 1` means we under-counted (dangerous), `< 1` means we over-counted (wasteful).
 */
export function calibrationRatio(estimated: number, actual: number): number {
  if (estimated === 0) return actual === 0 ? 1 : Infinity;
  return actual / estimated;
}

export interface BudgetConfig {
  /** Total window for the model doing the work. */
  contextWindow: number;
  /** Tokens held back so the response is never truncated by our own input. */
  outputReserve: number;
  /** Compact when the estimate exceeds this fraction of the input budget. 0..1. */
  compactThresholdPct: number;
  /** Token budget for the verbatim tail kept raw at the end of the transcript. */
  verbatimTailTokens: number;
}

export const DEFAULT_COMPACT_THRESHOLD_PCT = 0.7;
export const DEFAULT_OUTPUT_RESERVE = 16_000;
export const DEFAULT_VERBATIM_TAIL_TOKENS = 20_000;

/**
 * Build a budget for a model. `COMPACT_THRESHOLD_PCT` (env) overrides the default
 * threshold — the spec is explicit that 70% is a default, not a buried constant.
 * Accepts either `70` or `0.7`.
 */
export function budgetFor(
  model: string,
  overrides: Partial<BudgetConfig> = {},
  env: NodeJS.ProcessEnv = process.env,
): BudgetConfig {
  const fromEnv = parseThresholdPct(env['COMPACT_THRESHOLD_PCT']);
  const base: BudgetConfig = {
    contextWindow: contextWindowFor(model),
    outputReserve: DEFAULT_OUTPUT_RESERVE,
    compactThresholdPct: fromEnv ?? DEFAULT_COMPACT_THRESHOLD_PCT,
    verbatimTailTokens: DEFAULT_VERBATIM_TAIL_TOKENS,
  };
  const merged = { ...base, ...overrides };
  assertBudgetSane(merged);
  return merged;
}

export function parseThresholdPct(raw: string | undefined): number | null {
  if (raw === undefined || raw.trim() === '') return null;
  const n = Number(raw);
  if (!Number.isFinite(n) || n <= 0) {
    throw new Error(`COMPACT_THRESHOLD_PCT must be a positive number, got ${JSON.stringify(raw)}`);
  }
  // Accept both "70" and "0.7". Anything above 1 is read as a percentage.
  const pct = n > 1 ? n / 100 : n;
  if (pct > 1) {
    throw new Error(`COMPACT_THRESHOLD_PCT resolves to ${pct}, which is above 100%`);
  }
  return pct;
}

function assertBudgetSane(b: BudgetConfig): void {
  if (b.outputReserve >= b.contextWindow) {
    throw new Error(
      `outputReserve (${b.outputReserve}) must be smaller than contextWindow (${b.contextWindow})`,
    );
  }
  if (b.verbatimTailTokens >= inputBudget(b)) {
    throw new Error(
      `verbatimTailTokens (${b.verbatimTailTokens}) must be smaller than the input budget (${inputBudget(b)}); ` +
        `the tail alone would never fit and compaction could not converge`,
    );
  }
}

/** Tokens actually available for input once output headroom is reserved. */
export function inputBudget(b: BudgetConfig): number {
  return b.contextWindow - b.outputReserve;
}

/** Absolute token count at or above which compaction should fire. */
export function compactAtTokens(b: BudgetConfig): number {
  return Math.floor(inputBudget(b) * b.compactThresholdPct);
}

export function shouldCompact(estimatedRequestTokens: number, b: BudgetConfig): boolean {
  return estimatedRequestTokens > compactAtTokens(b);
}

/** Fraction of the input budget a request would consume. Drives the status bar. */
export function budgetUsedPct(estimatedRequestTokens: number, b: BudgetConfig): number {
  return estimatedRequestTokens / inputBudget(b);
}
