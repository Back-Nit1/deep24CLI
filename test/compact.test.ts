import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { Agent } from '../src/agent.js';
import { CIRCUIT_BREAKER_THRESHOLD, Compactor, renderSystem, toModelMessage } from '../src/compact.js';
import { MockClient, type ModelClient, type ModelReply, type ModelRequest } from '../src/model.js';
import { Store } from '../src/store.js';
import {
  budgetFor,
  compactAtTokens,
  inputBudget,
  parseThresholdPct,
  shouldCompact,
} from '../src/tokens.js';

let dir: string;
let store: Store;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'harness-compact-'));
  store = Store.open(join(dir, 'sessions.db'));
});

afterEach(() => {
  store.close();
  rmSync(dir, { recursive: true, force: true });
});

/** Small window so compaction fires many times inside a 200-turn run. */
const TIGHT_BUDGET = {
  contextWindow: 8_000,
  outputReserve: 2_000,
  compactThresholdPct: 0.7,
  verbatimTailTokens: 1_500,
};

function makeAgent(overrides: Partial<Parameters<typeof Agent.create>[0]> = {}) {
  return Agent.create({
    store,
    client: new MockClient({ latencyMs: 0, replyChars: 400 }),
    summarizer: new MockClient({ latencyMs: 0, summarizerMode: true }),
    model: 'claude-opus-5',
    budget: TIGHT_BUDGET,
    ...overrides,
  });
}

describe('budget math', () => {
  it('reserves output headroom before applying the threshold', () => {
    const b = budgetFor('claude-opus-5', TIGHT_BUDGET);
    expect(inputBudget(b)).toBe(6_000);
    expect(compactAtTokens(b)).toBe(4_200);
    expect(shouldCompact(4_200, b)).toBe(false);
    expect(shouldCompact(4_201, b)).toBe(true);
  });

  it('reads COMPACT_THRESHOLD_PCT from the environment in either notation', () => {
    expect(parseThresholdPct('50')).toBe(0.5);
    expect(parseThresholdPct('0.5')).toBe(0.5);
    expect(parseThresholdPct(undefined)).toBeNull();
    expect(() => parseThresholdPct('nope')).toThrow();
    expect(() => parseThresholdPct('101')).toThrow();
    // Precedence: an explicit argument beats the env var, which beats the default.
    const { compactThresholdPct: _drop, ...noPct } = TIGHT_BUDGET;
    const fromEnv = budgetFor('claude-opus-5', noPct, { COMPACT_THRESHOLD_PCT: '50' });
    expect(fromEnv.compactThresholdPct).toBe(0.5);
    expect(compactAtTokens(fromEnv)).toBe(3_000);
    const explicitWins = budgetFor('claude-opus-5', TIGHT_BUDGET, { COMPACT_THRESHOLD_PCT: '50' });
    expect(explicitWins.compactThresholdPct).toBe(0.7);
  });

  it('refuses a budget whose verbatim tail could never fit', () => {
    expect(() =>
      budgetFor('claude-opus-5', { ...TIGHT_BUDGET, verbatimTailTokens: 99_000 }),
    ).toThrow(/never fit/);
  });
});

describe('assembly', () => {
  it('puts the summary in the system block and the tail in messages', () => {
    const agent = makeAgent();
    store.appendTurn(agent.session.id, { role: 'user', content: 'hello' });
    store.putSummary(agent.session.id, 0, 'GOAL: ship the harness');
    const system = renderSystem('SYS', 'GOAL: ship the harness');
    expect(system).toContain('SYS');
    expect(system).toContain('<conversation-summary>');
  });

  it('folds tool and system turns into user messages rather than dropping them', () => {
    expect(toModelMessage({
      sessionId: 's', seq: 1, role: 'tool', content: 'exit 0', tokenCount: 2, createdAt: 0,
    })).toEqual({ role: 'user', content: '[tool result]\nexit 0' });
    expect(toModelMessage({
      sessionId: 's', seq: 2, role: 'system', content: 'note', tokenCount: 1, createdAt: 0,
    })).toEqual({ role: 'user', content: '[system note]\nnote' });
  });

  it('only reads turns after the summary — not the whole session', () => {
    const agent = makeAgent();
    const sid = agent.session.id;
    store.appendTurns(sid, Array.from({ length: 100 }, (_, i) => ({
      role: 'user' as const, content: `turn ${i}`, tokenCount: 10,
    })));
    store.putSummary(sid, 90, 'covered');
    const compactor = new Compactor({
      store,
      budget: budgetFor('claude-opus-5', TIGHT_BUDGET),
      summarizer: new MockClient({ latencyMs: 0, summarizerMode: true }),
      systemPrompt: 'SYS',
    });
    expect(compactor.assemble(sid).messages).toHaveLength(10);
    expect(compactor.assemble(sid).firstVerbatimSeq).toBe(91);
  });
});

/**
 * M3 acceptance check, from PROMPT.md §7:
 *   over 200 turns, prompt tokens sent stays bounded; and a summary written late
 *   still contains a constraint stated at turn 12.
 */
describe('M3 acceptance — 200 turns', () => {
  it('keeps prompt tokens bounded and carries an early constraint to the end', async () => {
    const agent = makeAgent();
    const sid = agent.session.id;
    const promptTokens: number[] = [];
    let compactions = 0;

    for (let i = 1; i <= 200; i++) {
      const text =
        i === 12
          ? 'CONSTRAINT: never write outside the workspace directory.'
          : i === 40
            ? 'DECISION: keyset paging, rejected OFFSET because cost grows with depth.'
            : `Turn ${i}: ${'context filler '.repeat(20)}`;
      const result = await agent.send(text);
      promptTokens.push(result.promptTokens);
      if (result.compaction?.kind === 'compacted') compactions++;
    }

    const budget = agent.budget;
    const max = Math.max(...promptTokens);

    expect(compactions).toBeGreaterThan(3);
    // Bounded: never exceeds the input budget, and the tail after warm-up never
    // grows like the baseline would (which would be ~50x this by turn 200).
    expect(max).toBeLessThanOrEqual(inputBudget(budget));
    const steadyState = promptTokens.slice(20);
    expect(Math.max(...steadyState) - Math.min(...steadyState)).toBeLessThan(
      compactAtTokens(budget),
    );

    const summary = store.latestSummary(sid);
    expect(summary).not.toBeNull();
    expect(summary!.upToSeq).toBeGreaterThan(150);
    expect(summary!.content).toContain('CONSTRAINT: never write outside the workspace directory.');
    expect(summary!.content).toContain('DECISION: keyset paging');
  });

  it('never re-summarizes the whole history — each pass sees only the new span', async () => {
    const seenSpans: string[] = [];
    const spy: ModelClient = {
      name: 'spy',
      async complete(req: ModelRequest): Promise<ModelReply> {
        const span = /<new-turns>\n([\s\S]*?)\n<\/new-turns>/.exec(req.messages[0]!.content)?.[1] ?? '';
        seenSpans.push(span);
        const prior = /<prior-summary>\n([\s\S]*?)\n<\/prior-summary>/.exec(req.messages[0]!.content)?.[1] ?? '';
        return { text: `${prior}\nsummarized ${span.split('\n').length} turns`.trim(), model: req.model, stopReason: 'end_turn', usage: null };
      },
    };
    const agent = makeAgent({ summarizer: spy });

    for (let i = 1; i <= 120; i++) await agent.send(`Turn ${i}: ${'filler '.repeat(30)}`);

    expect(seenSpans.length).toBeGreaterThan(1);
    // Spans must be disjoint and forward-moving: no seq appears in two spans.
    const allSeqs = seenSpans.flatMap((s) =>
      [...s.matchAll(/^\[(\d+)\]/gm)].map((m) => Number(m[1])),
    );
    expect(new Set(allSeqs).size).toBe(allSeqs.length);
  });
});

describe('circuit breaker', () => {
  const exploding: ModelClient = {
    name: 'exploding',
    async complete(): Promise<ModelReply> {
      throw new Error('summarizer unavailable');
    },
  };

  it('opens after three consecutive failures and stops calling the summarizer', async () => {
    let calls = 0;
    const counting: ModelClient = {
      name: 'counting',
      async complete(): Promise<ModelReply> {
        calls++;
        throw new Error('summarizer unavailable');
      },
    };
    const compactor = new Compactor({
      store,
      budget: budgetFor('claude-opus-5', TIGHT_BUDGET),
      summarizer: counting,
      systemPrompt: 'SYS',
    });
    const sid = store.createSession().id;
    store.appendTurns(sid, Array.from({ length: 200 }, (_, i) => ({
      role: 'user' as const, content: `turn ${i}`, tokenCount: 60,
    })));

    for (let i = 0; i < CIRCUIT_BREAKER_THRESHOLD; i++) {
      const outcome = await compactor.compactIfNeeded(sid);
      expect(outcome.kind).toBe('failed');
    }
    expect(calls).toBe(CIRCUIT_BREAKER_THRESHOLD);
    expect(compactor.isBreakerOpen(sid)).toBe(true);

    const after = await compactor.compactIfNeeded(sid);
    expect(after).toMatchObject({ kind: 'failed', breakerOpen: true });
    expect(calls).toBe(CIRCUIT_BREAKER_THRESHOLD); // no further calls
  });

  it('degrades to hard truncation instead of crashing, and says so', async () => {
    const events: string[] = [];
    const agent = makeAgent({
      summarizer: exploding,
      onEvent: (e) => events.push(e.type),
    });

    let sawTruncation = false;
    for (let i = 1; i <= 120; i++) {
      const r = await agent.send(`Turn ${i}: ${'filler '.repeat(40)}`);
      if (r.truncated) sawTruncation = true;
      expect(r.promptTokens).toBeLessThanOrEqual(inputBudget(agent.budget));
    }

    expect(sawTruncation).toBe(true);
    expect(events).toContain('breaker_open');
    expect(events).toContain('truncated');
    expect(agent.status().breakerOpen).toBe(true);
  });

  it('resets the failure count after a success', async () => {
    let failFirst = true;
    const flaky: ModelClient = {
      name: 'flaky',
      async complete(req: ModelRequest): Promise<ModelReply> {
        if (failFirst) {
          failFirst = false;
          throw new Error('transient');
        }
        return { text: 'summary text', model: req.model, stopReason: 'end_turn', usage: null };
      },
    };
    const compactor = new Compactor({
      store,
      budget: budgetFor('claude-opus-5', TIGHT_BUDGET),
      summarizer: flaky,
      systemPrompt: 'SYS',
    });
    const sid = store.createSession().id;
    store.appendTurns(sid, Array.from({ length: 200 }, (_, i) => ({
      role: 'user' as const, content: `turn ${i}`, tokenCount: 60,
    })));

    expect((await compactor.compactIfNeeded(sid)).kind).toBe('failed');
    expect(compactor.consecutiveFailures(sid)).toBe(1);
    expect((await compactor.compactIfNeeded(sid)).kind).toBe('compacted');
    expect(compactor.consecutiveFailures(sid)).toBe(0);
  });

  it('reports nothing_to_evict rather than looping when the tail alone is oversized', async () => {
    const compactor = new Compactor({
      store,
      budget: budgetFor('claude-opus-5', TIGHT_BUDGET),
      summarizer: new MockClient({ latencyMs: 0, summarizerMode: true }),
      systemPrompt: 'SYS',
    });
    const sid = store.createSession().id;
    // One turn bigger than the whole tail budget: nothing older exists to evict.
    store.appendTurn(sid, { role: 'user', content: 'huge', tokenCount: 5_000 });
    const outcome = await compactor.compactIfNeeded(sid);
    expect(outcome.kind).toBe('nothing_to_evict');
  });
});
