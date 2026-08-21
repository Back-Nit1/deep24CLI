import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { Store } from '../src/store.js';
import type { NewTurn } from '../src/types.js';

let dir: string;
let store: Store;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'harness-store-'));
  store = Store.open(join(dir, 'sessions.db'));
});

afterEach(() => {
  store.close();
  rmSync(dir, { recursive: true, force: true });
});

function seed(sessionId: string, count: number, start = 1): void {
  const batch: NewTurn[] = [];
  for (let i = start; i < start + count; i++) {
    batch.push({
      role: i % 2 === 1 ? 'user' : 'assistant',
      content: `turn ${i}: ${'x'.repeat(200)}`,
    });
  }
  store.appendTurns(sessionId, batch);
}

describe('open', () => {
  it('is in WAL mode and stamps a schema version', () => {
    expect(store.db.pragma('journal_mode', { simple: true })).toBe('wal');
    expect(store.db.pragma('user_version', { simple: true })).toBe(1);
  });

  it('reopens an existing database without losing data', () => {
    const s = store.createSession({ title: 'first' });
    store.appendTurn(s.id, { role: 'user', content: 'hello' });
    const path = store.db.name;
    store.close();

    store = Store.open(path);
    expect(store.getSession(s.id)?.title).toBe('first');
    expect(store.stats(s.id).turnCount).toBe(1);
  });
});

describe('appendTurn', () => {
  it('assigns seq starting at 1, monotonically', () => {
    const s = store.createSession();
    const a = store.appendTurn(s.id, { role: 'user', content: 'a' });
    const b = store.appendTurn(s.id, { role: 'assistant', content: 'b' });
    expect(a.seq).toBe(1);
    expect(b.seq).toBe(2);
  });

  it('keeps seq independent per session', () => {
    const s1 = store.createSession();
    const s2 = store.createSession();
    store.appendTurns(s1.id, [
      { role: 'user', content: 'a' },
      { role: 'user', content: 'b' },
    ]);
    const first2 = store.appendTurn(s2.id, { role: 'user', content: 'c' });
    expect(first2.seq).toBe(1);
    expect(store.stats(s1.id).lastSeq).toBe(2);
  });

  it('resumes seq after a reopen — the counter lives on disk, not in RAM', () => {
    const s = store.createSession();
    seed(s.id, 5);
    const path = store.db.name;
    store.close();
    store = Store.open(path);
    expect(store.appendTurn(s.id, { role: 'user', content: 'next' }).seq).toBe(6);
  });

  it('counts tokens when the caller does not supply a count', () => {
    const s = store.createSession();
    const t = store.appendTurn(s.id, { role: 'user', content: 'hello world '.repeat(20) });
    expect(t.tokenCount).toBeGreaterThan(0);
  });

  it('rejects a turn for an unknown session', () => {
    expect(() => store.appendTurn('nope', { role: 'user', content: 'x' })).toThrow(/no such session/);
  });

  it('rejects an unknown role at the schema level', () => {
    const s = store.createSession();
    expect(() =>
      // deliberately bypassing the type to prove the CHECK constraint is live
      store.appendTurn(s.id, { role: 'wizard' as never, content: 'x' }),
    ).toThrow(/CHECK constraint/i);
  });

  it('advances the session updated_at', () => {
    let clock = 1000;
    const s2 = Store.open(join(dir, 'clock.db'), { now: () => clock });
    const s = s2.createSession();
    clock = 2000;
    s2.appendTurn(s.id, { role: 'user', content: 'x' });
    expect(s2.getSession(s.id)!.updatedAt).toBe(2000);
    s2.close();
  });
});

describe('keyset paging', () => {
  it('walks the entire history backwards with no gaps and no duplicates', () => {
    const s = store.createSession();
    seed(s.id, 250);

    const seen: number[] = [];
    let cursor: number | null = null;
    let pages = 0;
    for (;;) {
      const page = store.pageBackward(s.id, cursor, 40);
      seen.push(...page.items.map((t) => t.seq));
      pages++;
      if (page.nextCursor === null) break;
      cursor = page.nextCursor;
      expect(pages).toBeLessThan(50); // guard against a cursor that never advances
    }

    expect(seen).toHaveLength(250);
    expect(seen[0]).toBe(250);
    expect(seen[seen.length - 1]).toBe(1);
    expect(new Set(seen).size).toBe(250);
    // strictly descending
    for (let i = 1; i < seen.length; i++) expect(seen[i]).toBe(seen[i - 1]! - 1);
  });

  it('pages forward from a cursor', () => {
    const s = store.createSession();
    seed(s.id, 30);
    const page = store.pageForward(s.id, 10, 5);
    expect(page.items.map((t) => t.seq)).toEqual([11, 12, 13, 14, 15]);
    expect(page.nextCursor).toBe(15);
  });

  it('reports exhaustion instead of looping at the start of history', () => {
    const s = store.createSession();
    seed(s.id, 3);
    const page = store.pageBackward(s.id, 2, 10);
    expect(page.items.map((t) => t.seq)).toEqual([1]);
    expect(page.nextCursor).toBeNull();
  });

  it('returns an empty page for an empty session', () => {
    const s = store.createSession();
    expect(store.pageBackward(s.id, null, 10)).toEqual({ items: [], nextCursor: null });
  });

  it('does not leak turns across sessions', () => {
    const s1 = store.createSession();
    const s2 = store.createSession();
    seed(s1.id, 10);
    seed(s2.id, 10);
    const items = store.pageBackward(s1.id, null, 100).items;
    expect(items.every((t) => t.sessionId === s1.id)).toBe(true);
  });

  it('uses the paging index rather than a scan', () => {
    const s = store.createSession();
    seed(s.id, 50);
    const plan = store.db
      .prepare(
        'EXPLAIN QUERY PLAN SELECT * FROM turns WHERE session_id = ? AND seq < ? ORDER BY seq DESC LIMIT ?',
      )
      .all(s.id, 40, 10) as { detail: string }[];
    const detail = plan.map((r) => r.detail).join(' ');
    expect(detail).toMatch(/USING (COVERING )?INDEX|USING PRIMARY KEY|SEARCH/);
    expect(detail).not.toMatch(/SCAN turns\b(?! USING)/);
  });
});

describe('tailWithinTokens', () => {
  it('returns the newest turns that fit the budget, chronologically', () => {
    const s = store.createSession();
    store.appendTurns(
      s.id,
      Array.from({ length: 10 }, (_, i) => ({
        role: 'user' as const,
        content: `t${i}`,
        tokenCount: 100,
      })),
    );
    const tail = store.tailWithinTokens(s.id, 350);
    expect(tail.turns.map((t) => t.seq)).toEqual([8, 9, 10]);
    expect(tail.tokens).toBe(300);
    expect(tail.firstSeq).toBe(8);
  });

  it('always returns at least one turn, even when it blows the budget', () => {
    const s = store.createSession();
    store.appendTurn(s.id, { role: 'user', content: 'huge', tokenCount: 999_999 });
    const tail = store.tailWithinTokens(s.id, 10);
    expect(tail.turns).toHaveLength(1);
    expect(tail.tokens).toBe(999_999);
  });

  it('honours an upper seq bound', () => {
    const s = store.createSession();
    store.appendTurns(
      s.id,
      Array.from({ length: 10 }, (_, i) => ({
        role: 'user' as const,
        content: `t${i}`,
        tokenCount: 10,
      })),
    );
    const tail = store.tailWithinTokens(s.id, 25, 5);
    // 25-token budget at 10 tokens/turn fits two; the walk stops before seq 3.
    expect(tail.turns.map((t) => t.seq)).toEqual([4, 5]);
  });

  it('is empty for an empty session', () => {
    const s = store.createSession();
    expect(store.tailWithinTokens(s.id, 1000)).toEqual({ turns: [], tokens: 0, firstSeq: null });
  });
});

describe('summaries', () => {
  it('returns the summary covering the most turns', () => {
    const s = store.createSession();
    store.putSummary(s.id, 10, 'covers ten');
    store.putSummary(s.id, 40, 'covers forty');
    store.putSummary(s.id, 25, 'covers twentyfive');
    expect(store.latestSummary(s.id)!.upToSeq).toBe(40);
  });

  it('overwrites on a retry for the same span, and keeps other spans intact', () => {
    const s = store.createSession();
    store.putSummary(s.id, 10, 'first attempt');
    store.putSummary(s.id, 20, 'later span');
    store.putSummary(s.id, 10, 'second attempt');
    const rows = store.db
      .prepare('SELECT up_to_seq, content FROM summaries WHERE session_id = ? ORDER BY up_to_seq')
      .all(s.id) as { up_to_seq: number; content: string }[];
    expect(rows).toEqual([
      { up_to_seq: 10, content: 'second attempt' },
      { up_to_seq: 20, content: 'later span' },
    ]);
  });

  it('is null before anything is written', () => {
    expect(store.latestSummary(store.createSession().id)).toBeNull();
  });
});

describe('stats', () => {
  it('reports counts, last seq, and summary coverage', () => {
    const s = store.createSession();
    store.appendTurns(s.id, [
      { role: 'user', content: 'a', tokenCount: 7 },
      { role: 'assistant', content: 'b', tokenCount: 5 },
    ]);
    store.putSummary(s.id, 2, 'summary', 3);
    expect(store.stats(s.id)).toEqual({
      turnCount: 2,
      lastSeq: 2,
      totalTurnTokens: 12,
      latestSummaryUpToSeq: 2,
      latestSummaryTokens: 3,
    });
  });

  it('reports zeroes for an empty session', () => {
    expect(store.stats(store.createSession().id)).toEqual({
      turnCount: 0,
      lastSeq: 0,
      totalTurnTokens: 0,
      latestSummaryUpToSeq: null,
      latestSummaryTokens: null,
    });
  });
});

/**
 * M1 acceptance check, straight out of PROMPT.md §7:
 * insert 10,000 turns, page backwards from the end, and assert that a scroll at
 * seq 9,900 and a scroll at seq 100 land within the same order of magnitude.
 *
 * Timing in CI is noisy, so this compares medians over many samples and allows a
 * 10x band. Keyset paging should come in around 1x; an OFFSET implementation
 * would blow past 10x at this depth. `bench/paging.ts` reports the real numbers.
 */
describe('M1 acceptance — paging cost is flat at depth', () => {
  it('scrolls at seq 9,900 and seq 100 within the same order of magnitude', () => {
    const s = store.createSession({ title: 'deep' });
    for (let batch = 0; batch < 10; batch++) seed(s.id, 1000, batch * 1000 + 1);
    expect(store.stats(s.id).lastSeq).toBe(10_000);

    const sample = (cursor: number): number => {
      const started = performance.now();
      const page = store.pageBackward(s.id, cursor, 50);
      const elapsed = performance.now() - started;
      expect(page.items).toHaveLength(50);
      return elapsed;
    };

    // Warm the page cache for both regions so we time the query, not the first read.
    for (let i = 0; i < 50; i++) {
      sample(9_900);
      sample(100 + 50);
    }

    const shallow: number[] = [];
    const deep: number[] = [];
    for (let i = 0; i < 300; i++) {
      deep.push(sample(9_900));
      shallow.push(sample(150));
    }

    const ratio = median(deep) / median(shallow);
    expect(ratio).toBeLessThan(10);
    expect(ratio).toBeGreaterThan(0.1);
  });
});

function median(xs: number[]): number {
  const sorted = [...xs].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}
