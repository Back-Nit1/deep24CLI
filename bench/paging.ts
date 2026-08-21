/**
 * Micro-benchmark: keyset paging vs OFFSET paging, on our own schema and data.
 *
 * PROMPT.md §4.2 forbids quoting anyone else's speedup number. This produces ours.
 *
 *   npx tsx bench/paging.ts [--turns 20000] [--page 50] [--samples 200]
 *
 * Both strategies fetch the same 50 rows at the same depth. The only difference
 * is how SQLite gets there: a seek on (session_id, seq DESC) versus walking and
 * discarding every skipped row.
 */

import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { Store } from '../src/store.js';
import type { NewTurn } from '../src/types.js';

interface Args {
  turns: number;
  page: number;
  samples: number;
}

function parseArgs(argv: string[]): Args {
  const args: Args = { turns: 20_000, page: 50, samples: 200 };
  for (let i = 0; i < argv.length; i += 2) {
    const key = argv[i]?.replace(/^--/, '');
    const value = Number(argv[i + 1]);
    if (key && key in args && Number.isFinite(value)) {
      args[key as keyof Args] = value;
    }
  }
  return args;
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}

function percentile(xs: number[], p: number): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))]!;
}

const args = parseArgs(process.argv.slice(2));
const dir = mkdtempSync(join(tmpdir(), 'harness-paging-'));
const store = Store.open(join(dir, 'paging.db'));

try {
  const session = store.createSession({ title: 'paging benchmark' });
  const filler = 'x'.repeat(400);
  for (let start = 1; start <= args.turns; start += 1000) {
    const batch: NewTurn[] = [];
    const end = Math.min(start + 999, args.turns);
    for (let i = start; i <= end; i++) {
      batch.push({ role: i % 2 ? 'user' : 'assistant', content: `turn ${i}: ${filler}` });
    }
    store.appendTurns(session.id, batch);
  }

  const keyset = store.db.prepare(
    `SELECT * FROM turns WHERE session_id = ? AND seq < ? ORDER BY seq DESC LIMIT ?`,
  );
  // The anti-pattern, written out so the comparison is honest: same rows, same order.
  const offset = store.db.prepare(
    `SELECT * FROM turns WHERE session_id = ? ORDER BY seq DESC LIMIT ? OFFSET ?`,
  );

  // Depths expressed as "rows already scrolled past", which is what OFFSET pays for.
  const depths = [0, Math.floor(args.turns / 4), Math.floor(args.turns / 2), args.turns - args.page];

  const timeIt = (fn: () => unknown, samples: number): number[] => {
    for (let i = 0; i < Math.min(50, samples); i++) fn(); // warm cache
    const out: number[] = [];
    for (let i = 0; i < samples; i++) {
      const t0 = performance.now();
      const rows = fn() as unknown[];
      out.push(performance.now() - t0);
      if (rows.length !== args.page) throw new Error(`expected ${args.page} rows, got ${rows.length}`);
    }
    return out;
  };

  console.log(
    `paging benchmark — ${args.turns.toLocaleString()} turns, page size ${args.page}, ${args.samples} samples/point\n`,
  );
  console.log('depth      keyset p50   keyset p95   offset p50   offset p95   speedup(p50)');

  for (const depth of depths) {
    const cursorSeq = args.turns - depth + 1; // the seq a scrollback pane would hold
    const k = timeIt(() => keyset.all(session.id, cursorSeq, args.page), args.samples);
    const o = timeIt(() => offset.all(session.id, args.page, depth), args.samples);
    const speedup = median(o) / median(k);
    console.log(
      [
        String(depth).padEnd(10),
        `${median(k).toFixed(3)}ms`.padEnd(12),
        `${percentile(k, 95).toFixed(3)}ms`.padEnd(12),
        `${median(o).toFixed(3)}ms`.padEnd(12),
        `${percentile(o, 95).toFixed(3)}ms`.padEnd(12),
        `${speedup.toFixed(1)}x`,
      ].join(' '),
    );
  }
  console.log(
    '\nKeyset time should be flat across depths; OFFSET time should climb roughly linearly.',
  );
} finally {
  store.close();
  rmSync(dir, { recursive: true, force: true });
}
