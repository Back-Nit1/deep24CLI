import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { Agent } from '../src/agent.js';
import { MockClient, type ModelClient, type ModelReply } from '../src/model.js';
import { Store } from '../src/store.js';

let dir: string;
let store: Store;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'harness-agent-'));
  store = Store.open(join(dir, 'sessions.db'));
});

afterEach(() => {
  try {
    store.close();
  } catch {
    /* already closed by a test */
  }
  rmSync(dir, { recursive: true, force: true });
});

function newAgent() {
  return Agent.create({
    store,
    client: new MockClient({ latencyMs: 0, replyChars: 200 }),
    summarizer: new MockClient({ latencyMs: 0, summarizerMode: true }),
    model: 'claude-opus-5',
  });
}

describe('turn loop', () => {
  it('persists both sides of a turn and reports what it sent', async () => {
    const agent = newAgent();
    const result = await agent.send('hello');
    expect(result.userTurn.seq).toBe(1);
    expect(result.assistantTurn.seq).toBe(2);
    expect(result.promptTokens).toBeGreaterThan(0);
    expect(store.stats(agent.session.id).turnCount).toBe(2);
  });

  it('keeps the user turn on disk when the model call fails', async () => {
    const failing: ModelClient = {
      name: 'failing',
      async complete(): Promise<ModelReply> {
        throw new Error('upstream 500');
      },
    };
    const agent = Agent.create({ store, client: failing, model: 'claude-opus-5' });
    await expect(agent.send('this must survive')).rejects.toThrow('upstream 500');

    const turns = store.pageBackward(agent.session.id, null, 10).items;
    expect(turns).toHaveLength(1);
    expect(turns[0]!.content).toBe('this must survive');
  });

  it('emits events for every turn', async () => {
    const events: string[] = [];
    const agent = Agent.create({
      store,
      client: new MockClient({ latencyMs: 0 }),
      model: 'claude-opus-5',
      onEvent: (e) => events.push(e.type),
    });
    await agent.send('hi');
    expect(events).toEqual(['turn_start', 'turn_done']);
  });

  it('reports status computed from disk, not from memory', async () => {
    const agent = newAgent();
    await agent.send('one');
    const status = agent.status();
    expect(status.turnCount).toBe(2);
    expect(status.lastSeq).toBe(2);
    expect(status.nextRequestTokens).toBeGreaterThan(0);
    expect(status.budgetUsedPct).toBeGreaterThan(0);
    expect(status.compactionCount).toBe(0);
  });

  it('pages scrollback off disk', async () => {
    const agent = newAgent();
    for (let i = 0; i < 10; i++) await agent.send(`turn ${i}`);
    const page = agent.history(null, 4);
    expect(page.items.map((t) => t.seq)).toEqual([20, 19, 18, 17]);
    expect(page.nextCursor).toBe(17);
  });
});

describe('resume', () => {
  it('rebuilds a session from disk in a fresh Agent', async () => {
    const first = newAgent();
    await first.send('remember this');
    const sessionId = first.session.id;

    const resumed = Agent.resume(sessionId, {
      store,
      client: new MockClient({ latencyMs: 0 }),
      model: 'claude-opus-5',
    });
    expect(resumed.session.id).toBe(sessionId);
    expect(resumed.status().turnCount).toBe(2);
    const next = await resumed.send('and this');
    expect(next.userTurn.seq).toBe(3);
  });

  it('refuses to resume a session that does not exist', () => {
    expect(() =>
      Agent.resume('missing', { store, client: new MockClient({ latencyMs: 0 }) }),
    ).toThrow(/no such session/);
  });
});

/**
 * M2 acceptance check, from PROMPT.md §7:
 *   "kill the process mid-session, resume, and the reconstructed context matches
 *    what was on screen."
 *
 * A real child process, a real SIGKILL — no unwind, no close(), no flush.
 */
describe('M2 acceptance — survives a hard kill', () => {
  it('reconstructs the same context after SIGKILL', () => {
    const dbPath = join(dir, 'crash.db');
    const dumpPath = join(dir, 'context.json');
    // `node --import tsx`, not the tsx shim: the shim re-spawns node, so SIGKILL
    // would land on a grandchild and the test would not be testing what it claims.
    const child = spawnSync(
      process.execPath,
      ['--import', 'tsx', 'test/fixtures/crash-child.ts', dbPath, dumpPath, '6'],
      {
        cwd: process.cwd(),
        encoding: 'utf8',
        timeout: 60_000,
      },
    );

    expect(existsSync(dumpPath), `child did not reach the dump: ${child.stderr}`).toBe(true);
    // SIGKILL, not a clean exit — this is the point of the test.
    expect(child.signal).toBe('SIGKILL');

    const before = JSON.parse(readFileSync(dumpPath, 'utf8')) as {
      sessionId: string;
      status: Record<string, unknown>;
      history: { seq: number; role: string; content: string }[];
    };

    const reopened = Store.open(dbPath);
    try {
      const resumed = Agent.resume(before.sessionId, {
        store: reopened,
        client: new MockClient({ latencyMs: 0, replyChars: 200, seed: 42 }),
        summarizer: new MockClient({ latencyMs: 0, summarizerMode: true }),
        model: 'claude-opus-5',
      });

      const after = reopened.pageBackward(before.sessionId, null, 1000).items;
      expect(after.map((t) => [t.seq, t.role, t.content])).toEqual(
        before.history.map((t) => [t.seq, t.role, t.content]),
      );
      expect(resumed.status()).toEqual(before.status);
      expect(after).toHaveLength(12);
    } finally {
      reopened.close();
    }
  });
});
