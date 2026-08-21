/**
 * Child process for the M2 acceptance check.
 *
 * Writes a handful of turns, dumps the context it would have sent next (i.e. what
 * was on screen), then SIGKILLs itself — no unwind, no flush, no close(). The
 * parent then asserts that a resume off disk reconstructs exactly that.
 *
 * argv: <dbPath> <contextDumpPath> <turnCount>
 */

import { writeFileSync } from 'node:fs';
import { Agent } from '../../src/agent.js';
import { MockClient } from '../../src/model.js';
import { Store } from '../../src/store.js';

const [dbPath, dumpPath, turnCountRaw] = process.argv.slice(2);
if (!dbPath || !dumpPath) throw new Error('usage: crash-child <dbPath> <dumpPath> [turns]');
const turnCount = Number(turnCountRaw ?? 5);

const store = Store.open(dbPath);
const agent = Agent.create({
  store,
  client: new MockClient({ latencyMs: 0, replyChars: 200, seed: 42 }),
  summarizer: new MockClient({ latencyMs: 0, summarizerMode: true }),
  model: 'claude-opus-5',
  title: 'crash-test',
});

const run = async () => {
  for (let i = 1; i <= turnCount; i++) {
    await agent.send(`Turn ${i}: CONSTRAINT: keep seq ${i} intact.`);
  }
  writeFileSync(
    dumpPath,
    JSON.stringify({
      sessionId: agent.session.id,
      status: agent.status(),
      history: store.pageBackward(agent.session.id, null, 1000).items,
    }),
  );
  // Hard kill. Nothing below this line runs.
  process.kill(process.pid, 'SIGKILL');
};

void run();
