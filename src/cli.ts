#!/usr/bin/env node
/**
 * Entrypoint.
 *
 * This is the headless CLI: sessions, scrollback, stats, and a plain readline
 * chat loop. The Ink TUI (M5) is a second front end over the same `Agent` — it is
 * not a rewrite of this, and this is not a placeholder for it. A headless mode is
 * what you want for scripting and for reproducing a bench run by hand.
 */

import { createInterface } from 'node:readline';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { Command } from 'commander';
import { Agent, DEFAULT_SYSTEM_PROMPT } from './agent.js';
import { AnthropicClient, DEFAULT_MODEL, DEFAULT_SUMMARY_MODEL, MockClient, type ModelClient } from './model.js';
import { Store } from './store.js';
import { budgetFor, compactAtTokens, inputBudget } from './tokens.js';

/** `HARNESS_DB` wins, then `~/.harness/sessions.db`. */
function defaultDbPath(): string {
  return process.env['HARNESS_DB'] ?? join(homedir(), '.harness', 'sessions.db');
}

interface GlobalOpts {
  db: string;
  mock: boolean;
  model: string;
  summaryModel: string;
}

function openStore(opts: { db?: string }): Store {
  return Store.open(opts.db ?? defaultDbPath());
}

function makeClients(opts: GlobalOpts): { client: ModelClient; summarizer: ModelClient } {
  if (opts.mock) {
    return {
      client: new MockClient({ latencyMs: 25 }),
      summarizer: new MockClient({ latencyMs: 5, summarizerMode: true }),
    };
  }
  // One client instance; the model id is chosen per request, so the summarizer
  // routes to the cheap model without a second connection pool.
  const client = new AnthropicClient();
  return { client, summarizer: client };
}

const program = new Command();
program
  .name('harness')
  .description('Persistent agent terminal harness — SQLite-backed sessions, keyset scrollback, rolling compaction')
  .option('--db <path>', 'database path', defaultDbPath())
  .option('--mock', 'use the offline deterministic model (no API key needed)', false)
  .option('--model <id>', 'primary model', DEFAULT_MODEL)
  .option('--summary-model <id>', 'summarizer model', DEFAULT_SUMMARY_MODEL);

program
  .command('sessions')
  .description('list sessions, most recently used first')
  .option('-n, --limit <n>', 'how many', '20')
  .action((cmdOpts: { limit: string }) => {
    const store = openStore(program.opts());
    try {
      const rows = store.listSessions(Number(cmdOpts.limit));
      if (rows.length === 0) {
        console.log('no sessions yet — run `harness chat`');
        return;
      }
      for (const s of rows) {
        const stats = store.stats(s.id);
        console.log(
          [
            s.id,
            String(stats.turnCount).padStart(5) + ' turns',
            new Date(s.updatedAt).toISOString(),
            s.model ?? '-',
            s.title ?? '',
          ].join('  '),
        );
      }
    } finally {
      store.close();
    }
  });

program
  .command('show <sessionId>')
  .description('page scrollback backwards off disk')
  .option('-n, --limit <n>', 'turns per page', '20')
  .option('--before <seq>', 'start just below this seq')
  .action((sessionId: string, cmdOpts: { limit: string; before?: string }) => {
    const store = openStore(program.opts());
    try {
      store.requireSession(sessionId);
      const page = store.pageBackward(
        sessionId,
        cmdOpts.before ? Number(cmdOpts.before) : null,
        Number(cmdOpts.limit),
      );
      for (const turn of [...page.items].reverse()) {
        console.log(`\n[${turn.seq}] ${turn.role} (${turn.tokenCount} tok)`);
        console.log(turn.content);
      }
      console.log(
        page.nextCursor === null
          ? '\n-- start of history --'
          : `\n-- more above: harness show ${sessionId} --before ${page.nextCursor} --`,
      );
    } finally {
      store.close();
    }
  });

program
  .command('stats <sessionId>')
  .description('what the next request would cost')
  .action((sessionId: string) => {
    const opts = program.opts<GlobalOpts>();
    const store = openStore(opts);
    try {
      const { client, summarizer } = makeClients(opts);
      const agent = Agent.resume(sessionId, {
        store,
        client,
        summarizer,
        model: opts.model,
        summaryModel: opts.summaryModel,
      });
      const status = agent.status();
      const budget = agent.budget;
      console.log(`session          ${status.sessionId}`);
      console.log(`turns            ${status.turnCount} (last seq ${status.lastSeq})`);
      console.log(`next request     ${status.nextRequestTokens.toLocaleString()} tokens`);
      console.log(`input budget     ${inputBudget(budget).toLocaleString()} tokens`);
      console.log(
        `compaction at    ${compactAtTokens(budget).toLocaleString()} tokens ` +
          `(${Math.round(budget.compactThresholdPct * 100)}% of budget)`,
      );
      console.log(`budget used      ${(status.budgetUsedPct * 100).toFixed(1)}%`);
      console.log(`summary covers   ${status.summaryUpToSeq ?? 'nothing yet'}`);
      console.log(`verbatim from    ${status.firstVerbatimSeq ?? '-'}`);
      if (status.breakerOpen) console.log('WARNING: compaction circuit breaker is open');
    } finally {
      store.close();
    }
  });

program
  .command('chat', { isDefault: true })
  .description('start or resume a session')
  .option('--resume <sessionId>', 'continue an existing session')
  .option('--title <title>', 'name a new session')
  .action(async (cmdOpts: { resume?: string; title?: string }) => {
    const opts = program.opts<GlobalOpts>();
    const store = openStore(opts);
    const { client, summarizer } = makeClients(opts);

    const agent = cmdOpts.resume
      ? Agent.resume(cmdOpts.resume, {
          store,
          client,
          summarizer,
          model: opts.model,
          summaryModel: opts.summaryModel,
          systemPrompt: DEFAULT_SYSTEM_PROMPT,
        })
      : Agent.create({
          store,
          client,
          summarizer,
          model: opts.model,
          summaryModel: opts.summaryModel,
          systemPrompt: DEFAULT_SYSTEM_PROMPT,
          ...(cmdOpts.title ? { title: cmdOpts.title } : {}),
        });

    const budget = budgetFor(opts.model);
    console.log(`session ${agent.session.id}  model ${agent.model}  client ${client.name}`);
    console.log(
      `compaction fires above ${compactAtTokens(budget).toLocaleString()} tokens ` +
        `(${Math.round(budget.compactThresholdPct * 100)}% of a ${inputBudget(budget).toLocaleString()}-token input budget)`,
    );
    console.log('commands: /stats  /compact  /history [n]  /quit\n');

    // Line source. A TTY gets a prompt; a pipe or heredoc is consumed line by
    // line to completion. readline/promises' question() silently drops buffered
    // lines and throws ERR_USE_AFTER_CLOSE at EOF, which makes scripted runs
    // (demos, smoke tests) impossible — hence the explicit iterator.
    const rl = createInterface({
      input: process.stdin,
      ...(process.stdin.isTTY ? { output: process.stdout } : {}),
    });
    const lines = rl[Symbol.asyncIterator]();
    const isTty = process.stdin.isTTY === true;

    try {
      for (;;) {
        if (isTty) process.stdout.write('> ');
        const next = await lines.next();
        if (next.done) break;
        const line = next.value.trim();
        if (line.length === 0) continue;

        if (line === '/quit' || line === '/exit') break;

        if (line === '/stats') {
          const s = agent.status();
          console.log(
            `turns ${s.turnCount} | next request ${s.nextRequestTokens.toLocaleString()} tok ` +
              `(${(s.budgetUsedPct * 100).toFixed(1)}% of budget) | compactions ${s.compactionCount}` +
              (s.breakerOpen ? ' | BREAKER OPEN' : ''),
          );
          continue;
        }

        if (line === '/compact') {
          const outcome = await agent.compactNow();
          console.log(
            outcome.kind === 'compacted'
              ? `compacted through seq ${outcome.upToSeq}: ${outcome.beforeTokens.toLocaleString()} -> ${outcome.afterTokens.toLocaleString()} tokens`
              : `compaction ${outcome.kind}${outcome.kind === 'failed' ? `: ${outcome.error.message}` : ''}`,
          );
          continue;
        }

        if (line.startsWith('/history')) {
          const limit = Number(line.split(/\s+/)[1] ?? 10);
          const page = agent.history(null, Number.isFinite(limit) ? limit : 10);
          for (const turn of [...page.items].reverse()) {
            console.log(`[${turn.seq}] ${turn.role}: ${turn.content.slice(0, 200)}`);
          }
          continue;
        }

        if (line.startsWith('/')) {
          console.log(`unknown command: ${line}`);
          continue;
        }

        try {
          const result = await agent.send(line);
          console.log(`\n${result.assistantTurn.content}\n`);
          const bits = [
            `${result.promptTokens.toLocaleString()} tok sent`,
            `${Math.round(result.modelLatencyMs)}ms`,
          ];
          if (result.compaction?.kind === 'compacted') {
            bits.push(`compacted -> ${result.compaction.afterTokens.toLocaleString()} tok`);
          }
          if (result.truncated) bits.push('TRUNCATED (compaction degraded)');
          console.log(`  [${bits.join(' | ')}]`);
        } catch (err) {
          console.error(`turn failed: ${err instanceof Error ? err.message : String(err)}`);
          console.error('the user turn is on disk; resume with --resume ' + agent.session.id);
        }
      }
    } finally {
      rl.close();
      store.close();
    }
  });

await program.parseAsync(process.argv);
