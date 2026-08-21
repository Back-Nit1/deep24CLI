# harness

A persistent agent terminal harness. It is not a better agent — it is the **storage and context layer underneath one**, plus benchmarks that prove the layer works.

Three failure modes show up in every long agent session. They share one root cause.

| Problem | Symptom | Fix |
|---|---|---|
| Session state lives in RAM | Memory climbs every turn, never drops | Append-only writes to SQLite; only a small window in memory |
| History is unreachable | Can't see what happened 50 turns ago | Page scrollback off disk with keyset pagination |
| Full transcript re-sent every turn | Latency and cost grow with session length | Rolling anchored summarization above a token threshold |

---

## Status

M1–M3 are built and their acceptance checks pass. M4–M6 are not.

| | Milestone | State |
|---|---|---|
| M1 | Store — schema, WAL, append writes, keyset paging | done, measured |
| M2 | Agent loop + persistence + resume | done, acceptance test passes |
| M3 | Compaction — threshold, verbatim tail, anchored summaries, circuit breaker | done, acceptance test passes |
| M4 | Benchmark — baseline vs harness, mock mode, CSV, chart | **not built** |
| M5 | Ink TUI | **not built** |
| M6 | This README, finished | in progress |

**The headline memory-and-tokens chart does not exist yet.** It arrives with M4. There are no numbers for it in this file, invented or otherwise. What is below is measured.

---

## One command

```bash
npm install && npm test
```

45 tests, ~0.5s. Three of them are the milestone acceptance checks:

- **M1** — insert 10,000 turns, page backwards, assert scroll cost at seq 9,900 and seq 150 are within the same order of magnitude.
- **M2** — a child process writes turns, dumps the context it would have sent, then `SIGKILL`s itself. The parent reopens the database and asserts the resumed context matches the dump exactly.
- **M3** — 200 turns through a tight window: prompt tokens stay bounded, and a constraint stated at turn 12 is still in the summary written past turn 150.

Then, to reproduce the one performance claim this repo currently makes:

```bash
npm run bench:paging
```

---

## Measured: keyset paging vs OFFSET

Public write-ups put the keyset advantage anywhere from 17× to 100×. **We do not quote those.** This is our own data, on our own schema, from `bench/paging.ts`.

20,000 turns, page size 50, 200 samples per point, warm cache. Both strategies return the identical 50 rows in the identical order — the only difference is how SQLite reaches them.

```
depth      keyset p50   keyset p95   offset p50   offset p95   speedup(p50)
0          0.049ms      0.063ms      0.047ms      0.055ms      1.0x
5000       0.045ms      0.058ms      0.123ms      0.133ms      2.8x
10000      0.047ms      0.050ms      0.193ms      0.200ms      4.1x
19950      0.047ms      0.049ms      0.339ms      0.350ms      7.2x
```

Read the shape, not the ratio. **Keyset is flat at every depth. OFFSET climbs linearly**, because `OFFSET n` still makes SQLite walk and discard `n` rows before returning anything. The 7.2× is what that costs at 20,000 turns; at 2,000 it is nearly nothing, and at 200,000 it is much worse. That is the difference between scrollback that works at turn 20 and scrollback that works at turn 2,000.

<sub>Apple M4 Pro, 24 GB, macOS, Node 20.19.5, SQLite 3.49.2 via better-sqlite3 11.10. Re-running gave 7.5× and 7.2× on two runs — expect that much variance.</sub>

---

## Why these three problems share one root cause

All three are the same mistake: **the conversation is treated as a value the process owns, instead of a log the process reads from.**

Hold the transcript in RAM and the three symptoms follow automatically. Memory grows because nothing is ever released. History is unreachable because "scroll up" means "index into an array we may have trimmed." The whole transcript gets re-sent because it is right there and sending it is the path of least resistance.

Move the transcript to an append-only log and all three fixes become available at once — the same change, viewed three ways:

- The process holds a **window**, not a history, so memory is a function of the window and not of session length.
- History becomes **queryable at any depth** instead of only at the depth you happened to retain.
- Because the window is explicit, it can have a **budget**, and a budget is a thing you can enforce.

Compaction is the part that only works once the other two are true. You cannot safely summarize away turns you have no durable copy of.

---

## How it works

### Storage

SQLite in WAL mode, hand-written SQL, no ORM. Three tables: `sessions`, `turns`, `summaries`. Turn `seq` is monotonic per session and assigned inside an `IMMEDIATE` transaction.

Each turn is written **the moment it completes**, before the next request is assembled. Writes are not batched — durability is the feature, not an overhead to amortize. `synchronous=NORMAL` under WAL, which is exactly the stated guarantee: an application crash loses at most the turn in flight. Power loss needs `synchronous=FULL`; it is an option, not the default.

Scrollback uses keyset (seek) pagination. There is no `OFFSET` anywhere in `src/store.ts`, and a test asserts the query plan uses the index rather than scanning.

### Context assembly

Every request is:

```
system prompt + latest summary + verbatim tail
```

The summary lives in the **system block**, not in the message list. That keeps `messages` a clean transcript, and it keeps the cacheable prefix stable — the summary only changes when compaction fires, so every turn in between hits the same prefix.

Only the summary and the turns after it are ever read from disk. The full history is never materialized.

### Compaction

Fires when the estimated next request exceeds **70%** of the input budget. Configurable via `COMPACT_THRESHOLD_PCT` (accepts `70` or `0.7`); an explicit argument beats the env var, which beats the default.

The input budget is the context window **minus reserved output headroom**, so a large input can never truncate the response.

Summarization is **anchored and incremental**. Each pass takes the previous summary plus only the span about to be evicted, and extends it. It never re-summarizes the whole history — summarizing a summary compounds drift, and the detail stated at turn 12 blurs at pass two and is gone by pass five. A test asserts the evicted spans are disjoint, so this cannot silently regress.

The summarizer is told to preserve, above everything: stated goals and constraints, decisions made and decisions rejected with reasons, files touched, unresolved questions, and the current next step. Losing *what we decided and why* is the failure that makes compaction feel like amnesia.

It routes to a cheaper model than the primary one (`claude-haiku-4-5` by default).

**Circuit breaker:** after 3 consecutive summarizer failures the harness stops calling it, emits `breaker_open`, and degrades to hard truncation of the oldest turns rather than crashing. Turns dropped that way are reported on the turn result as `truncated` — silently losing history would be worse than the error.

---

## Try it

```bash
npm run dev -- --mock chat
```

`--mock` uses a deterministic offline model. No API key, no tokens burned.

```
npm run dev -- sessions                    # list sessions, most recent first
npm run dev -- show <id> --before <seq>    # page scrollback backwards off disk
npm run dev -- stats <id>                  # what the next request would cost
npm run dev -- --mock chat --resume <id>   # continue a session from disk
```

(`npm run build` puts the same commands on a `harness` binary.)

In-session: `/stats`, `/compact`, `/history [n]`, `/quit`.

Database path: `$HARNESS_DB`, else `~/.harness/sessions.db`.

For a real model, set up credentials (`ANTHROPIC_API_KEY`, or `ant auth login`) and drop `--mock`.

---

## Honest measurement

Rules this repo holds itself to, and where it currently stands against them:

**Every performance claim traces to a number you can reproduce.** One claim is made — keyset vs OFFSET — and `npm run bench:paging` regenerates it. No other performance claim appears in this file.

**The token counter is an estimator, not ground truth.** `gpt-tokenizer` was chosen over `@dqbd/tiktoken` because it is pure JS (no WASM loader, no native build), exposes `countTokens()` without materializing the token array, and behaves identically under Node ESM, vitest, and a bundled CLI. But Anthropic's tokenizer is not public and does not match cl100k/o200k. The only exact count comes from `POST /v1/messages/count_tokens`, which is a network round trip per turn — it would pollute the latency metric this project exists to measure, and would make `--mock` impossible. So every token number here is an estimate. It is applied identically to every configuration, so comparisons hold; `calibrationRatio()` exists for measuring the gap against a real count.

**The mock model's latency is simulated, not measured.** When M4 lands, its latency panel will be measuring *our* overhead — assembly, tokenization, SQLite writes — with the model held constant. That is the variable this layer actually controls. It is not a claim about model speed.

**Ink's baseline memory footprint may dominate process RSS.** If it does when M4 is built, this README will say so and lead with prompt tokens and latency instead. An honest chart with a caveat beats a flattering one.

---

## Deviations from the spec

Recorded rather than quietly applied:

1. **Context assembly includes *all* turns after the summary, not a token-capped tail.** A tail cap applied before the threshold check would make the threshold unreachable — tokens would already be flat and compaction would never fire. `verbatimTailTokens` is therefore the *post-compaction retention budget*, not a pre-compaction cap. This is what produces the sawtooth curve the benchmark needs.

2. **`src/model.ts` added**, which the spec's layout does not list. The alternative was putting the SDK client and the offline simulator inside `agent.ts`, which makes the turn loop untestable without stubbing imports.

3. **`test/agent.test.ts` added**, alongside the two test files the spec names.

---

## Layout

```
src/
  types.ts     domain types, mirroring the schema 1:1
  tokens.ts    token counting, budget math, threshold config
  store.ts     SQLite: schema, WAL, append writes, keyset paging
  model.ts     ModelClient interface, Anthropic client, offline simulator
  compact.ts   assembly, threshold, anchored summarization, circuit breaker
  agent.ts     the turn loop
  cli.ts       entrypoint
bench/
  paging.ts    keyset vs OFFSET, on our own data
test/
  store.test.ts     paging correctness and cost at depth
  compact.test.ts   threshold, summary continuity, circuit breaker
  agent.test.ts     turn loop, resume, survives SIGKILL
```

Node 20+, TypeScript strict. Dependencies: `better-sqlite3`, `@anthropic-ai/sdk`, `gpt-tokenizer`, `commander`, `ink` + `react` (M5), `vitest`.
