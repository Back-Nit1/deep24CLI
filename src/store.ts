/**
 * SQLite storage layer: schema, append-only writes, keyset paging.
 *
 * Design notes that are load-bearing:
 *
 *  - **Synchronous driver on purpose.** A turn must be durable before the next
 *    request is assembled. An async driver would let us build request N+1 while
 *    turn N is still in flight, which is exactly the bug this layer exists to
 *    prevent. Writes are a few KB; the fsync is dwarfed by the model call.
 *
 *  - **Keyset paging, never OFFSET.** `OFFSET n` makes SQLite walk and discard n
 *    rows, so scroll cost grows with depth. `WHERE seq < ?` seeks the index and
 *    is flat at any depth. See `bench/paging.ts` for our own measurement.
 *
 *  - **No ORM, hand-written SQL.** The queries are the interesting part.
 *
 *  - **Rows are cast, not validated.** better-sqlite3 hands back plain objects.
 *    The schema constrains role via CHECK, so the cast to `Role` is sound.
 */

import { randomUUID } from 'node:crypto';
import { mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import Database from 'better-sqlite3';
import type { Database as Db, Statement } from 'better-sqlite3';
import type { NewTurn, Role, Session, SessionStats, Summary, Turn } from './types.js';
import { countText } from './tokens.js';

export const SCHEMA_VERSION = 1;

/**
 * Schema. Matches PROMPT.md §4.1 verbatim, plus:
 *  - a CHECK on role, so a typo is a write error and not a silently unroutable turn
 *  - an index on summaries lookup by newest
 * No foreign keys: the spec's schema omits them, and session existence is checked
 * in `appendTurn` instead. If we ever move to Postgres, add them there.
 */
const SCHEMA_SQL = `
CREATE TABLE IF NOT EXISTS sessions (
  id          TEXT PRIMARY KEY,
  created_at  INTEGER NOT NULL,
  updated_at  INTEGER NOT NULL,
  cwd         TEXT,
  model       TEXT,
  title       TEXT
);

CREATE TABLE IF NOT EXISTS turns (
  session_id  TEXT NOT NULL,
  seq         INTEGER NOT NULL,
  role        TEXT NOT NULL CHECK (role IN ('user','assistant','tool','system')),
  content     TEXT NOT NULL,
  token_count INTEGER NOT NULL,
  created_at  INTEGER NOT NULL,
  PRIMARY KEY (session_id, seq)
);

CREATE TABLE IF NOT EXISTS summaries (
  session_id  TEXT NOT NULL,
  up_to_seq   INTEGER NOT NULL,
  content     TEXT NOT NULL,
  token_count INTEGER NOT NULL,
  created_at  INTEGER NOT NULL,
  PRIMARY KEY (session_id, up_to_seq)
);

CREATE INDEX IF NOT EXISTS idx_turns_paging ON turns(session_id, seq DESC);
CREATE INDEX IF NOT EXISTS idx_summaries_latest ON summaries(session_id, up_to_seq DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_recent ON sessions(updated_at DESC);
`;

interface TurnRow {
  session_id: string;
  seq: number;
  role: string;
  content: string;
  token_count: number;
  created_at: number;
}

interface SessionRow {
  id: string;
  created_at: number;
  updated_at: number;
  cwd: string | null;
  model: string | null;
  title: string | null;
}

interface SummaryRow {
  session_id: string;
  up_to_seq: number;
  content: string;
  token_count: number;
  created_at: number;
}

export interface StoreOptions {
  /**
   * WAL `synchronous` level.
   *  - NORMAL (default): survives an application crash — our stated guarantee of
   *    "a crash loses at most one turn". A power loss may lose recent commits.
   *  - FULL: survives power loss, at one fsync per commit.
   */
  synchronous?: 'NORMAL' | 'FULL';
  /** Injectable clock; tests and the benchmark need determinism. */
  now?: () => number;
  readonly?: boolean;
}

export interface Page<T> {
  items: T[];
  /** Cursor to pass back for the next page in the same direction; null when exhausted. */
  nextCursor: number | null;
}

export class Store {
  readonly db: Db;
  private readonly now: () => number;
  private readonly s: {
    insertSession: Statement;
    getSession: Statement;
    listSessions: Statement;
    touchSession: Statement;
    setTitle: Statement;
    nextSeq: Statement;
    insertTurn: Statement;
    pageBefore: Statement;
    pageAfter: Statement;
    range: Statement;
    getTurn: Statement;
    walkBack: Statement;
    upsertSummary: Statement;
    latestSummary: Statement;
    stats: Statement;
    summaryStats: Statement;
  };

  private constructor(db: Db, now: () => number) {
    this.db = db;
    this.now = now;
    this.s = {
      insertSession: db.prepare(
        `INSERT INTO sessions (id, created_at, updated_at, cwd, model, title)
         VALUES (@id, @created_at, @updated_at, @cwd, @model, @title)`,
      ),
      getSession: db.prepare(`SELECT * FROM sessions WHERE id = ?`),
      listSessions: db.prepare(`SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?`),
      touchSession: db.prepare(`UPDATE sessions SET updated_at = ? WHERE id = ?`),
      setTitle: db.prepare(`UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?`),

      // MAX(seq) on (session_id, seq DESC) is an index seek, not a scan.
      nextSeq: db.prepare(
        `SELECT COALESCE(MAX(seq), 0) + 1 AS next FROM turns WHERE session_id = ?`,
      ),
      insertTurn: db.prepare(
        `INSERT INTO turns (session_id, seq, role, content, token_count, created_at)
         VALUES (@session_id, @seq, @role, @content, @token_count, @created_at)`,
      ),

      // Keyset paging. No OFFSET anywhere in this file — that is the point.
      pageBefore: db.prepare(
        `SELECT * FROM turns
         WHERE session_id = ? AND seq < ?
         ORDER BY seq DESC
         LIMIT ?`,
      ),
      pageAfter: db.prepare(
        `SELECT * FROM turns
         WHERE session_id = ? AND seq > ?
         ORDER BY seq ASC
         LIMIT ?`,
      ),
      range: db.prepare(
        `SELECT * FROM turns
         WHERE session_id = ? AND seq >= ? AND seq <= ?
         ORDER BY seq ASC`,
      ),
      getTurn: db.prepare(`SELECT * FROM turns WHERE session_id = ? AND seq = ?`),
      // Used by the token-budgeted tail walk; streamed via .iterate().
      walkBack: db.prepare(
        `SELECT * FROM turns WHERE session_id = ? AND seq <= ? ORDER BY seq DESC`,
      ),

      upsertSummary: db.prepare(
        `INSERT INTO summaries (session_id, up_to_seq, content, token_count, created_at)
         VALUES (@session_id, @up_to_seq, @content, @token_count, @created_at)
         ON CONFLICT (session_id, up_to_seq) DO UPDATE SET
           content = excluded.content,
           token_count = excluded.token_count,
           created_at = excluded.created_at`,
      ),
      latestSummary: db.prepare(
        `SELECT * FROM summaries WHERE session_id = ? ORDER BY up_to_seq DESC LIMIT 1`,
      ),
      stats: db.prepare(
        `SELECT COUNT(*) AS turn_count,
                COALESCE(MAX(seq), 0) AS last_seq,
                COALESCE(SUM(token_count), 0) AS total_tokens
         FROM turns WHERE session_id = ?`,
      ),
      summaryStats: db.prepare(
        `SELECT up_to_seq, token_count FROM summaries
         WHERE session_id = ? ORDER BY up_to_seq DESC LIMIT 1`,
      ),
    };
  }

  static open(path: string, opts: StoreOptions = {}): Store {
    if (path !== ':memory:') mkdirSync(dirname(path), { recursive: true });
    const db = new Database(path, { readonly: opts.readonly ?? false });
    // WAL lets a reader (the scrollback pane) run while a writer commits a turn.
    db.pragma('journal_mode = WAL');
    db.pragma(`synchronous = ${opts.synchronous ?? 'NORMAL'}`);
    db.pragma('busy_timeout = 5000');
    db.pragma('foreign_keys = ON');
    if (!opts.readonly) migrate(db);
    return new Store(db, opts.now ?? Date.now);
  }

  close(): void {
    this.db.close();
  }

  // ---------------------------------------------------------------- sessions

  createSession(init: { cwd?: string | null; model?: string | null; title?: string | null } = {}): Session {
    const ts = this.now();
    const row: SessionRow = {
      id: randomUUID(),
      created_at: ts,
      updated_at: ts,
      cwd: init.cwd ?? null,
      model: init.model ?? null,
      title: init.title ?? null,
    };
    this.s.insertSession.run(row);
    return toSession(row);
  }

  getSession(id: string): Session | null {
    const row = this.s.getSession.get(id) as SessionRow | undefined;
    return row ? toSession(row) : null;
  }

  requireSession(id: string): Session {
    const s = this.getSession(id);
    if (!s) throw new Error(`no such session: ${id}`);
    return s;
  }

  listSessions(limit = 20): Session[] {
    return (this.s.listSessions.all(limit) as SessionRow[]).map(toSession);
  }

  setTitle(sessionId: string, title: string): void {
    this.s.setTitle.run(title, this.now(), sessionId);
  }

  // ------------------------------------------------------------------- turns

  /**
   * Append one turn. Assigns the next seq for the session and commits before
   * returning. Runs IMMEDIATE so two writers can't read the same MAX(seq).
   */
  appendTurn(sessionId: string, turn: NewTurn): Turn {
    return this.appendTurns(sessionId, [turn])[0]!;
  }

  /** Append several turns in one transaction. Used for seeding and for the benchmark. */
  appendTurns(sessionId: string, turns: readonly NewTurn[]): Turn[] {
    if (turns.length === 0) return [];
    return this.writeTurns(sessionId, turns);
  }

  private readonly writeTurns = ((sessionId: string, turns: readonly NewTurn[]): Turn[] => {
    const tx = this.db.transaction((sid: string, batch: readonly NewTurn[]): Turn[] => {
      this.requireSession(sid);
      const ts = this.now();
      let seq = (this.s.nextSeq.get(sid) as { next: number }).next;
      const written: Turn[] = [];
      for (const t of batch) {
        const row: TurnRow = {
          session_id: sid,
          seq,
          role: t.role,
          content: t.content,
          token_count: t.tokenCount ?? countText(t.content),
          created_at: ts,
        };
        this.s.insertTurn.run(row);
        written.push(toTurn(row));
        seq += 1;
      }
      this.s.touchSession.run(ts, sid);
      return written;
    });
    return tx.immediate(sessionId, turns) as Turn[];
  });

  getTurn(sessionId: string, seq: number): Turn | null {
    const row = this.s.getTurn.get(sessionId, seq) as TurnRow | undefined;
    return row ? toTurn(row) : null;
  }

  /**
   * Page backwards (newest first) from just before `beforeSeq`.
   * Pass `null` to start at the end of the session.
   * Items come back in DESC order — the order a scrollback pane paints them.
   */
  pageBackward(sessionId: string, beforeSeq: number | null, limit: number): Page<Turn> {
    const cursor = beforeSeq ?? Number.MAX_SAFE_INTEGER;
    const rows = this.s.pageBefore.all(sessionId, cursor, limit) as TurnRow[];
    const items = rows.map(toTurn);
    // Exhausted when the page came back short, or when it reached seq 1.
    const last = items[items.length - 1];
    const nextCursor = items.length < limit || !last || last.seq <= 1 ? null : last.seq;
    return { items, nextCursor };
  }

  /** Page forwards (oldest first) from just after `afterSeq`. */
  pageForward(sessionId: string, afterSeq: number, limit: number): Page<Turn> {
    const rows = this.s.pageAfter.all(sessionId, afterSeq, limit) as TurnRow[];
    const items = rows.map(toTurn);
    const last = items[items.length - 1];
    const nextCursor = items.length < limit || !last ? null : last.seq;
    return { items, nextCursor };
  }

  /** Inclusive range, chronological. Used to fetch the span a summary must absorb. */
  turnsInRange(sessionId: string, fromSeq: number, toSeq: number): Turn[] {
    if (toSeq < fromSeq) return [];
    return (this.s.range.all(sessionId, fromSeq, toSeq) as TurnRow[]).map(toTurn);
  }

  /** The last `limit` turns, chronological. */
  tail(sessionId: string, limit: number): Turn[] {
    return this.pageBackward(sessionId, null, limit).items.reverse();
  }

  /**
   * Walk backwards from the newest turn, accumulating until `maxTokens` would be
   * exceeded, and return what fits — chronological. This is the verbatim tail.
   *
   * Streams with `.iterate()` so a 2,000-turn session doesn't materialize in RAM
   * to answer "what are the last 20K tokens". `upToSeq` bounds the walk when the
   * caller wants the tail as of a past point.
   *
   * Always returns at least the newest turn, even if that one turn is over budget:
   * sending an empty tail is worse than sending an oversized one, and the caller
   * (compaction) checks the returned token total.
   */
  tailWithinTokens(
    sessionId: string,
    maxTokens: number,
    upToSeq?: number,
  ): { turns: Turn[]; tokens: number; firstSeq: number | null } {
    const end = upToSeq ?? Number.MAX_SAFE_INTEGER;
    const picked: Turn[] = [];
    let tokens = 0;
    const iter = this.s.walkBack.iterate(sessionId, end) as IterableIterator<TurnRow>;
    for (const row of iter) {
      const turn = toTurn(row);
      if (picked.length > 0 && tokens + turn.tokenCount > maxTokens) break;
      picked.push(turn);
      tokens += turn.tokenCount;
    }
    picked.reverse();
    return { turns: picked, tokens, firstSeq: picked[0]?.seq ?? null };
  }

  // --------------------------------------------------------------- summaries

  /**
   * Write the summary covering turns 1..upToSeq.
   *
   * Upsert rather than plain insert: a retried compaction for the same span must
   * land, not throw. Different spans are different rows, so the summary history
   * stays inspectable — nothing is destroyed on a normal compaction.
   */
  putSummary(sessionId: string, upToSeq: number, content: string, tokenCount?: number): Summary {
    const row: SummaryRow = {
      session_id: sessionId,
      up_to_seq: upToSeq,
      content,
      token_count: tokenCount ?? countText(content),
      created_at: this.now(),
    };
    this.s.upsertSummary.run(row);
    return toSummary(row);
  }

  latestSummary(sessionId: string): Summary | null {
    const row = this.s.latestSummary.get(sessionId) as SummaryRow | undefined;
    return row ? toSummary(row) : null;
  }

  // ------------------------------------------------------------------- stats

  stats(sessionId: string): SessionStats {
    const t = this.s.stats.get(sessionId) as {
      turn_count: number;
      last_seq: number;
      total_tokens: number;
    };
    const sum = this.s.summaryStats.get(sessionId) as
      | { up_to_seq: number; token_count: number }
      | undefined;
    return {
      turnCount: t.turn_count,
      lastSeq: t.last_seq,
      totalTurnTokens: t.total_tokens,
      latestSummaryUpToSeq: sum?.up_to_seq ?? null,
      latestSummaryTokens: sum?.token_count ?? null,
    };
  }
}

function migrate(db: Db): void {
  const current = (db.pragma('user_version', { simple: true }) as number) ?? 0;
  if (current > SCHEMA_VERSION) {
    throw new Error(
      `database schema version ${current} is newer than this build understands (${SCHEMA_VERSION})`,
    );
  }
  if (current === SCHEMA_VERSION) return;
  db.exec(SCHEMA_SQL);
  db.pragma(`user_version = ${SCHEMA_VERSION}`);
}

function toSession(r: SessionRow): Session {
  return {
    id: r.id,
    createdAt: r.created_at,
    updatedAt: r.updated_at,
    cwd: r.cwd,
    model: r.model,
    title: r.title,
  };
}

function toTurn(r: TurnRow): Turn {
  return {
    sessionId: r.session_id,
    seq: r.seq,
    role: r.role as Role,
    content: r.content,
    tokenCount: r.token_count,
    createdAt: r.created_at,
  };
}

function toSummary(r: SummaryRow): Summary {
  return {
    sessionId: r.session_id,
    upToSeq: r.up_to_seq,
    content: r.content,
    tokenCount: r.token_count,
    createdAt: r.created_at,
  };
}
