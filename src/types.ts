/**
 * Shared domain types.
 *
 * These mirror the SQLite schema in `store.ts` one-for-one. Row shapes coming
 * out of better-sqlite3 are cast to these; there is no ORM and no runtime
 * mapping layer, so keep them in sync by hand.
 */

export type Role = 'user' | 'assistant' | 'tool' | 'system';

export const ROLES: readonly Role[] = ['user', 'assistant', 'tool', 'system'];

export interface Session {
  id: string;
  createdAt: number;
  updatedAt: number;
  cwd: string | null;
  model: string | null;
  title: string | null;
}

export interface Turn {
  sessionId: string;
  /** Monotonic per session, starts at 1. Never reused, never renumbered. */
  seq: number;
  role: Role;
  content: string;
  tokenCount: number;
  createdAt: number;
}

/** A turn that has not been assigned a seq yet. */
export interface NewTurn {
  role: Role;
  content: string;
  /** Optional: the store counts tokens itself when omitted. */
  tokenCount?: number;
}

export interface Summary {
  sessionId: string;
  /** This summary covers turns 1..upToSeq inclusive. */
  upToSeq: number;
  content: string;
  tokenCount: number;
  createdAt: number;
}

export interface SessionStats {
  turnCount: number;
  /** seq of the newest turn, 0 when the session is empty. */
  lastSeq: number;
  /** Sum of token_count across every turn on disk. */
  totalTurnTokens: number;
  latestSummaryUpToSeq: number | null;
  latestSummaryTokens: number | null;
}
