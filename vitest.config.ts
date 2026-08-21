import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['test/**/*.test.ts'],
    // Store tests hit real SQLite files in tmpdir; keep them off each other's toes.
    pool: 'forks',
    testTimeout: 30_000,
  },
});
