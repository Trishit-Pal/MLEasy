# MLEasy Workspace Rules

- Session start: if `memory.md` was not already injected by the `SessionStart` hook, read `memory.md` first before inspecting any other files.
- Context discipline: follow the global `session-memory` skill; treat `memory.md` as authoritative and avoid repo-wide scans, `git log` sweeps, or full doc reads unless editing a specific target or git drift is flagged.
- Task end: before ending any task that changes code, tests, docs, or git state, overwrite `## Last Task Brief` in `memory.md` (and update `## Snapshot` if counts, branch, or verified commit SHA changed), keeping `memory.md` at `<= 120` lines and `<= 5,500` bytes, then validate using the `session-memory` skill's `scripts/check-memory.mjs`.
- Hygiene: keep tracked files repo-relative (no personal home paths or emails); stage files explicitly (`git add <files>`); never merge to `main`, push, or deploy without explicit user confirmation.
