# MLEasy Memory

## Snapshot
- `project`: MLEasy — offline-first interactive ML learning site (plain English, step-by-step math, from-scratch + Python library code, 2D/3D playgrounds)
- `stack`: Astro 7.4.12, React 19.3.1, TypeScript 6.0.3, KaTeX 0.19.1, Plotly gl3d 4.3.0, Vitest 5.1.0, Playwright 1.65.1, Node >=20.12
- `branch`: `milestone-11-experiments`
- `commit`: `9cb5869`
- `inventory`: 58 published lessons across 12 sections, 71 interactive playgrounds, 0 planned (`PLANNED = []`)
- `gates`: Vitest `139/139` (`2,047/2,047`), `astro check` `0` errors (`425` files), `build` (`73` pages, `sw.js` `247` URLs), `check:offline` OK, `snippets:check` `58/58` OK, Playwright E2E `580/580` (`413` + `167`)

## Architecture Map
- `src/data/lessons.ts`: canonical registry (58 lessons, 12 sections, `PLANNED = []`, slugs, prerequisites)
- `src/lib/`: pure TS ML/stats engines verified against Python (`numpy`, `scipy`, `statsmodels`, `scikit-learn`, `umap-learn`)
- `src/playgrounds/`: 71 React interactive playgrounds (`*Playground.tsx` + pure `*State.ts`)
- `src/content/lessons/`: 58 MDX lessons with intuition, step-by-step math, and Python snippets
- `src/components/`: site chrome, `PlaygroundFrame`, KaTeX/plot layers (`src/components/plot/plotLayers.tsx`), glossary, comparison UI
- `public/sw.js`, `scripts/check-no-external.mjs`: offline service worker (`247` URLs) and zero-external-URL gate
- `scripts/run_snippets.py`: executes lesson Python snippets via `.venv` (`npm run -s snippets:check`)
- `tests/`: Vitest suites (including `mathSections.test.ts`) + `tests/e2e/` Playwright specs
- Docs: `PRODUCT.md`, `DESIGN.md`, `.impeccable/design.json`, `README.md`, `Vault-MLEasy/` (historical archive)

## Invariants & Gotchas
- Export every playground via `withPlaygroundBoundary`; keep every `PlaygroundFrame` title unique across all lessons.
- Strict offline-first: zero external fonts, CDNs, or runtime fetches (`npm run check:offline` must pass).
- Math/code contracts: `mathSections.test.ts` enforces lesson math markers; Python snippets must pass `npm run -s snippets:check`.
- Design tokens: `.in-words` callouts use a flat `1px` full border (`408d778`); KaTeX font token is `KaTeX_Main` in `DESIGN.md` and `.impeccable/design.json`.
- Windows Playwright: clear `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`, set `PLAYWRIGHT_PREVIEW_PORT`, and split batches if needed for local stability.
- Commands: `npm test`, `npm run check`, `npm run build`, `npm run check:offline`, `npm run -s snippets:check`, `npm run e2e`.
- Git hygiene: stage explicitly (`git add <files>`); keep paths repo-relative (no home paths or emails); never merge to `main`, push, or deploy without explicit user confirmation.

## Last Task Brief
- Completed Milestones 10 & 11 on `milestone-11-experiments` (`9cb5869`): added Markov/MC, Bayesian, A/B testing, pitfalls, and calibration lessons plus Python-verified TS engines (`a7e3ecb`, `e2c3029`, `9cb5869`); inventory is 58 lessons, 12 sections, 71 playgrounds, 0 planned.
- Applied Impeccable craft pass (`408d778`): `.in-words` flat `1px` full border and `KaTeX_Main` synced in `DESIGN.md` and `.impeccable/design.json`.
- Verified all 7 gates on `9cb5869`: Vitest `2,047/2,047`, `astro check` `0`, build `73` pages / `247` `sw.js` URLs, offline check OK, snippets `58/58` OK, Playwright `580/580`.
- Added `memory.md`, `AGENTS.md`, Vault archive pointer, and global `session-memory` skill + `SessionStart` hook for low-token session handoffs.
- Next action: await explicit user approval before Stage 6 (merge `milestone-11-experiments` into `main` and deploy to Vercel).
- Blockers: none.

## Next Queue
1. Stage 6: merge `milestone-11-experiments` to `main` and deploy to Vercel (parked awaiting explicit user confirmation).
2. Follow-up content or UI tasks as requested.
