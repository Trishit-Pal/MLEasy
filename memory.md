# MLEasy Memory

## Snapshot
- `project`: MLEasy — offline-first interactive ML learning site (plain English, step-by-step math, from-scratch + Python library code, 2D/3D playgrounds)
- `stack`: Astro 7.4.12, React 19.3.1, TypeScript 6.0.3, KaTeX 0.19.1, Plotly gl3d 4.3.0, Vitest 5.1.0, Playwright 1.65.1, Node >=20.12
- `branch`: `main`
- `commit`: `c69d174`
- `inventory`: 61 published lessons across 13 sections, 74 interactive playgrounds, 0 planned (`PLANNED = []`), 0 uncovered `/checklist/` rows (139/139 mapped)
- `gates`: Vitest `143/143` (`2,060/2,060`), `astro check` `0` errors (`437` files), `build` (`76` pages, `sw.js` `254` URLs), `check:offline` OK, `snippets:check` `61/61` OK, Impeccable `0` warnings, Playwright E2E `603/603`

## Architecture Map
- `src/data/sections.ts`: canonical course map (61 lessons, 13 sections; `compare: false` on stats/advanced)
- `src/data/checklist.ts`, `src/data/glossary.ts`, `src/data/sources.ts`: 139 checklist topics, `<Term>` glossary, verified citations
- `src/ml/`: pure TS ML/stats engines verified against Python (`numpy`, `scipy`, `statsmodels`, `scikit-learn`, `umap-learn`)
- `src/playgrounds/`: 74 React interactive playgrounds (`*Playground.tsx` + pure `*State.ts`)
- `src/content/topics/`: 61 MDX lessons with intuition, step-by-step math, and Python snippets
- `src/components/`: site chrome, `PlaygroundFrame`, KaTeX/plot layers (`src/components/plot/`), glossary, comparison UI
- `src/offline/`, `scripts/check-no-external.mjs`: service worker (`254` URLs), zero-external-URL gate, `vercel.json` CSP/headers
- `scripts/run_snippets.py`, `scripts/make_fixtures.py`: `.venv` Python snippet check (`61/61`) & JSON fixtures
- `tests/`: Vitest suites (`mathSections.test.ts`, `sections.test.ts`, etc.) + `tests/e2e/` Playwright specs
- Docs: `PRODUCT.md`, `DESIGN.md`, `.impeccable/design.json`, `README.md`, `Vault-MLEasy/` (historical archive)

## Invariants & Gotchas
- Export every playground via `withPlaygroundBoundary`; keep every `PlaygroundFrame` title unique across all lessons.
- Strict offline-first: zero external fonts, CDNs, or runtime fetches (`npm run check:offline` must pass).
- Math/code contracts: `mathSections.test.ts` enforces lesson math markers; Python snippets must pass `npm run -s snippets:check`; wrap multi-column MDX tables in `<div class="table-scroll">`.
- Design tokens: flat `1px` full borders (`.in-words`, `.read-first`, `.checklist-note`), `--scrim`, `KaTeX_Main`, `0` Impeccable warnings.
- Windows Playwright: clear `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`, set `PLAYWRIGHT_PREVIEW_PORT`, and run in two sequential batches.
- Commands: `npm test`, `npm run check`, `npm run build`, `npm run check:offline`, `npm run -s snippets:check`, `npm run e2e`.
- Git hygiene: stage explicitly (`git add <files>`); keep paths repo-relative (no home paths or emails); never merge to `main`, push, or deploy without explicit user confirmation.

## Last Task Brief
- Implemented Milestone 12 (`milestone-12-advanced`, `5fca27d`..`c69d174`): added `src/ml/advanced.ts` (`advanced.json` Python fixtures), 3 interactive playgrounds (`InfoTheoryPlayground`, `TimeSeriesPlayground`, `VariationalPlayground`), 3 MDX lessons under `src/content/topics/advanced/`, 3 Python verification folders (`61/61` OK), and mapped all 6 remaining uncovered rows in `checklist.ts` (0 uncovered rows remain).
- Applied UI/UX Pro Max & Impeccable craft pass (`6120bb6`): replaced 4px side-tab borders on `.read-first`/`.checklist-note` with `1px` full borders, added `--scrim`, `@media (pointer: coarse)` 44px touch targets, `aria-pressed` on `BayesianPlayground`, `R9` drag live-region quiet mode in `PlaygroundFrame`, and targeted `FP-9` bounds guards (`0` Impeccable warnings).
- Verified all 7 gates on final code (`c69d174`): Vitest `143/143` (`2,060/2,060`), `astro check` `0` (`437` files), `build` `76` pages / `254` `sw.js` URLs, offline OK, snippets `61/61` OK, Playwright `603/603`.
- Next action: Stage 6 release — merge to `main`, push `origin/main`, provision Vercel deployment and verify live headers/SW/sitemap.
- Blockers: none.

## Next Queue
1. Verify live Vercel production deployment headers, `/sw.js`, `/_headers` 404, `/robots.txt`, and `/sitemap.xml`.
2. Any follow-up enhancements or custom domain setup as requested.
