# MLEasy Memory

## Snapshot
- `project`: MLEasy — offline-first interactive ML learning site (plain English, step-by-step math, from-scratch + Python library code, 2D/3D playgrounds)
- `stack`: Astro 7.4.12, React 19.3.1, TypeScript 6.0.3, KaTeX 0.19.1, Plotly gl3d 4.3.0, Vitest 5.1.0, Playwright 1.65.1, Node >=20.12
- `branch`: `main`
- `commit`: `faf9f02` (plus end-to-end review fixes commit)
- `inventory`: 61 published lessons across 13 sections, 74 interactive playgrounds, 0 planned (`PLANNED = []`), 0 uncovered `/checklist/` rows (139/139 mapped), `/formulas/` (21-symbol key + 233 formula cards from 59 math sections), `/review/` (305 quiz questions tracked locally)
- `gates`: Vitest `145/145` (`2,069/2,069`), `astro check` `0` errors (`447` files), `build` (`78` pages, `sw.js` `258` URLs), `check:offline` OK, `snippets:check` `61/61` OK, Playwright E2E (`site.spec.ts` `384/384`, `offline.spec.ts` `15/15`, `interactive-depth.spec.ts` `3/3`)

## Architecture Map
- `src/data/sections.ts`: canonical course map (61 lessons, 13 sections; `compare: false` on stats/advanced)
- `src/data/checklist.ts`, `src/data/glossary.ts`, `src/data/sources.ts`, `src/data/formulas.ts`, `src/data/quizStore.ts`: 139 checklist topics, `<Term>` glossary, citations, build-time KaTeX formula/inline-math extractor, browser-local `mleasy-quiz` store
- `src/ml/`: pure TS ML/stats engines verified against Python (`numpy`, `scipy`, `statsmodels`, `scikit-learn`, `umap-learn`)
- `src/playgrounds/`: 74 React interactive playgrounds (`*Playground.tsx` + pure `*State.ts`)
- `src/content/topics/`: 61 MDX lessons with intuition, step-by-step math, and Python snippets
- `src/components/`: site chrome, `PlaygroundFrame`, `Quiz.tsx`, `QuizReview.tsx`, `KeyboardShortcuts.astro`, KaTeX/plot layers (`src/components/plot/`), glossary, comparison UI
- `src/pages/`: `/`, `/topics/*`, `/compare/`, `/checklist/`, `/glossary/`, `/formulas/`, `/review/`, `/search-index.json`
- `src/offline/`, `scripts/check-no-external.mjs`, `scripts/check-live-headers.mjs`: service worker (`258` URLs), offline check, live header/CDN QA
- `scripts/run_snippets.py`, `scripts/make_fixtures.py`: `.venv` Python snippet check (`61/61`) & JSON fixtures
- `tests/`: Vitest suites (`mathSections.test.ts`, `formulas.test.ts`, `quizStore.test.ts`, `headers.test.ts`, etc.) + `tests/e2e/` Playwright specs
- Docs: `PRODUCT.md`, `DESIGN.md`, `.impeccable/design.json`, `README.md`, `docs/vercel-security-runbook.md`, `Vault-MLEasy/`

## Invariants & Gotchas
- Export every playground via `withPlaygroundBoundary`; register wrapped islands (`Quiz`, `QuizReview`) in `tests/components/playgroundBoundary.test.ts`; keep `PlaygroundFrame` titles unique.
- Strict offline-first: zero external fonts, CDNs, or runtime fetches (`npm run check:offline` must pass).
- Math/code contracts: `mathSections.test.ts` enforces lesson math markers; Python snippets must pass `npm run -s snippets:check` (use direct `statsmodels.regression.linear_model.OLS` imports to avoid Windows App Control DLL blocks on `tsa.statespace`); wrap multi-column MDX tables in `<div class="table-scroll">`.
- Design tokens: flat `1px` full borders, `--scrim`, `KaTeX_Main`; keep `footer.site-footer` pure attribution text (asserted by `tests/e2e/site.spec.ts`).
- Windows Playwright: clear `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`, set `PLAYWRIGHT_PREVIEW_PORT`, and run in sequential batches.
- Commands: `npm test`, `npm run check`, `npm run build`, `npm run check:offline`, `npm run -s snippets:check`, `npm run e2e`.
- Git hygiene: stage explicitly (`git add <files>`); keep paths repo-relative (no home paths or emails); never merge to `main`, push, or deploy without explicit user confirmation.

## Last Task Brief
- Completed end-to-end code review and fixed all 22 findings (`5` High, `9` Medium, `8` Low/Nit):
  - Data/Python: inline KaTeX (`inWordsHtml`), `texToPlainText`, `throwOnError: true` in `formulas.ts`; prototype-key/`expectedTotals`/`answered` guards + `removeLessonQuizResult` in `quizStore.ts`; direct `OLS`/`add_constant` imports in `python/regression-table/library.py`.
  - Quiz & `/review/`: resolved cards stay mounted with `"Correct."` + `"Hide resolved"` in `QuizReview.tsx`; fixed `"Retry missed"`, partial revisits, and multi-tab/bfcache sync.
  - Chrome/a11y: single-`Esc` & combobox ARIA (`SearchDialog`), `Esc` focus restore + repeat/IME guards (`KeyboardShortcuts`), WCAG 1.4.13 hover bridge + `Esc` dismiss (`Term`/`Base`), `hidden` filter + `hashchange` reveal (`formulas.astro`), updated `sources`/`404`/`check-live-headers.mjs`.
  - Plots/playgrounds: `Plotly.toImage` 3D PNG export, 3-stage `playgroundUrlState` replay + split toggle groups, dark-mode canvas palettes (`useTheme.ts`), `<PlotPoints>` clipPath, empty `PlotLegend` elision, `Playback` external pause, `CsvUpload` race guard, `Scaling` + 9 dual-mode memoizations.
- Verified: Vitest `145/145` (`2,069/2,069`), `astro check` `0` errors (`447` files), `build` (`78` pages, `258` SW URLs), `check:offline` OK, `regression-table` OK, Playwright (`site` `384/384`, `offline` `15/15`, `interactive-depth` `3/3`).
- Next action: push `main` to `origin/main` on confirmation, import on Vercel, run `node scripts/check-live-headers.mjs https://<host>`.

## Next Queue
1. Push `main` to `origin/main` when confirmed by user.
2. Verify live Vercel production deployment headers, `/sw.js`, `/_headers` 404, `/robots.txt`, and `/sitemap.xml`.
