# MLEasy Memory

## Snapshot
- `project`: MLEasy — offline-first interactive ML learning site (plain English, step-by-step math, from-scratch + Python code, 2D/3D playgrounds)
- `stack`: Astro 7.4.12, React 19.3.1, TypeScript 6.0.3, KaTeX 0.19.1, Plotly gl3d 4.3.0, Vitest 5.1.0, Playwright 1.65.1, Node >=20.12
- `branch`: `main`
- `commit`: `dd4d378` (+ code review fixes committed locally)
- `inventory`: 61 lessons across 13 sections (61/61 with `## The idea`), 74 playgrounds (24 with 1-click "Try This" presets), 0 planned, 139/139 `/checklist/` mapped, `/formulas/` (233 cards), `/review/` (305 quiz questions + JSON backup), `/compare/` (`MethodFinder` + table)
- `gates`: Vitest `150/150`, `astro check` `0` errors (`457` files), `build` (`78` pages, `298` SHA-384 SRI tags, `sw.js` `265` URLs), `check:offline` OK, `npm audit --omit=dev` `0` vulns, Playwright `406/406` (`engagement-security` `4`, `interactive-depth` `3`, `site` `384`, `offline` `15`)

## Architecture Map
- `src/data/`: `sections.ts` (61 lessons), `checklist.ts` (139), `glossary.ts`, `sources.ts`, `formulas.ts`, `quizStore.ts`, `studyProgress.ts` (last lesson + 64 KB JSON backup), `playgroundExperiments.ts` (24 preset sets), `methodFinderData.ts` (21 methods)
- `src/ml/`: pure TS ML/stats engines verified vs Python; `csv.ts` sanitises formula-prefix labels
- `src/playgrounds/`: 74 React playgrounds (`*Playground.tsx` + pure `*State.ts`)
- `src/content/topics/`: 61 MDX lessons (`## In one line` `<= 2` inline math spans, `## The idea`, step-by-step math, Python)
- `src/components/`: `PlaygroundFrame`, `Quiz.tsx`, `QuizReview.tsx`, `MethodFinder.tsx`, `KeyboardShortcuts.astro`, `plot/`
- `src/pages/`: `/`, `/topics/*`, `/compare/`, `/checklist/`, `/glossary/`, `/formulas/`, `/review/`, `/search-index.json`
- `src/offline/`, `public/.well-known/security.txt`, `scripts/`: build-time SHA-384 SRI, SW (`265` URLs), offline & live-header QA
- `tests/`: Vitest (`languageConsistency`, `mathSections`, `playgroundExperiments`, `studyProgress`, `methodFinder`, `playgroundBoundary`, etc.) + `tests/e2e/`

## Invariants & Gotchas
- Wrap every playground via `withPlaygroundBoundary`; register wrapped islands (`Quiz`, `QuizReview`, `MethodFinder`) in `tests/components/playgroundBoundary.test.ts`; keep `PlaygroundFrame` titles unique.
- Strict offline-first: zero external fonts/CDNs/fetches (`npm run check:offline`); exclude `/.well-known/security.txt` from SW precache (`NOT_SAVED`).
- Language/math contracts: `languageConsistency.test.ts` enforces `## The idea` and `<= 2` inline math spans in `## In one line` (61/61); `mathSections.test.ts` enforces math markers; wrap multi-column MDX tables in `<div class="table-scroll">`.
- UI invariants: flat `1px` borders, `--scrim`, `KaTeX_Main`; keep `footer.site-footer` pure attribution text; keep `#home-progress` above `.section-grid`; render `MethodFinder` as cards (no `tr[data-slug]` or `.table-scroll`).
- Windows Playwright: clear `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`, set `PLAYWRIGHT_PREVIEW_PORT`, run in sequential batches.
- Git hygiene: stage explicitly (`git add <files>`); repo-relative paths only; never push or deploy without explicit user confirmation.

## Last Task Brief
- Completed code review of `dd4d378` and applied all 6 fixes:
  1. `PlaygroundFrame.tsx` clears active "Try This" chip and takeaway on manual slider/control changes.
  2. `quizStore.ts` / `studyProgress.ts` dispatch `mleasy-progress-change` so `Base.astro` sidebar checkmarks and `index.astro` update immediately in the same tab.
  3. `index.astro` validates `lastLesson` against DOM-built `validSlugs`; `playgroundExperiments.ts` splits `AbPitfallsPlayground` peeking vs metrics presets (`g0`) and adds 1% rare positives preset to `RocCalibrationPlayground`.
  4. `QuizReview.tsx` defers `URL.revokeObjectURL` (`1000ms`) and wraps `file.text()` in `try/catch`; `studyProgress.ts` checks both UTF-16 and UTF-8 byte lengths against 64 KB.
  5. Added unit tests in `tests/offline/sri.test.ts`, `headers.test.ts`, `playgroundUrlState.test.ts`, `csv.test.ts`, and updated `playwright.config.ts` (`PLAYWRIGHT_PREVIEW_PORT` + `--force`).
- Verified: Vitest `150/150`, `astro check` `0` errors (`457` files), `build` (`78` pages, `298` SRI tags), `check:offline` OK, Playwright `engagement-security` `4/4` + `interactive-depth` `3/3`.

## Next Queue
1. Push `main` to `origin/main` when confirmed by user.
2. Run `node scripts/check-live-headers.mjs https://ml-easy.vercel.app` after Vercel deploys.
