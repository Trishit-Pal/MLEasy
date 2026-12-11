# MLEasy Memory

## Snapshot
- `project`: MLEasy — offline-first interactive ML learning site (plain English, step-by-step math, from-scratch + Python code, 2D/3D playgrounds)
- `stack`: Astro 7.4.12, React 19.3.1, TypeScript 6.0.3, KaTeX 0.19.1, Plotly gl3d 4.3.0, Vitest 5.1.0, Playwright 1.65.1, Node >=20.12
- `branch`: `main`
- `commit`: `7ebcd53` (+ local language, security, and engagement overhaul)
- `inventory`: 61 lessons across 13 sections (61/61 with `## The idea`), 74 playgrounds (24 with 1-click "Try This" presets), 0 planned, 139/139 `/checklist/` mapped, `/formulas/` (233 cards), `/review/` (305 quiz questions + JSON backup), `/compare/` (`MethodFinder` + table)
- `gates`: Vitest `149/149`, `astro check` `0` errors, `build` (`78` pages, `298` SHA-384 SRI tags, `sw.js` `265` URLs), `check:offline` OK, `npm audit --omit=dev` `0` vulns, Playwright `406/406` (`engagement-security` `4`, `interactive-depth` `3`, `site` `384`, `offline` `15`)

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
- Completed all 3 pillars of `language_security_engagement_plan.md`:
  1. **Language**: added `## The idea` to all 14 dense stats/inference/experiments/advanced lessons (61/61 uniform), simplified 4 probability intros (`<= 2` inline math spans in `## In one line`), unified British spelling, added `tests/content/languageConsistency.test.ts`.
  2. **Security**: explicit CSP sub-directives (`connect-src`, `worker-src`, `manifest-src`, `media-src`, `frame-src`), build-time SHA-384 SRI on 298 `/_astro/` tags, RFC 9116 `public/.well-known/security.txt` + header parity, URL-hash / 64 KB `localStorage` / CSV formula-prefix bounds, `css-what ^8.1.0` override (`npm audit --omit=dev` = 0).
  3. **UX**: 1-click "Try This" experiments on 24 playgrounds (`PlaygroundFrame.tsx`), Home/Sidebar progress + `mleasy-last-lesson` + offline JSON backup (`studyProgress.ts`, `QuizReview.tsx`), and `MethodFinder` on `/compare/`.
- Verified: Vitest `149/149`, `astro check` 0 errors, `build` (78 pages, 298 SRI tags, 265 SW URLs), `check:offline` OK, Playwright `406/406`.

## Next Queue
1. Push `main` to `origin/main` when confirmed by user.
2. Run `node scripts/check-live-headers.mjs https://ml-easy.vercel.app` after Vercel deploys.
