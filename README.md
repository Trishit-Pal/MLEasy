# MLEasy

**Live site:** https://ml-easy.vercel.app/

A static, offline-first website that teaches machine learning and statistics in simple English, with interactive graphs you can play with. Every lesson combines intuition, step-by-step math, from-scratch and library Python code with verified outputs, and a 5-question quiz.

## What is inside

- **61 lessons across 13 sections** (starter math, core ML, optimization, regression, classification, trees and ensembles, unsupervised learning, neural networks, probability, inference, experimentation, and advanced foundations)
- **74 interactive 2D and 3D playgrounds** with live parameter sliders, draggable points, step-by-step playback, client-side CSV upload, shareable URL state, and 2x PNG export
- **[Formulas quick reference](https://ml-easy.vercel.app/formulas/):** 21-symbol notation key and 233 displayed equations extracted directly from the lessons with plain-English summaries
- **[Quiz review](https://ml-easy.vercel.app/review/):** browser-local mastery tracking across all 305 quiz questions with inline missed-question practice
- **[Compare](https://ml-easy.vercel.app/compare/):** side-by-side algorithm strengths, weaknesses, and key settings
- **[Checklist](https://ml-easy.vercel.app/checklist/):** 139 probability and statistics interview topics with browser-saved ticks
- **[Glossary](https://ml-easy.vercel.app/glossary/) & [Sources](https://ml-easy.vercel.app/sources/):** plain-English term definitions with lesson backlinks, dataset origins, and pinned verification library versions
- **Offline-first & accessible:** full service-worker caching, `Ctrl+K` offline search, `?` keyboard shortcuts, dark theme, and classroom projector mode

Product scope, design tokens, and deployment security configuration are documented in [PRODUCT.md](PRODUCT.md), [DESIGN.md](DESIGN.md), [docs/vercel-security-runbook.md](docs/vercel-security-runbook.md), `docs/superpowers/specs/2026-11-17-mleasy-design.md`, and `docs/superpowers/specs/2026-11-26-statistics-checklist-design.md`.

## Run locally

```powershell
npm install        # first time only
npm run build
npm run preview    # then open http://localhost:4321
```

`npm run preview` registers the service worker so the site works offline at `localhost:4321`. To clear it later in your browser, open DevTools -> Application -> Service workers -> Unregister, then Storage -> Clear site data.

While writing or editing lessons, `npm run dev` serves live updates without caching old pages.

## Check that everything works

| Command | What it checks |
| --- | --- |
| `npm test` | TypeScript ML/stats engines match Python reference fixtures; CSV parser, formula extractor, and quiz store edge cases |
| `npm run snippets:check` | Every Python snippet runs, agrees with library code, and matches the saved output shown on the page |
| `npm run check` | TypeScript and Astro diagnostics |
| `npm run build` then `npm run check:offline` | Zero external network requests in built HTML, CSS, and JS |
| `npm run build` then `npm run e2e` | Playwright browser suite across all lessons, offline service worker, `/formulas/`, `/review/`, and keyboard shortcuts |
| `node scripts/check-live-headers.mjs https://ml-easy.vercel.app` | Live production security headers, CDN `Cache-Control`, `/sw.js`, `/_headers` 404, custom 404, and `/sitemap.xml` |

The Python snippets require a local `.venv` (first time only):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Where things are

| Path | What is in it |
| --- | --- |
| `src/content/topics/<section>/<topic>.mdx` | One file per lesson: intuition, math steps, code blocks, summary card, quiz |
| `src/playgrounds/` | Interactive 2D/3D playgrounds (`*Playground.tsx` + pure `*State.ts`) |
| `src/components/plot/` | Shared plot primitives: 2D SVG/Canvas, 3D Plotly `gl3d`, playback, PNG export, URL state, CSV upload |
| `src/ml/` | Pure TypeScript ML and statistics engines verified against Python |
| `src/data/` | Canonical course map (`sections.ts`), `checklist.ts`, `glossary.ts`, `sources.ts`, `formulas.ts`, `quizStore.ts`, `searchIndex.ts` |
| `src/offline/` | Service worker generator, precache manifest, and dev-mode removal worker |
| `python/<topic>/` | From-scratch and library Python snippets with saved `*.out.txt` outputs |
| `scripts/` | Snippet runner, fixture generator, offline leak check, and live Vercel header check |
| `tests/` | Vitest unit/content suites and Playwright E2E specs |
| `vercel.json`, `public/_headers` | Security headers (`X-Frame-Options`, `frame-ancestors`, HSTS, COOP/CORP) and CDN cache rules |

## After changing a Python snippet

```powershell
npm run snippets          # run the snippets again and save what they print
npm run snippets:check    # confirm they still agree with the library implementation
```

Lesson pages import the saved `*.out.txt` files directly, so printed outputs are never typed by hand.
