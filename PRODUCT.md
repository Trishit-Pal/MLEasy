# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Teachers and presenters** running live demonstrations on a classroom projector (`1024x768`) or screen share using Classroom Mode.
- **Solo learners and interview candidates** studying or revising machine learning, probability, and statistics for entry-level Data Scientist, ML Scientist, and AI Scientist roles.
- Many readers do not speak English as a first language and have only school math and basic Python (loops and functions).

## Product Purpose

Teach machine learning, probability, and statistics in simple English from the core intuition through step-by-step math, hand calculations, real Python code, and interactive graphs—so studying the site alone is enough to understand each idea end to end and track readiness against an interview checklist.

## Positioning

Unlike textbooks or notebook sites that split prose, plots, and code across separate tools, MLEasy enforces **one numerical source of truth**: every interactive graph, from-scratch NumPy implementation, library call (`scikit-learn`, `SciPy`, `statsmodels`, `pandas`, `PyTorch`), and hand-calculated math step agrees numerically through automated fixtures and Python assertions, packaged as a zero-dependency-at-runtime static site that runs 100% offline after a single visit.

## Operating Context

- **Classroom projection:** `data-classroom="on"` enlarges root typography (`137.5%`), thickens graph strokes (`1.6x`), collapses the sidebar below the lesson, and preserves zero horizontal overflow at `1024x768`.
- **Solo study & mobile review:** Single-column reading flow on phones (`390px` upwards) with touch-friendly sliders, draggable SVG points, and scrollable formula boxes.
- **Offline environments:** Service worker precaches the entire built site (`dist/`) with zero external requests so classrooms and learners on restricted networks can work without internet after one load.

## Capabilities and Constraints

- **Architecture:** Static Astro 7 + MDX + React 19 + TypeScript build; KaTeX math rendered at build time; `d3-scale` + SVG/canvas 2D graphs; lazy-loaded `plotly.js-gl3d-dist-min` for 3D loss surfaces.
- **No backend or browser Python:** No accounts, logins, server APIs, practice exercise graders, or in-browser Python execution.
- **Local persistence only:** `localStorage` stores only theme (`mleasy-theme`), classroom mode (`mleasy-classroom`), `/checklist/` topic ticks (`mleasy-checklist`), and browser-local quiz scores (`mleasy-quiz`). All features degrade gracefully when storage throws or JavaScript is off.
- **Content & truth rules:** Simple English (short sentences, one idea per sentence, no idioms, no undefined phrasal verbs); `<Term id="...">` glossary tags on first use of jargon; zero `NaN`, `Infinity`, `"undefined"`, or e-notation printed on any page ("not defined" in words instead).
- **Undecided / deferred:** Production hosting provider (static host at domain root, chosen later) and optional `umap-learn` installation are explicitly open decisions.

## Brand Commitments

- **Name:** `MLEasy` (wordmark `ML` + accented `Easy`).
- **Attribution footer:** `This project is developed by Trishit Pal for learning purposes only.`
- **Voice:** Direct, honest, concrete, and classroom-ready; never hides library differences (`ddof`, interpolation rules, conventions) or math conditions.

## Evidence on Hand

- 61 published lessons in `src/content/topics/` (42 ML lessons across 9 sections + 19 probability, inference, experimentation and advanced lessons) with 74 interactive playgrounds in `src/playgrounds/`.
- Real saved Python outputs (`scratch.out.txt`, `library.out.txt`) and assertion scripts (`check.py`) in `python/*/`.
- Automated reference fixtures in `tests/fixtures/` generated from NumPy, SciPy, scikit-learn, pandas, and PyTorch.
- 139-topic probability and statistics interview checklist (`src/data/checklist.ts`, `/checklist/`).
- No third-party testimonials, customer counts, or external benchmarks exist; none may be invented.

## Product Principles

1. **One Source of Numerical Truth:** Graphs, hand calculations, from-scratch NumPy, and library outputs are verified against the same fixtures and assertions.
2. **Plain Words Before Symbols:** Every concept begins with an everyday story and picture before introducing notation, and every formula includes "in words", a symbol table, and a worked number example.
3. **Built for the Back Row and the Offline Phone:** Every layout, control, and graph stays legible on a `1024x768` projector, usable on a `390px` phone, and functional offline.
4. **Edge Cases Speak Clearly:** Sliders pushed to extremes, zero-spread data, empty rows, or blocked browser storage produce plain-English guidance—never `NaN` or silent failure.

## Accessibility & Inclusion

- **Color-blind-safe charts:** Okabe-Ito palette paired redundantly with distinct line dash patterns and marker shapes (`circle`, `diamond`, `square`, `triangle`, `triangle-down`, `star`, `cross`).
- **Keyboard & assistive support:** Focus-visible rings (`3px solid`), `N`/`P` + arrow keys to select and move graph points, `aria-live` status readouts, skip link, and semantic table/figure markup.
- **Motion & JS resilience:** `prefers-reduced-motion: reduce` disables transitions and auto-scroll; prose, KaTeX math, code blocks, and checklist links remain fully readable with JavaScript disabled.
