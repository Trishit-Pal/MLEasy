# MLEasy

A website that teaches machine learning and statistics in simple English, with graphs you can play with.
The course has 53 lessons across 11 sections (including 5 lessons in **Probability and distributions** and 6 lessons in **Statistical inference**) plus a [probability and statistics checklist](/checklist/) of 139 topics saved in the browser.
The design and all decisions are in `docs/superpowers/specs/2026-11-17-mleasy-design.md` and `docs/superpowers/specs/2026-11-26-statistics-checklist-design.md`.

## See the site

```
npm install        # first time only
npm run build
npm run preview    # then open http://localhost:4321
```

The preview saves the whole site in your browser for the address `localhost:4321`, so it also works without
internet. Because of this, another project that you open later at the same address will show MLEasy pages.
To remove the saved copy: open the developer tools of the browser, go to Application, then Service workers, and
click Unregister. Then go to Storage and click Clear site data.

While writing lessons, `npm run dev` shows changes as you save.

## Check that everything works

| Command | What it checks |
| --- | --- |
| `npm test` | The maths behind the graphs agrees with scikit-learn; the CSV reader handles bad files |
| `npm run snippets:check` | Every Python snippet runs, agrees with scikit-learn, and matches the output shown on the page |
| `npm run check` | Types |
| `npm run build` then `npm run check:offline` | No page loads anything from another server |
| `npm run build` then `npm run e2e` | A real browser walks through the lesson: sliders, drag, playback, CSV upload, phone and projector sizes |

The Python snippets need the project's own Python environment (first time only):

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Where things are

| Folder | What is in it |
| --- | --- |
| `src/content/topics/<section>/<topic>.mdx` | One file per lesson: text, quiz, summary facts |
| `src/playgrounds/` | The interactive graph of each lesson |
| `src/components/plot/` | Shared graph parts: 2D graph, 3D surface, playback, sliders, CSV upload |
| `src/ml/` | The algorithms behind the graphs, in plain TypeScript |
| `src/data/sections.ts` | The list of all sections and lessons (the side menu is built from it) |
| `src/data/glossary.ts` | Every special word and its meaning |
| `python/<topic>/` | The Python code shown in a lesson (`scratch.py`, `library.py`) and its saved output |
| `scripts/` | Helpers: run the snippets, make reference numbers, check for outside files |
| `tests/` | Unit tests and the browser walk-through |

## After changing a Python snippet

```
npm run snippets          # run the snippets again and save what they print
npm run snippets:check    # confirm they still agree with scikit-learn
```

The page shows the saved output files, so output is never typed by hand.
