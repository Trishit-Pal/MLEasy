# MLEasy — plan for an interactive machine learning teaching site

## Context

The project folder is empty. The goal is a website that
teaches machine learning algorithms, simple to advanced, in simple English, so that studying the site alone is
enough to understand them end to end. It is **teaching material**: shown live on a projector or screen share,
and reopened by learners afterwards to revise alone.

Learners know basic Python (loops, functions) and school math. Nothing else is assumed.

## What was decided in the interview (the user's choices)

| Area | Decision |
|---|---|
| Use | Shown live in class AND read alone later |
| Scope | Classical ML + optimizers + neural network basics: 42 topics, 9 sections (list below) |
| Math | Plain-English idea and picture first, then formulas one step at a time, every symbol explained |
| Python code | From scratch in NumPy (about 20-50 lines, comment on almost every line, walk-through below), then the same problem with scikit-learn. Shown with real output and a copy button. Not runnable in the page |
| Neural net library | scikit-learn first, then a short PyTorch version |
| Graph data | Built-in toy datasets, click to add / drag points, step-by-step training playback, CSV upload |
| CSV rules | Learner picks 1-2 number columns as inputs and one answer column. Rows with empty cells skipped and counted. Text columns only as class label. First 2,000 rows only, with a notice. Clear message for unreadable files. File never leaves the device |
| 3D | Every topic has a 2D playground. Rotatable 3D added where there is a real third thing to show (about 25-30 topics) |
| Extras | Short quiz per topic, summary card per topic, side-by-side comparison pages. No exercises, no progress tracking, no accounts |
| Look | Clean light theme by default, dark switch, "classroom mode" (bigger text), full-screen button on every graph |
| Page layout | One long page per topic, read top to bottom; side list of sections and "on this page" links; graphs full width with a full-screen button; same single column on phones |
| Project folder | Moved outside OneDrive: built in `C:\Projects\MLEasy` (OneDrive locks and slows the many small files a web project installs). Backup is through git. The empty OneDrive folder is left as it is |
| In class | Teacher and learners all use the public link; learners open it once with internet, then it works offline for them. No "serve from my laptop over Wi-Fi" mode |
| Extra Python installs | PyTorch and umap-learn are NOT installed now. Ask the user again when the neural network and UMAP topics are built |
| Hosting | Public link, and keeps working offline once opened; can also be run from the teacher's laptop |
| Build order | Site frame + ONE complete sample topic first, user reviews, then the approved pattern is repeated in batches |

## Not building (non-goals)

Deep learning beyond basics (CNN, RNN, transformers), reinforcement learning, generative models, a Python crash
course, running Python in the browser, logins, progress tracking, practice exercises, automatic data cleaning
of uploaded files.

## What would make it a failure

- Jargon used before it is explained, or a formula with an unexplained symbol.
- A graph, the from-scratch code and the scikit-learn code giving different answers for the same data.
- Printed output on the page that was typed by hand instead of coming from a real run.
- A graph that freezes or shows nonsense when a slider is pushed to an extreme.
- Anything that needs internet in the classroom after the first visit.

## Topic list (approved)

0. **Starter lessons** — What is ML; NumPy basics; Vectors and matrices; Slopes, derivatives, gradients; Probability basics
1. **Core ideas** — Train/test split and cross-validation; Overfitting vs underfitting; Feature scaling and encoding; Metrics; Hyperparameter tuning
2. **Optimization** — Gradient descent; Stochastic and mini-batch GD; Momentum and Nesterov; AdaGrad and RMSProp; Adam; Learning rate schedules
3. **Regression** — Linear regression; Polynomial regression; Ridge, Lasso, Elastic Net
4. **Classification** — Logistic regression; Softmax; K-nearest neighbours; Naive Bayes; SVM and kernels
5. **Trees and ensembles** — Decision tree; Bagging and random forest; AdaBoost; Gradient boosting; XGBoost / LightGBM
6. **Unsupervised** — K-means; Hierarchical clustering; DBSCAN; Gaussian mixtures (EM); PCA; t-SNE and UMAP; Anomaly detection
7. **Neural networks** — Perceptron; Multi-layer network and activations; Backpropagation; Training tricks
8. **Wrap-up** — Which algorithm when; One full project start to end

## Every topic page follows the same order

1. **In one line** — what it does, plus one everyday example
2. **The idea** — a short story and a picture, no formulas
3. **Play with it** — the 2D playground (and 3D where it teaches something)
4. **How it works, step by step** — playback: play, pause, step forward, step back
5. **The math, one step at a time** — each formula followed by "in words" and a symbol table
6. **Settings that matter** — table of parameters (learned) vs hyperparameters (chosen): what each does, what
   happens when it is too small or too big; each row links to the slider that shows it
7. **Code from scratch (NumPy)** — code, walk-through, real output
8. **Code with a library** — scikit-learn (plus PyTorch on neural net topics), real output
9. **Common mistakes and when it fails**
10. **Summary card** — when to use, strengths, weaknesses, key settings
11. **Quiz** — 5 multiple-choice questions, instant answer with a one-line reason
12. Previous / next topic links

Starter and core-idea pages use the same frame but may skip sections that do not apply (for example, no
"from scratch vs library" split on the NumPy lesson).

## How it gets built (my calls, not asked of the user)

Approaches considered:

- **A. Static site made of content pages with small interactive widgets (chosen).** Astro + MDX. Each topic is
  one text file; graphs are small React widgets that load only when scrolled into view. Output is plain files:
  free to host anywhere, easy to make offline. Best fit for 42 text-heavy pages with a few live parts each.
- B. One big single-page app (Next.js or Vite + React). Fine for the widgets, but more moving parts for what is
  mostly reading material, and heavier pages.
- C. Python notebooks or a Streamlit/Jupyter Book site. Real Python, but needs a server or a huge in-browser
  download, weak drag/click interaction, poor offline story. Rejected by the "show code + output" choice.

Pieces:

- **Site**: Astro (latest stable), MDX content, React for widgets, TypeScript.
- **Math**: KaTeX, rendered while building (no network needed when reading). Reviewer's note, to confirm as
  the first spike of Milestone 1: on the current Astro (reported as 7.x) the default Markdown processor
  changed, so remark-math + rehype-katex need `@astrojs/markdown-remark` with the `unified` processor set in
  `astro.config.mjs`. KaTeX CSS and fonts come from npm, not a CDN. Also check that spaces around inline
  components such as `Term` survive the build.
- **Code display**: Astro's built-in highlighter, copy button.
- **2D graphs**: one shared own component (SVG for axes/points/lines, canvas for coloured decision regions,
  `d3-scale` for axes). Chosen over a chart library because click-to-add and drag-a-point are first-class here
  and awkward in chart libraries.
- **3D graphs**: Plotly's 3D-only bundle (`plotly.js-gl3d-dist-min`, about 1.7 MB, its own chunk), loaded
  only when a 3D graph scrolls into view. Turn off the "send to cloud" toolbar button (`showSendToCloud:
  false`) so no data can leave the page. Free a 3D graph when it scrolls away (browsers limit how many can be
  live), and fall back to a still image when the device cannot draw 3D (some projector laptops).
- **No layout jumps**: every graph area has a fixed reserved height, so the page does not move when a widget
  finishes loading in the middle of a class.
- **Algorithms behind the graphs**: plain TypeScript in `src/ml/`, one small file per algorithm, no ML library.
  All randomness uses a seeded generator so the class sees the same result every time; a "new random data"
  button changes the seed.
- **Python snippets**: real files in `python/<topic>/scratch.py` and `library.py`. A script runs each one and
  saves what it prints next to it; the page shows that saved output. Nobody types output by hand.
- **Python setup**: a project-local `.venv` with a pinned `requirements.txt`, so the global Python is not
  touched. Already on the machine: Python 3.11, NumPy 1.26, scikit-learn 1.8, XGBoost 2.0, LightGBM 4.1.
  PyTorch (CPU build) and umap-learn are needed only for the neural network and UMAP topics; ask the user
  before installing them into the venv at that time.
- **One source of truth check**: a script writes small reference results from scikit-learn to JSON; the
  TypeScript algorithms are tested against them (Vitest), and each `scratch.py` asserts it agrees with
  scikit-learn. Graph = from-scratch code = library, within a small tolerance (1e-3, comparing the fully
  trained run, since gradient descent only gets close to the exact answer). The toy datasets are generated
  once in Python and saved as JSON that both Python and the browser read, because the two cannot share a
  random number generator. The saved-output check compares numbers with a tolerance, not exact text, so it
  does not break on another machine.
- **Offline**: every library and font is bundled (nothing from other servers). A small hand-written service
  worker (about 40 lines, file list generated from the build output) saves the whole site on first visit.
  Chosen over the PWA plugin, which was rewritten weeks ago and has open offline bugs. The page shows
  "Saved for offline" once everything is stored, so the teacher knows when it is safe to disconnect, and
  "New version available, reload" after the site is updated, so learners do not stay on an old copy.
  For the laptop: `npm run preview`.
- **Hosting**: plain static output, published at the root of its own address (Cloudflare Pages, Vercel, or a
  GitHub Pages user site), not in a sub-folder, so links written inside topic files cannot break. Host chosen
  after the sample topic is approved.
- **Summary and comparison pages**: each topic file carries its summary facts (use when, strengths, weaknesses,
  key settings) in its header; the comparison pages are built from those, so they never drift apart.
- **Glossary**: one file of terms; a word marked as a term shows its meaning on hover/tap and links to the
  glossary page. The first use of every jargon word on a page must be marked.

Folder layout:

```
src/content/topics/<section>/<topic>.mdx   one file per topic (text, quiz, summary facts)
src/playgrounds/<topic>.tsx                the topic's graph widget, built from shared parts
src/components/                            Plot2D, Surface3D, Playback, Sliders, DatasetPicker,
                                           CsvUpload, Quiz, SummaryCard, Term, CodeBlock
src/ml/                                    algorithms, datasets, seeded random, csv reader
src/layouts/, src/pages/                   page frame, home, section lists, glossary, comparisons
python/<topic>/                            scratch.py, library.py, saved outputs
scripts/                                   run_snippets.py, make_fixtures.py
tests/                                     algorithm tests against scikit-learn reference results
docs/superpowers/specs/                    this design, saved in the project
```

## Edge cases the shared parts must handle (built once, used by every topic)

**Graphs and sliders**
- Learning rate too high: numbers explode. Stop playback, keep the last sane picture, show "The steps got too
  big and the model blew up. Try a smaller learning rate." Never draw NaN or infinity.
- No points, one point, all points identical, all points in one class, two points on top of each other, all x
  the same: show a plain message instead of a broken fit.
- A setting larger than the data allows (k bigger than number of points, more clusters than points, tree depth
  on 3 points): clamp it and say so.
- Reset button on every playground; every slider shows its current value and its default.
- Slow algorithms (SVM, t-SNE, hierarchical clustering, boosting with many trees): cap the number of points,
  show the cap, and run in a background worker if a step takes longer than a frame.
- Step back in playback works by keeping the history of steps, with a cap on history length.

**CSV upload**
- Comma, semicolon or tab separated; with or without a header row; quoted cells; Windows line endings; a
  stray byte-order mark at the start.
- Empty file, header only, fewer than 2 usable rows, no number columns, a chosen column that is constant,
  an answer column with one class only (or more classes than the palette has colours): clear message, no crash.
- Numbers with thousands separators or text mixed in: those rows count as "skipped" and the count is shown.
- Over 2,000 rows: first 2,000 used, notice shown. File size limit before reading at all.
- Inputs on very different scales: offer a "scale the inputs" switch, on by default, and explain why.
- Regression topics need a number answer; classification topics need a label answer; clustering needs none.
  The column picker only offers columns that fit the topic.
- Cell text is always shown as text, never as page markup.

**Teaching use**
- Projector: readable from the back at 1024x768 in classroom mode; thick lines; graph colours safe for
  colour-blind viewers, and classes also differ by marker shape.
- Phone: page readable, sliders usable by touch, drag works with a finger, 3D falls back to a still image
  with a "load 3D" button on small or weak devices.
- Keyboard: all sliders and buttons reachable; playback has keys (space, arrows) for presenting.
- Reduced-motion setting respected: no auto-play.
- Theme and classroom mode remembered on the device.
- JavaScript off or a widget fails to load: the text, math and code still read fine, with a note where the
  graph would be.

**Content**
- Simple English rules for every page: short sentences, one idea per sentence, everyday words, no idioms or
  slang (many learners may not have English as a first language), a worked example with small numbers before
  any general formula.
- Same symbols everywhere (one notation page: x, y, w, b, n, learning rate).
- Same small datasets reused across topics so learners compare algorithms on familiar data.
- Each topic lists what to read first.
- Python snippets pinned to the library versions used to produce the outputs; versions shown on the page.

## Build order

**Milestone 1 — frame + sample topic (then stop for review)**
- Project setup, page frame, navigation by section, light/dark, classroom mode, glossary.
- Shared parts: Plot2D (points, lines, regions, click-add, drag), Surface3D, Playback, Sliders, DatasetPicker,
  CsvUpload, Quiz, SummaryCard, CodeBlock, Term.
- Python snippet runner and the scikit-learn reference check.
- Sample topic: **Linear regression with gradient descent**, complete, all 12 parts:
  2D: points + fitted line, drag a point / add an outlier, noise and point-count sliders, learning rate and
  number-of-steps sliders, playback of the line moving; 3D: the loss bowl over (w, b) with the path walked.
- User reviews wording level, layout, graphs, code style. Changes are made to the shared pattern.

**Milestone 2** — Starter lessons, Core ideas, Optimization (the 3D loss surface from M1 is reused for every optimizer, side-by-side races between optimizers).
**Milestone 3** — Regression, Classification.
**Milestone 4** — Trees and ensembles.
**Milestone 5** — Unsupervised.
**Milestone 6** — Neural networks, Wrap-up, comparison pages.
**Milestone 7** — Offline saving, publish to the chosen host, full read-through and check on projector size and phone.

Each topic in M2-M6 is done when: the page has all its parts, its Python files run and agree with scikit-learn,
its algorithm test passes, its playground survives the edge cases above, and every jargon word is marked.

## Small calls already made (mine)

- The sample topic is the **Linear regression** page itself (it teaches the line, the loss, and gradient
  descent as the way to find it; the Optimization section later goes deeper on gradient descent).
- On regression playgrounds an uploaded CSV uses one input column (a 2D graph has room for one input and the
  answer); classification and clustering use two.
- CSV file size limit 5 MB; playback keeps the last 500 steps.
- Theme and classroom mode stored on the device and applied before the page paints (no flash).
- Milestone 1 is reviewed locally with `npm run preview`; nothing is published until a host is chosen.
- Tests: Vitest for `src/ml/` and the CSV reader, plus one Playwright walk-through of the sample topic.

## Left to the builder

Exact colours and type, slider ranges and defaults per topic, quiz wording, which toy datasets each topic
offers, which topics get 3D (guided by "is there a real third thing to show"), internal component APIs.

## First steps after approval

1. Create `C:\Projects\MLEasy`, `git init` there, and save this design as
   `docs/superpowers/specs/2026-11-17-mleasy-design.md`. All work happens in that folder from then on
   (later sessions should be started from it).
2. Write the detailed task plan for Milestone 1 only (superpowers:writing-plans). Later milestones get their
   plan after M1 is reviewed, since the review will change the pattern.
3. Build Milestone 1 test-first for `src/ml/` and the CSV reader.

## How to check it works

- `npm run test` — algorithms match scikit-learn reference results; CSV reader handles the bad-file list.
- `python scripts/run_snippets.py --check` — every snippet runs, agrees with scikit-learn, and the saved
  output on the page matches a fresh run.
- `npm run build` then `npm run preview` — open the sample topic in a real browser (Playwright): move every
  slider to both ends, add and drag points, play / pause / step back, upload a good CSV and each kind of bad
  CSV, switch theme and classroom mode, go full screen, resize to phone width and to 1024x768.
- Offline (M7): load once, turn the network off in the browser, reload and visit every topic.
- Build fails if any page requests a file from another server.
