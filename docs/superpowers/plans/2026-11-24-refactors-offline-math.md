# MLEasy — refactors, offline saving (Milestone 7), and a deeper math walk-through (Milestone 8)

## Context

All 42 lessons exist and pass their checks (1,458 unit tests, 364 browser tests). A code review on 2026-11-24
found no open bugs but many quality problems: the same small helpers copied into up to 18 files, four files that
do too much (`Plot2D.tsx`, `Surface3D.tsx`, `scripts/make_fixtures.py`, `tests/e2e/lessons.spec.ts`), and about
ten files that hold two or three playgrounds each. The user asked for three things, in this order:

1. Do the refactors, shared helpers first.
2. Build Milestone 7 (offline saving; plan already written and committed).
3. Make the lessons a bit more detailed. Answers to my two questions: the extra detail goes into the
   **math walk-through** ("The math, one step at a time"), and for formulas: **add what is missing, remove nothing**.

Work happens in `C:\Projects\MLEasy`. Method as before (the user's standing instruction): a fresh subagent per
task, test-first, a review after each task, one whole-branch review at the end of each part. No merge to `main`
and no publishing without the user.

## Part 1 — Refactors (branch `milestone-7`, before the offline work)

**Rule for every step:** behaviour must not change. No test assertion is loosened or removed; the number of
tests never goes down; all checks stay green after each commit; no lesson text changes. New shared helpers get
their own unit test first (RED → GREEN), then the copies are deleted.

### 1a. Shared helpers first (one commit per helper group)

| New shared home | What moves there | Replaces |
|---|---|---|
| `src/components/plot/format.ts` | `percent(share)`, `percentTo1(share)`, `plural(count, word)`, exported `NO_VALUE`, `orDash(value, format)` | `percent` in 14 playground files (three behaviours under one name today: each caller keeps its exact output), `plural` in 7, the dash constant in 6 |
| `src/components/plot/geometry.ts` (next to the existing `clamp`) | `linspace(low, high, count)`, `clampOr(value, range, fallback)` | `linspace`/`along` in 10 files, `within` in 4 state files |
| `src/components/plot/useResetKey.ts` | `useResetKey(dispatch)` → `{ resets, reset }` | the identical reset block in 18 playground components |
| `src/playgrounds/classDataState.ts` | `centreOf`, `isNewDataAction`, `CLASS_SHAPES`, the `moveProbe` clamp | 6 to 10 copies in the class playgrounds' state files |
| `src/components/plot/playbackTiming.ts` | one `SHOW_LAST` | 11 copies with two different values |
| `src/ml/stats.ts` (new) | `mean(values)` | 9 one-line copies in `src/ml` |
| `src/ml/scaling.ts` | `standardizeInputs(points)` → `{ rows, toDataUnits }` | hand-written copies in `logistic.ts`, `softmax.ts`, `networkState.ts`, `trainingState.ts`, `svmState.ts` |
| `src/ml/logistic.ts` | the one `sigmoid` (the overflow-safe form) | second definition in `mlp.ts` (the PyTorch fixture test must still agree within 1e-6) |
| `src/components/plot/MetricTile.tsx`, `ConfusionTable.tsx` | the tile and the 2×2 table | copies in `MetricsPlaygrounds.tsx` and `ProjectPlayground.tsx` |

### 1b. Then the structural splits (one commit per file or family)

- **`Plot2D.tsx` (511 lines, one 377-line function)** → `plotTypes.ts`, `useBoxSize.ts`, `PlotMark.tsx`,
  `PlotLegend.tsx`, `paintHeatmap.ts` (pure), `usePlotInteraction.ts`, one small file per drawing layer;
  `Plot2D.tsx` keeps scales and composition and re-exports its types, so the ~40 importers do not change.
- **`Surface3D.tsx`** → `surfaceTraces.ts` (pure `buildTraces`), `usePlotlyModule.ts`, `useNearScreen.ts`.
- **`src/ml/mlp.ts`** → `mlp.ts` (network, forward, backward), `mlpGradients.ts`, `mlpTraining.ts`; the two
  helpers only tests use (`forwardMasked`, `maskedGradients`) move into `tests/ml/`.
- **Long functions**: `fitSvm` (82 lines), `runOptimizer` (74), and the `view` functions of `backpropState`
  (92), `networkState` (83), `anomalyState` (75), `svmState` (73, plus a memoised `computeModel` stage like the
  other playgrounds) are cut into named steps.
- **One playground per file**: the files that hold 2 or 3 playgrounds (Tree, Logistic, Network, Training,
  Softmax, Svm, Regularized, Pca, Polynomial, Calculus, Metrics, Probability, and their state files) are split;
  the MDX imports and the test files follow. `LinearRegression.tsx` is renamed to `LinearRegressionPlayground.tsx`.
- **Drawing data out of components** into `view()` (`OptimizerPlayground`, `CalculusPlaygrounds`,
  `ProjectPlayground`); `heightGrid` moves to `src/ml/surfaces.ts`.
- **Small ones**: two types both called `KMeansStep` (rename one); `trustworthiness` moves from `tsne.ts` to
  `metrics.ts`; `chooserRules.ts` split from `chooserState.ts`; the inner function named `use` in `CsvUpload.tsx`
  is renamed; hard-coded counts in UI text become `.length`; `ClassControls`/`ClusterControls` share one
  `useDataSource` hook.
- **`scripts/make_fixtures.py` (739 lines)** → package `scripts/fixtures/` with one module per topic and a thin
  entry file. Proof: regenerate and `git diff --exit-code tests/fixtures` shows no change.
- **`tests/e2e/lessons.spec.ts` (2,067 lines)** → `tests/e2e/helpers.ts` plus one spec file per section; the
  "fixes after the Milestone N review" blocks are folded into their lessons. Same for
  `tests/playgrounds/m4ReviewFixes.test.ts` and `m5ReviewFixes.test.ts`. Proof: the same test titles run, count unchanged.

### Not doing unless you say so

- Renaming the verbs across `src/ml` (`run…`/`fit…`/`train…`/`build…`): touches ~40 files and their tests for no change in behaviour.
- A coverage tool (`@vitest/coverage-v8`): it is a new dependency, and nothing new is installed without your yes.
- One shared split search for `tree.ts` and `xgb.ts`: the copy is deliberate and both are pinned to scikit-learn/XGBoost numbers.

## Part 2 — Milestone 7, offline saving (branch `milestone-7`)

Build the committed plan `docs/superpowers/plans/2026-11-24-milestone-7-offline.md` (service worker written at
build time with the file list and a content version; "Saved for offline" and "New version available — Reload";
browser tests that switch the network off and open every lesson). Adjustments since the plan was written:

- The site now has a content security policy: the registering script must be an Astro-processed `<script>`
  (Astro adds its hash); `/sw.js` is same-origin, so the policy allows it; a test checks that no policy error is logged.
- `_headers` is left out of the saved file list; `/sw.js` gets `Cache-Control: no-cache` in `public/_headers` and `vercel.json`.
- The offline tests go into their own spec file (fits the split of Part 1).

Host choice and publishing stay with the user (part 2 of the milestone).

## Part 3 — Milestone 8, a deeper math walk-through (new branch `milestone-8`)

Scope: the section "The math, one step at a time" of the 40 lessons that have one (the two wrap-up lessons have
no math section and stay as they are). Nothing is removed. The existing shape of a step stays: formula →
"In words" → symbol table → "With numbers".

For every lesson:

1. **Check against a short list of necessary formulas** (below) and add the missing ones.
2. **"Where it comes from"** before each formula that can be reached with school math: 2 to 5 small steps, each
   one line with its reason (for example: the gradient of the squared error by the chain rule; why the sigmoid
   gradient becomes "prediction minus answer"; the best leaf value of XGBoost). Where a full derivation is beyond
   school math (SVM dual, t-SNE gradient), a short "why it has this shape" in words instead — no formula for its own sake.
3. **"With numbers"** under every formula: one small example calculated by hand, using the same numbers as the
   lesson's playground or code where possible.
4. Simple English rules as before; every new symbol goes into the symbol table; first use of a new term is
   linked to the glossary.

**Necessary formulas per lesson** (most are already there; the task adds the missing ones):

- *Starter*: prediction and error · mean · dot product, matrix times vector, length · slope, derivative, gradient, chain rule · chance, conditional chance, Bayes' rule, mean and variance, bell curve.
- *Core ideas*: k-fold mean score · training against test error · standardise, min-max · MSE, RMSE, MAE, R², accuracy, precision, recall, F1 · number of combinations in a grid.
- *Optimization*: the update rules of gradient descent, mini-batch, momentum and Nesterov, AdaGrad, RMSProp, Adam (with bias correction), and the schedules (step, exponential, cosine, warm-up).
- *Regression*: line, MSE, its two gradients, the update, the exact answer · polynomial features · ridge, lasso and elastic net penalties, the soft-threshold step.
- *Classification*: score, sigmoid, log loss, gradient, border · softmax, cross-entropy, gradient · distances and the vote · Bayes' rule with the "naive" product, bell-curve likelihood, log form · margin, hinge loss with C, RBF kernel, decision function.
- *Trees and ensembles*: Gini, entropy, gain · bootstrap and vote/average · AdaBoost error, say, weight update, final vote · residual as negative gradient, the boosting step with learning rate · XGBoost objective, best leaf value, gain.
- *Unsupervised*: inertia and the two steps · the four linkages · core-point rule · mixture density, E step, M step, log-likelihood · covariance, eigen equation, explained share, projection · the two neighbour shares and the cost of t-SNE · z-score, isolation score.
- *Neural networks*: perceptron sum, step, update · layer formula and the three activations · the four backpropagation formulas and the update · weight decay step, dropout scaling, starting-weight size, batch normalisation.

**No number is typed without a real calculation behind it.** Two guards, written first:

- A new structure test `tests/content/mathSections.test.ts`: in every lesson with a math section, each displayed
  formula is followed by an "In words" block and a "With numbers" example. It fails on today's lessons and
  drives the work.
- Every new number in a math section gets an assertion in that lesson's `python/<slug>/check.py` (block
  "numbers of the math section"), so `npm run snippets:check` fails if text and calculation ever disagree.

Tasks are cut by section (8 tasks of 3 to 7 lessons), each with a review that checks the math itself.

## Verification

After every task, and at the end of each part:

```
cd /c/Projects/MLEasy && npx vitest run            # unit tests (1,458 today; only grows)
npx astro check                                    # 0 errors, 0 warnings, 0 hints
npm run build
npx playwright test                                # browser tests against the preview server (364 today)
npm run -s check:offline                           # nothing from another server
npm run -s snippets:check                          # Python output and the math-section numbers
```

- Part 1: also `git diff --exit-code tests/fixtures` after regenerating fixtures; compare the list of browser-test
  titles before and after the spec split; look at three playgrounds (2D drag, 3D, CSV upload) in the browser.
- Part 2: the plan's own check — load once, switch the network off, reload, open every lesson.
- Part 3: read each changed math section in the browser at phone width and at 1024 × 768 classroom mode
  (long formulas must scroll inside their own box, not the page).
- Each part ends with a whole-branch review by a fresh reviewer and one fix pass; every decision I take on the
  way is reported in a "Rulings" list, as in Milestone 6.

## Order and size

1. Part 1a shared helpers (about 9 commits) → 1b splits (about 12 commits) → review.
2. Part 2 offline saving (3 tasks) → review.
3. Part 3 math walk-through (8 tasks, 40 lessons) → review.

Still open for the user afterwards: merge to `main`, the host and publishing, `umap-learn`.
