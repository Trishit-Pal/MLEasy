# MLEasy Milestone 9 Implementation Plan: statistics checklist and the first five statistics lessons

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the `/checklist/` page (139 probability and statistics topics with depth labels and ticks saved in the browser) and the first five statistics lessons, in a new section "Probability and distributions".

**Architecture:** Same as Milestones 1 to 8. The checklist is one typed data file rendered by one static Astro page; a small page script keeps the ticks in `localStorage`. The lessons are ordinary topic files in the existing collection; the new section is in the site map but not on the comparison pages. Each lesson brings its own small math module in `src/ml/`, checked against SciPy, NumPy and pandas through fixtures. (The spec names `src/ml/probability.ts` for the math helpers; this plan uses four focused files beside it instead, `describe.ts`, `randomVariable.ts`, `distributions.ts` and `sampling.ts`, and leaves `probability.ts` as it is.)

**Tech Stack:** unchanged for the site. Python: `pandas` is added in Task 4 (approved by the user on 2026-11-26), pinned to the newest version that installs with `numpy==1.26.4`. `statsmodels` (also approved) is added in Milestone 10, where it is first used.

**Spec:** `docs/superpowers/specs/2026-11-26-statistics-checklist-design.md` (it adds to `docs/superpowers/specs/2026-11-17-mleasy-design.md`; executors read both).

**Before the first task:** the math walk-through on `milestone-8` must be complete (its ledger says so). Cut `milestone-9` from the head of `milestone-8`, then `git merge statistics-design` (two documents, no code). Start a ledger in `.superpowers/sdd/2026-11-26-milestone-9-statistics/progress.md` as before. Give every lesson writer `math-walkthrough-brief.md`, `math-review-lessons.md` and `project-context.md` from `.superpowers/sdd/2026-11-24-refactors-offline-math/`.

## Global Constraints

All Global Constraints of the Milestone 1 to 8 plans apply unchanged (simple English, `Term` on every first use of a jargon word, seeded randomness, no NaN or infinity drawn or printed, pinned library versions, real output only). In addition:

- **Coverage rule (spec):** a checklist row may link to a lesson without "in part" only when the lesson does what the row's depth promises. Basic: the idea and when it is used. Working: also the formula with a symbol table, one calculation by hand, and code. Strong: also the assumptions, the limits and the usual mistakes. Each lesson task below names the rows it owns; the writer's report lists, row by row, where the lesson does each part.
- **Never skipped in a new lesson:** In one line, The idea, Play with it, The math one step at a time, code with real output, Common mistakes and when it fails, the summary card, the quiz. "How it works, step by step" and "Settings that matter" may be left out where they do not apply.
- **Math heading:** exactly `## The math, one step at a time`, so the guard in `tests/content/mathSections.test.ts` checks the lesson. A new lesson is never put on a "not yet" list.
- **Do not teach twice:** a rule another lesson teaches is used in one line with a link. Already taught in `starter/probability-basics`: chance by counting; not, or, and; conditional probability; Bayes' rule; the mean; the spread; the bell curve with its 68, 95 and 99.7 rule; more throws bring the share close to the true chance (first playground).
- **Symbols:** `x_i` a value, `n` how many values, `x̄` the mean of a sample, `μ` the mean of a population or of a random variable, `σ` the spread of a population or of a random variable (divide by `n`), `s` the spread of a sample (divide by `n − 1`), `X`, `Y` random variables (capital), `x` one value of `X`, `p(x)` the PMF, `f(x)` the PDF, `F(x)` the CDF, `E[X]`, `Var(X)`, `Cov(X, Y)`, `r` the correlation of a sample, `ρ` (rho) of two random variables, `p` the chance of success, `λ` (lambda) a rate, `SE` the standard error. `starter/probability-basics` writes `s` for the spread that divides by `n`; Task 4 says so in one callout and that lesson is not changed.
- **Graph = from-scratch code = library:** every number a playground shows for the lesson's example equals the from-scratch code and the library within 1e-6, through `tests/fixtures/statistics.json` written by `scripts/fixtures/statistics.py` (registered in `scripts/make_fixtures.py`). Numbers from a simulation are quoted as "about" and tested as ranges.
- **Library conventions that differ, each said on the page where it first matters:** NumPy `np.std` and `np.var` divide by `n`, pandas `.std()` and `.var()` divide by `n − 1`; `np.percentile`, `np.quantile` and pandas `.quantile()` use straight-line interpolation between neighbours (NumPy method `linear`), and the TypeScript and from-scratch code use the same; `scipy.stats.skew` divides by `n`, pandas `.skew()` corrects for small samples; `scipy.stats.geom` counts the tries up to and including the first success (it starts at 1); SciPy's `expon` and `gamma` take `scale = 1 / rate`.
- **Counts in tests go up with every lesson:** `tests/data/sections.test.ts` (section ids, number of topics), the lesson count in `tests/content/mathSections.test.ts` ("every lesson with a math section…"), and `LESSONS` in `tests/e2e/helpers.ts`. Quizzes: 5 questions, 4 options each, and `tests/content/quizAnswers.test.ts` must stay green (right answers spread over the positions).
- **Existing lessons** are not changed in this milestone, except a link to a new lesson where it helps.
- A lesson is done only when all six checks pass (`npm test`, `npm run check`, `npm run build`, `npm run check:offline`, `npm run snippets:check`, `npx playwright test` after a build), the built page has no `.katex-error`, and the page was looked at in a browser at phone, laptop and 1024 x 768 classroom size.

## Review Focus

1. Stored ticks that are not what the page wrote: text that is not JSON, JSON that is not a list, ids of rows that no longer exist, the same id twice. The page loads with the valid ticks only, shows no error, and the next tick writes a clean list.
2. Storage that throws on read or on write (private window, blocked site data) and JavaScript switched off: all 139 rows and all links are shown; with JavaScript on, a tick still works for the visit and one line says ticks are not kept.
3. Data at the edge in "Describing data": one point, all points at the same value (spread 0: correlation and skewness have no value), two points. The page says "not defined" in words; no NaN, no division by zero, no outlier flagged when the IQR is 0.
4. Distribution sliders at their ends: `p` = 0 and `p` = 1, `n` = 1 and `n` = 100, the largest rate, a `k` beyond the last bar, a uniform range whose ends meet, gamma shape and beta numbers at 1 and at their maximum. Every bar and curve is finite, the bars add up to 1 within 1e-9 (or the page names the cut-off share), the y axis keeps a sane scale.
5. Central limit playground under load: sample size 1 and 100, "draw 1,000" pressed many times (at most 5,000 averages kept, with a notice), a population with chance 0.1 and sample size 1 (the "bell" is two bars and the page says why). No freeze, no NaN.

Each line has its test in the task that owns the code.

---

## Site map: a section can stay off the comparison pages (Task 1)

**Files:** `src/data/sections.ts`, `tests/data/sections.test.ts`, `src/components/CompareTable.astro`, `src/pages/compare/[section].astro`, `tests/e2e/site.spec.ts`.

**Interfaces — produces:**
- `export type Section = { id: string; title: string; topics: TopicRef[]; compare: boolean }`
- `section(id, title, topics, options?: { compare?: boolean })` (default `true`)
- `export function comparedSections(sections: Section[] = SECTIONS): Section[]`
- `export function comparedTopics(sections: Section[] = SECTIONS): (TopicRef & { sectionId: string })[]`

- [ ] Write failing unit tests: `comparedSections` of a made-up list of three sections, one with `compare: false`, returns the other two in order; `comparedTopics` returns only their topics; for today's `SECTIONS` both equal `SECTIONS` and `allTopics()`.
- [ ] Implement. `CompareTable.astro` builds its rows and its filter links from `comparedSections()`; `[section].astro` builds its paths from `comparedSections()`.
- [ ] In `site.spec.ts`, the three comparison tests count rows with `comparedTopics().length` and loop over `comparedTopics()`. The test "the home page links all 42 lessons…" becomes "…links every lesson…" and counts `allTopics().length`.
- [ ] Six checks (nothing visible changes yet). Commit: `refactor: a section can be left off the comparison pages`.

## Checklist data (Task 2)

**Files:** `src/data/checklist.ts`, `tests/data/checklist.test.ts`.

**Interfaces — produces:**
```ts
export type Depth = 'basic' | 'working' | 'strong';
export const DEPTH_LABEL: Record<Depth, string>; // 'Basic understanding' | 'Working knowledge' | 'Strong understanding'
export type ChecklistTopic = {
  id: string;            // fixed word key, lowercase letters, digits and dashes; never renamed after release
  title: string;
  depth: Depth;
  essential: boolean;    // false = "Study later"
  canDo: string;         // one line, reads after "You can": "work out a median by hand and say when it beats the mean"
  lessons: string[];     // slugs of lessons that teach it, best first
  partly?: true;         // none of the lessons teaches it at this depth
  note?: string;         // shown instead of "not taught here yet", for example "school math: not taught here"
};
export type ChecklistSection = { id: string; title: string; topics: ChecklistTopic[] };
export const CHECKLIST: ChecklistSection[];
/** Slugs of the planned statistics lessons that are not in the site map yet. */
export const PLANNED: string[];
export function allChecklistTopics(): (ChecklistTopic & { sectionId: string })[];
```

- The rows, their depth, their priority and their lessons are the appendix of the spec, row for row (139 rows in 11 sections). "new n" becomes the slug of lesson n from the spec's lesson table (for example new 1 is `probability/describing-data`). A row gets `partly` when every lesson the appendix names for it is marked "(in part)". "— (school math)" becomes the `note` "school math: not taught here".
- `PLANNED` starts with all 16 new slugs.

- [ ] Write the failing test with these assertions: 11 sections with the ids `math`, `descriptive`, `probability-rules`, `distributions`, `inference`, `regression`, `bayesian`, `experiments`, `ml-statistics`, `advanced`, `practical`; topics per section `[6, 10, 8, 21, 21, 14, 9, 13, 13, 16, 8]`; 139 topics; 121 essential and 18 not; every id unique over the whole list and matching `/^[a-z0-9-]+$/`; in every section no essential row comes after a "study later" row; every `canDo` is 1 to 160 characters and does not start with "You can"; every slug in `lessons` is in `allTopics()` or in `PLANNED`; no slug is in both; a row with `partly` has at least one lesson; a row with `note` has no lessons.
- [ ] Write the data. Commit: `feat: the checklist of 139 probability and statistics topics`.

## Checklist page with ticks (Task 3)

**Files:** `src/pages/checklist.astro`, `src/data/checklistTicks.ts`, `tests/data/checklistTicks.test.ts`, `src/layouts/Base.astro` (header link), `src/pages/index.astro` (one sentence with a link), `src/styles/` (where the page styles of the glossary live), `tests/e2e/checklist.spec.ts`, `tests/e2e/offline.spec.ts`.

**Interfaces — consumes:** `CHECKLIST`, `DEPTH_LABEL`, `allChecklistTopics` (Task 2); `allTopics` (lessons that are in the site map).
**Interfaces — produces:**
- `export const TICKS_KEY = 'mleasy-checklist'`
- `export function parseTicks(raw: string | null, known: ReadonlySet<string>): string[]` — the stored text to a clean list of known ids, each once, in stored order; anything else gives `[]`.
- Page markup the browser tests rely on: `section.checklist-section[data-section="<id>"]` with an `h2` and `p.checklist-count`; rows `li[data-topic="<id>"]` holding `input[type=checkbox]#tick-<id>` with its `label` (the title), `.depth`, `.can-do`, `.where`; a `h3` "Study later" before the first non-essential row of a section; `p#checklist-total`; `p#checklist-storage-note` (hidden until storage fails).

- `.where` shows, in this order of preference: links to the row's lessons that are in the site map (with "in part: " before them when `partly`); else the `note`; else "not taught here yet". A slug still in `PLANNED` is never a link.
- Counts read "3 of 21 done" per section and "3 of 139 done" for the page; the page total is in a polite live region.
- Top of the page: the depth legend (the table of the spec, section "Depth labels") and one sentence each for Essential and Study later.
- Script: a processed `<script>` in the page (like the one at the end of `Base.astro`, not `is:inline`). It reads the ticks with `parseTicks` inside `try`, sets the boxes, writes the whole list on every change inside `try`, and shows the storage note when a read or a write throws. No "clear all" button (not asked for).
- Header: `<a href="/checklist/">Checklist</a>` after Compare. Home page: one sentence under the intro that links to it.

- [ ] Failing unit tests for `parseTicks` with `known = {a, b}`: `null` → `[]`; `'not json'` → `[]`; `'{"a":1}'` → `[]`; `'["a","zzz",3,"a","b"]'` → `['a', 'b']`; `'[]'` → `[]`.
- [ ] Implement `parseTicks`, the page, the styles, the links.
- [ ] `tests/e2e/checklist.spec.ts`: (1) no console error, nothing from another server, 139 rows; (2) tick `#tick-<first id of descriptive>`, the section count reads "1 of 10 done" and the total "1 of 139 done", reload, the box is still ticked, untick, reload, it is clear; (3) Review Focus 1: for each of `not json`, `{"a":1}`, `["no-such-row","no-such-row"]` put into `mleasy-checklist` before load: 0 boxes ticked, no error, and after one tick the stored value is a JSON list with exactly that id; (4) Review Focus 2: `localStorage` made to throw on `getItem` and on `setItem` (two tests): 139 rows, the storage note is visible, a tick changes the count, no error; with JavaScript off: 139 rows, every `.where a` present; (5) keyboard: Tab reaches the first box, Space ticks it; (6) phone width 390, normal and classroom mode: no sideways scroll; (7) every different `href` in `.where a` answers 200; (8) the header link opens the page and its `h1` reads "Probability and statistics checklist".
- [ ] Add `/checklist/` to the list of addresses in `offline.spec.ts` ("with no internet, every lesson, the glossary and the comparison pages open").
- [ ] Six checks; look at the page at the three sizes and in the dark theme. Commit: `feat: checklist page with ticks saved in the browser`.

## Describing data (Task 4) — slug `probability/describing-data`

**Files:** `src/ml/describe.ts`, `tests/ml/describe.test.ts`, `scripts/fixtures/statistics.py` (+ one line in `scripts/make_fixtures.py`), `describeState.ts`, `DescribePlayground.tsx`, `correlationState.ts`, `CorrelationPlayground.tsx` (+ their state tests), `python/describing-data/` (`scratch.py` NumPy, `library.py` pandas, `check.py`), `requirements.txt` (pandas), `src/content/topics/probability/describing-data.mdx`, `src/data/sections.ts`, `src/data/glossary.ts`, `tests/e2e/probability.spec.ts`, the count files of the Global Constraints, `src/data/checklist.ts` (`PLANNED`).

**Owns the checklist rows:** population vs sample (S), types of variables (W), mean, median, mode (S), range, variance and standard deviation (S), percentiles, quartiles and IQR (S), covariance and correlation (S), outliers (W), exploratory data analysis (W), skewness (B), kurtosis (B, in part), pandas (S).

**Interfaces — produces (`src/ml/describe.ts`; every function returns `null` where the value is not defined):**
- `median(values: number[]): number | null`, `modes(values: number[]): number[]`
- `quantile(values: number[], q: number): number | null` (straight-line interpolation, position `q · (n − 1)`)
- `quartiles(values): { q1: number; q2: number; q3: number; iqr: number } | null`
- `variance(values, divideBy: 'n' | 'n-1'): number | null`, `spread(values, divideBy): number | null`
- `fences(values): { low: number; high: number } | null` (`q1 − 1.5·iqr`, `q3 + 1.5·iqr`), `outliers(values): number[]`
- `skewness(values): number | null` (mean of the cubed z-scores, dividing by `n`)
- `covariance(xs, ys): number | null` (divide by `n − 1`), `correlation(xs, ys): number | null`

- The section: `section('probability', 'Probability and distributions', [['describing-data', 'Describing data']], { compare: false })` after `wrap-up`. The comparison test in `site.spec.ts` also asserts that no row has a slug starting with `probability/`.
- Playground 1 ("One list of numbers"): points on a line that can be dragged, added and removed (2 to 30 points); under them a box plot with the two fences; marks for mean and median; tiles for mean, median, range, IQR, sample spread, skewness; points outside the fences get a ring and are counted. A button "Add one far-away point".
- Playground 2 ("Two lists together"): a scatter with movable points; tiles for covariance and correlation; buttons for four ready-made shapes: rising line, falling line, cloud with no link, a curve (a clear pattern with correlation near 0).
- Lesson: population against sample and why the sample spread divides by `n − 1` (in words and with a tiny example; no proof); kinds of variables with a table; mean, median and mode and which one an outlier moves; range, variance, spread; percentiles and quartiles with the interpolation done by hand for an even and an odd count; the 1.5 x IQR rule and the z-score rule (one line with a link to `unsupervised/anomaly-detection`); skewness with a left, a right and a balanced example; kurtosis in one paragraph; covariance, then correlation as covariance on a common scale; "correlation is not cause" and "correlation only sees straight lines". Code from scratch in NumPy; then the pandas way as a first look at a table: `describe()`, `value_counts()`, `groupby().agg()`, `corr()`, missing values counted.
- Common mistakes: `np.std` against pandas `.std()`; mean of a skewed list; deleting outliers without looking; reading correlation as cause; a percentile is a value, not a percent of the total.
- Tests: fixture values for one fixed list of 9 numbers and one pair of lists agree with NumPy, SciPy and pandas within 1e-9 (median, quartiles, both variances, skewness, covariance, correlation); the hand calculations of the lesson are asserted in `check.py`; Review Focus 3 as unit tests of `describe.ts` and of both state files, and one browser test that drags all points of playground 1 to one value and reads "not defined" with no NaN; browser test: the far-away point moves the mean tile and not the median tile.

- [ ] Fixtures and failing tests for `describe.ts`; implement; green.
- [ ] State files with failing tests; implement; playgrounds.
- [ ] Add pandas to `requirements.txt` and the `.venv`; snippets and `check.py`; `npm run snippets`.
- [ ] The lesson file, glossary words, quiz; site map, counts, `LESSONS`, remove the slug from `PLANNED`.
- [ ] Six checks; look at the page. Commit per part, the last one `feat: lesson "Describing data"`.

## Random variables and expected value (Task 5) — slug `probability/random-variables`

**Files:** `src/ml/randomVariable.ts` + test, `dieState.ts`, `DiePlayground.tsx`, `jointTableState.ts`, `JointTablePlayground.tsx` (+ tests), `python/random-variables/`, MDX, glossary, fixtures, counts, `PLANNED`.

**Owns the rows:** discrete and continuous random variables (S), PMF, PDF and CDF (S), expected value and variance (S), joint, marginal and conditional distributions (W), independence of random variables (W), covariance and correlation of random variables (W), conditional expectation (B), integrals as area (B, in part), notation (W).

**Interfaces — produces (`src/ml/randomVariable.ts`):**
- `type Pmf = { value: number; chance: number }[]`
- `expectedValue(pmf: Pmf): number`, `varianceOf(pmf: Pmf): number`, `cdfOf(pmf: Pmf): { value: number; chance: number }[]`
- `type Joint = number[][]` (counts or chances; rows are the values of X, columns of Y)
- `marginals(joint): { x: number[]; y: number[] }`, `conditionalOnX(joint, row: number): number[] | null` (null for an empty row)
- `isIndependent(joint, tolerance = 1e-9): boolean`
- `covarianceOf(joint, xValues: number[], yValues: number[]): number`, `conditionalMean(joint, row, yValues): number | null`

- Playground 1 ("A die that can be loaded"): choices fair die, loaded die (a slider moves chance from 1 towards 6), sum of two fair dice; PMF as bars beside the CDF as steps; tiles `E[X]` and `Var(X)`; a "throw 10 / 100 / 1,000 times" row whose average is shown next to `E[X]`.
- Playground 2 ("Two things at once"): a 2 x 3 table of counts with plus and minus buttons (0 to 99 per cell); the margins; one row picked shows its conditional chances and its conditional mean; a line says "independent" or "not independent", and a button fills in the independent table with the same margins.
- Lesson math steps: a random variable is a number that chance decides; PMF (adds to 1); CDF; expected value as a mean weighted by chance; variance and the shortcut `E[X²] − E[X]²`; what `aX + b` does to mean and variance; from bars to a density: chance is area, shown on a flat density where the area is a rectangle (the word "integral" is named as "area under the curve", nothing more); joint, marginal, conditional from the table; independence as "joint = product of the margins"; covariance and correlation of two random variables; `Var(X + Y)` with and without independence; conditional expectation read from one row. A notation table collects every symbol of this lesson and of the Global Constraints list that later lessons use.
- Common mistakes: a density above 1 is not a chance; `E[X]` need not be a value `X` can take (3.5 on a die); zero covariance does not prove independence (example in playground 2); adding spreads instead of variances.
- Tests: fixture agreement (NumPy) for the loaded die and one joint table within 1e-12; an empty row and an all-zero table give `null` and a message; the loaded-die slider at both ends keeps the bars adding up to 1.

- [ ] Same step order as Task 4 (math module, state files, snippets, lesson, site map and counts, six checks, commits).

## Bernoulli, binomial, geometric and Poisson (Task 6) — slug `probability/discrete-distributions`

**Files:** `src/ml/distributions.ts` + test, `discreteState.ts`, `DiscretePlayground.tsx` (+ test), `python/discrete-distributions/` (`library.py` with `scipy.stats`), MDX, glossary, fixtures, counts, `PLANNED`.

**Owns the rows:** permutations and combinations (W), Bernoulli (S), binomial (S), Poisson (S), geometric (W); it carries part of "NumPy: random sampling" and "SciPy: distributions and tests".

**Interfaces — produces (`src/ml/distributions.ts`, discrete part):**
- `logGamma(x: number): number` (x > 0), `choose(n: number, k: number): number`, `arrangements(n: number, k: number): number`
- `binomialPmf(k, n, p): number`, `geometricPmf(k, p): number` (k = 1, 2, …: the try on which the first success comes), `poissonPmf(k, rate): number`
- `type Discrete = { kind: 'bernoulli'; p: number } | { kind: 'binomial'; n: number; p: number } | { kind: 'geometric'; p: number } | { kind: 'poisson'; rate: number }`
- `pmfBars(d: Discrete): { k: number; chance: number }[]` (bars up to where the chance left over is below 1e-6; `cutOff: number` is returned beside them), `meanOf(d): number`, `varianceOfDistribution(d): number`, `chanceAtMost(d, k): number`

- Ranges: `p` 0 to 1 for Bernoulli and binomial, 0.01 to 1 for geometric; `n` 1 to 100; rate 0.1 to 30. The PMFs are worked out through logarithms so that `n` = 100 does not overflow.
- Playground: pick a distribution; sliders for its numbers; bars; marks at the mean and one spread each side; a `k` slider shades "at most k" and reads its chance; tiles for mean and variance beside their formulas; a switch "show the Poisson with the same mean" on the binomial.
- Lesson: counting first (orderings, arrangements, combinations, each with a hand example of 4 or 5 things); for each distribution the same six parts in the same order: the story, the numbers you choose, the PMF with a hand calculation, mean and variance, its shape, when to use it and when not. Binomial is derived from Bernoulli tries with `choose`; geometric from "fail, fail, …, succeed"; Poisson as the binomial with many tries and a small chance (shown with the switch, no limit proof). A table at the end: which one for which question.
- Common mistakes: binomial needs independent tries with the same chance (drawing without putting back breaks it; one line names the hypergeometric distribution as "study later"); the two ways of counting the geometric (SciPy starts at 1); Poisson needs a steady rate and has variance equal to its mean, real counts are often more spread out.
- Tests: fixtures from `scipy.stats.binom`, `geom`, `poisson` at 12 chosen settings including the range ends, within 1e-9; Review Focus 4 as unit tests of `pmfBars` (sum plus `cutOff` equals 1 within 1e-9, all finite) and one browser test that pushes every slider to both ends; `chanceAtMost` beyond the last bar is 1.

- [ ] Same step order as Task 4.

## Uniform, exponential, gamma and beta (Task 7) — slug `probability/continuous-distributions`

**Files:** `src/ml/distributions.ts` (continuous part) + test, `continuousState.ts`, `ContinuousPlayground.tsx` (+ test), `python/continuous-distributions/`, MDX, glossary, fixtures, counts, `PLANNED`.

**Owns the rows:** uniform (W), exponential (W), beta (B), gamma (B, study later). The normal distribution is linked, not repeated.

**Interfaces — consumes:** `logGamma` (Task 6). **Produces:**
- `uniformPdf(x, a, b)`, `uniformCdf(x, a, b)`, `exponentialPdf(x, rate)`, `exponentialCdf(x, rate)`
- `gammaPdf(x, shape, rate)`, `betaPdf(x, a, b)`
- `areaUnder(pdf: (x: number) => number, low: number, high: number, panels = 2000): number` (Simpson's rule; used for the gamma and beta areas)
- `type Continuous = { kind: 'uniform'; a: number; b: number } | { kind: 'exponential'; rate: number } | { kind: 'gamma'; shape: number; rate: number } | { kind: 'beta'; a: number; b: number }`
- `curveOf(c: Continuous, points = 241): Point[]`, `chanceBetween(c, low, high): number`, `meanOfContinuous(c)`, `varianceOfContinuous(c)`

- Ranges: uniform ends −5 to 5 with a gap of at least 0.1; rate 0.2 to 3; gamma shape 1 to 10; beta numbers 1 to 20. Shapes below 1 are left out on purpose: the curve has no top there and the area rule would fail; the page says so in one line.
- Playground: the pattern of `BellPlayground` and `bellState.ts`: curve, two bounds that can be dragged, shaded area with its chance, sliders for the numbers, pale bars for random values drawn from the curve.
- Lesson: the same six parts per distribution as in Task 6. Uniform: the area is a rectangle, by hand. Exponential: waiting time between events of a Poisson process, the CDF by hand, and "no memory" with a worked example. Gamma (Basic): the waiting time for the k-th event, the sum of k exponential waits. Beta (Basic): a distribution for a chance between 0 and 1; "a successes and b failures seen" as the picture; one sentence that the Bayesian lesson builds on it.
- Common mistakes: rate against scale in SciPy; a height of the curve is not a chance; exponential waits when the rate changes over the day; using a uniform because nothing is known.
- Tests: fixtures from `scipy.stats.uniform`, `expon`, `gamma`, `beta` (density and area between two bounds) at the range ends and in the middle; closed-form values within 1e-9, areas by `areaUnder` within 1e-6; Review Focus 4 for these sliders.

- [ ] Same step order as Task 4.

## Law of large numbers and the Central Limit Theorem (Task 8) — slug `probability/central-limit-theorem`

**Files:** `src/ml/sampling.ts` + test, `cltState.ts`, `CltPlayground.tsx` (+ test), `python/central-limit-theorem/`, MDX, glossary, counts, `PLANNED`.

**Owns the rows:** law of large numbers (W), Central Limit Theorem (S), population parameters vs sample statistics (S), sampling methods (W), sampling distributions (S), standard error (S); part of "simulating distributions and experiments".

**Interfaces — consumes:** `mulberry32`, `gaussian` (`src/ml/rng.ts`); `normalPdf`, `histogram` (`src/ml/probability.ts`). **Produces:**
- `type Population = 'skewed' | 'two-bumps' | 'die' | 'rare-yes'` with `populationFacts(p): { mean: number; spread: number }` (exact values) and `drawFrom(p, rand: () => number): number`
- `sampleMeans(p: Population, sampleSize: number, howMany: number, seed: number): number[]`
- `standardError(spread: number, sampleSize: number): number`

- Populations: `skewed` = exponential with rate 1; `two-bumps` = half the values near 2 and half near 8; `die`; `rare-yes` = 1 with chance 0.1, else 0.
- Playground: top graph, the population; bottom graph, the averages of the samples drawn so far as bars, with the bell curve of mean `μ` and spread `σ / √n` over them; sample size slider 1 to 100; buttons "draw 1", "draw 100", "draw 1,000" and "start again"; tiles: mean of the averages against `μ`, spread of the averages against `σ / √n`. At most 5,000 averages are kept, with a notice when the cap is reached.
- Lesson: parameter against statistic with a two-column table; ways to pick a sample (simple random, stratified, cluster, systematic, and the convenience sample as the usual source of bias), with `rng.choice` and pandas `groupby().sample()` in the code; the law of large numbers stated and linked to the first playground of `starter/probability-basics`; the sampling distribution of the mean; the standard error derived from `Var(X + Y)` of Task 5; the theorem in words; standardising an average and one chance worked by hand with the bell curve rule.
- Limits and mistakes (the row is Strong): the theorem is about averages, not about the data; "n = 30 is enough" is a habit, not a rule (the `rare-yes` population shows it); it needs independent values and a finite spread; standard error is not the spread of the data; a bigger sample does not repair a biased way of picking.
- Tests: `populationFacts` against NumPy on a million draws within 1%; for each population and sample sizes 1, 5, 30, 100 the spread of 5,000 averages is within 5% of `standardError`; the same seed gives the same averages; Review Focus 5 as state tests (cap, sample size 1, `rare-yes`) and one browser test that presses "draw 1,000" eight times and reads the notice.

- [ ] Same step order as Task 4.

## Finish (Task 9)

- [ ] `PLANNED` holds exactly the 11 slugs of Milestones 10 and 11; `tests/data/sections.test.ts` lists 10 section ids and 47 topics; the home page shows no "soon" badge; where `README.md` names the number of lessons or sections, it gives the new numbers and names the checklist.
- [ ] Coverage check, by a fresh reader with the spec's appendix: for every checklist row owned by Tasks 4 to 8, find in the lesson each part its depth promises. A row that falls short gets `partly` in `checklist.ts` and a line in the report for the user. Check the same for the rows that point at lessons written before this milestone.
- [ ] Run all six checks; look at `/checklist/` and the five lessons at phone, laptop and 1024 x 768 classroom size, in both themes.
- [ ] By hand, as the spec asks: open `/checklist/` with no internet after one visit; follow a lesson link, an "in part" link and read a "not taught here yet" row.
- [ ] Whole-branch review by fresh reviewers with this plan's Review Focus and the coverage rule; one fix pass, each fix RED then GREEN; report every `Ruling:` and deferred minor.
- [ ] Update the Obsidian note `Vault-MLEasy/MLEasy project status.md` (no email address) and the ledger. Leave merging to `main` to the user.
