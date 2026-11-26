# MLEasy: Probability and Statistics checklist and 16 statistics lessons

Status: approved by the user on 2026-11-26. This design adds to the 2026-11-17 design
(`2026-11-17-mleasy-design.md`). For the checklist page and the three new sections, this document decides.

## Context

MLEasy teaches 42 machine-learning lessons. The user wants it to also say, topic by topic, what probability and
statistics a beginner needs for entry-level Data Scientist, ML Scientist and AI Scientist interviews, how deeply,
and what can wait. About 25 of the ~130 topics are already taught; the essential ones that are not (distributions,
the Central Limit Theorem, maximum likelihood, confidence intervals, hypothesis tests, A/B testing, Bayesian
inference and more) get lessons in the existing format.

Decided by the user on 2026-11-26:

| Question | Decision |
|---|---|
| How much to build | A checklist page **and** new lessons for the essential gaps (not a lesson per topic) |
| Which lessons | The 16 lessons listed below |
| Ticking topics off | Yes: ticks saved in the browser only. This changes the 2026-11-17 decision "no progress tracking" for this one page |
| When | After the math walk-through (Tasks 13 to 18 on `milestone-8`) is finished |
| Python packages | pandas and statsmodels may be added |

Assumed, not confirmed: the readers are the same learners the site already teaches (class on a projector, then
alone), not only the user's own interview preparation.

**Size:** a project of three milestones, about as much writing as the three largest earlier milestones together.

## Goals, non-goals, anti-goals

**Goals**
- One page, `/checklist/`, listing every topic of the 11 sections with: depth label, Essential or Study later,
  one line "you can…" saying what the learner must be able to do, and where MLEasy teaches it.
- 16 new lessons that follow every rule of the existing lessons (2026-11-17 design and the math walk-through rules).
- A learner can tick topics and see "n of m" per section; ticks survive a reload and work offline.

**Non-goals**
- No lesson for topics marked "not taught here yet" (time series, variational inference, mutual information…).
- No interview question bank, no practice exercises, no accounts, no syncing or export of ticks.
- No rewrite of the 42 existing lessons. Allowed there: a `Term`, a link to a new lesson, and one new math step
  in `core/overfitting-underfitting` (the bias-variance trade-off with numbers: the only Essential "Strong" topic
  with no other home). Nothing removed.
- No lessons for school math (algebra, logarithms, functions and graphs): the site assumes it; the checklist
  lists these rows as "not taught here: school math".
- No Python running in the page.

**Anti-goals (a failure even if it works)**
- The checklist says a lesson teaches a topic that the lesson only mentions. Thin coverage is shown as "in part".
- Depth labels that flatter: "Strong" where an interview needs only the idea.
- Any number in a lesson that does not come from a real run with an assertion.

## Approaches considered

1. **Same lesson collection, three new sections, one checklist data file (picked).** New lessons are ordinary
   `src/content/topics/<section>/<slug>.mdx` files; the checklist is one typed data file rendered by one page.
   Reuses the layout, quiz, summary card, glossary, math guard, snippet runner and offline list. Cost: a few
   hard-coded counts in tests change, and the compare page must leave the new sections out.
2. **A separate "statistics" collection with its own schema and layout.** Fits topics like "p-value" a little
   better (no "strengths / weaknesses" card), but copies routing, layout and a dozen tests. Rejected: the existing
   card fits well enough (use when / good at / limits / the numbers you choose).
3. **Checklist built from lesson headers** (each lesson declares the topics it covers). Rejected: about half the
   topics have no lesson, so a central list is needed anyway; two sources would drift.

Picked by Claude (the user left the "how" open): approach 1.

## Design

### Depth labels (shown as a legend on the page)

| Label | The learner can… |
|---|---|
| Basic understanding | explain it in simple English and say when it is used; recognises the formula |
| Working knowledge | also: write the formula and name every symbol, solve a small problem by hand, run it in Python |
| Strong understanding | also: state the assumptions, the limits and the usual mistakes, and answer "why?" follow-up questions without notes |

Essential = asked in beginner Data Scientist / ML Scientist interviews. Study later = AI Scientist depth or rarely
asked at entry level. In each section the essential topics come first, then a "Study later" group.

### Checklist page

- Data: `src/data/checklist.ts`, same style as `src/data/sections.ts`:
  `{ id, title, topics: [{ id, title, depth: 'basic'|'working'|'strong', essential, canDo, lessons: string[], partly?: true }] }`.
  `id` is a fixed word key (never a position number) so ticks survive later edits. `lessons` holds lesson slugs.
- Page: `src/pages/checklist.astro` on `src/layouts/Base.astro`; a "Checklist" link in the header beside Glossary
  and Compare, and a link on the home page.
- Each row: native checkbox, topic, depth label, the "you can…" line, then one of: link(s) to the lesson,
  "taught in part" + link, or "not taught here yet".
- Ticks: a small inline script, same pattern as the theme script in `Base.astro` (`save()` near line 122):
  one key `mleasy-checklist` holding a JSON list of ticked ids, every read and write in try/catch. With storage
  blocked or JavaScript off the page still shows everything; ticks are then not kept, and a line says so.
- Counts "n of m" per section and for the whole page, announced politely for screen readers.
- A new design note records that the "no progress tracking" rule now has this one exception.

### The 16 lessons and their sections

Three new sections after "Wrap-up" in `src/data/sections.ts` (Claude's call: a second track after the ML course):

| # | Section id | Slug | Title | One playground (reusing `Plot2D`, `PlaygroundFrame`, `Slider`) |
|---|---|---|---|---|
| 1 | probability | describing-data | Describing data | drag points on a line; mean, median, quartiles and box plot move; one outlier pulls the mean |
| 2 | probability | random-variables | Random variables and expected value | a loaded die: bars (PMF) beside steps (CDF); expected value and variance update |
| 3 | probability | discrete-distributions | Bernoulli, binomial, geometric and Poisson | pick one, move n, p or the rate; bars, mean and variance |
| 4 | probability | continuous-distributions | Uniform, exponential, gamma and beta | pick one, move its numbers; shade an interval to read a probability |
| 5 | probability | central-limit-theorem | Law of large numbers and the Central Limit Theorem | a skewed population; sample size slider; the averages pile into a bell; standard error tile |
| 16 | probability | markov-chains-monte-carlo | Markov chains and Monte Carlo | a 3-state chain settling to its long-run shares; darts estimating pi |
| 6 | inference | maximum-likelihood | Maximum likelihood | coin data; slide p and watch the likelihood curve and its peak |
| 7 | inference | confidence-intervals | Confidence intervals | draw 100 intervals; count how many cover the true mean |
| 8 | inference | hypothesis-tests | Hypothesis tests and p-values | null curve, movable result, shaded p-value; second curve shows both error types and power |
| 9 | inference | choosing-a-test | Choosing a test: t, chi-square, F and ANOVA | 100 tests of which some hide a real effect; count false alarms and missed effects with no correction, Bonferroni and FDR |
| 13 | inference | bootstrap-permutation | Bootstrap and permutation tests | resample button builds the histogram and the interval; shuffle button builds the null |
| 10 | inference | regression-table | Reading a regression table | drag points; coefficient, standard error, t, p, R-squared and the residual plot update |
| 12 | inference | bayesian-inference | Bayesian inference | beta prior sliders; add successes and failures; posterior, MAP and credible interval |
| 11 | experiments | ab-testing | A/B testing | baseline rate, smallest effect and power give the sample size; then run the test |
| 15 | experiments | ab-testing-pitfalls | A/B testing pitfalls | an A/A test checked every day: stopping at the first p < 0.05 gives far more than 5% false wins |
| 14 | experiments | roc-auc-calibration | ROC, AUC and calibration | calibration curve and Brier score of an over-confident model, with a slider that fixes it; a class-balance slider shows precision falling while the ROC curve stays (the `metrics` lesson already has the threshold-on-ROC playground: link to it, do not repeat it) |

Section titles: "Probability and distributions", "Statistical inference", "Experiments and model checks".
Numbers 1 to 16 are the build order by interview importance; the table shows the reading order.

Rules for every new lesson (Claude's calls where the 2026-11-17 design is silent):
- **Coverage rule:** a checklist row links to a lesson without "in part" only when the lesson does what the row's
  depth label promises (Basic: idea and when it is used; Working: also formula with symbols, a hand calculation
  and code; Strong: also assumptions, limits and mistakes). The depth label therefore sets how much each lesson
  must hold. Lessons 1, 2, 5, 9 and 10 carry 8 to 11 rows each and will be the longest pages of the site. If a
  row cannot be taught at its depth, it is marked "in part" and reported to the user; the lesson count stays 16.
- One playground is required; a second is allowed where one cannot show the rows (as `probability-basics` has two).
- The new sections may skip page parts that do not apply, as starter and core lessons may (step playback, the
  settings table). Never skipped: the idea, a playground, the math section, code with real output, common
  mistakes, the summary card and the quiz.
- Schema of `src/content.config.ts` unchanged: summary card and exactly 5 quiz questions.
- The fixed page order of the 2026-11-17 design, and the math-step format enforced by
  `tests/content/mathSections.test.ts` (where it comes from, in words, symbol table, with numbers).
- Code: `python/<slug>/scratch.py` (NumPy), `library.py` (SciPy, pandas or statsmodels instead of scikit-learn
  where that is the honest tool), `check.py` asserting every number in the text; shown with `CodeBlock.astro`.
- Playground: `src/playgrounds/<Name>Playground.tsx` + `<name>State.ts` (`INITIAL`, `reduce`, `view`) with a unit
  test; closest model `BellPlayground.tsx` / `bellState.ts`. No 3D unless a real third quantity exists.
- Math helpers go into `src/ml/probability.ts` (it already has `normalPdf`, `normalCdf`, `histogram`,
  `simulate`) with reference numbers from SciPy through `scripts/make_fixtures.py`.
- Every first use of a jargon word is a `Term`; new words are added to `src/data/glossary.ts`.

### Changes to shared parts

- `src/data/sections.ts`: three sections; a way to mark them "not on the compare page" (for example a
  `compare: false` field). `src/components/CompareTable.astro` and `src/pages/compare/[section].astro` skip them.
  `tests/e2e/site.spec.ts` (about lines 87 to 111) expects a compare row for every lesson: it must use the same
  compared list.
- Hard-coded counts: `tests/data/sections.test.ts` (9 section ids, 42 lessons), `tests/content/mathSections.test.ts`
  line 216 (40), `tests/e2e/helpers.ts` (`LESSONS`), `tests/e2e/site.spec.ts` ("all 42 lessons"), and any "42" in
  the home page or README text.
- `requirements.txt`: pandas and statsmodels, pinned to versions that work with numpy 1.26.4 and scipy 1.17.1
  (checked at install time).
- Offline list: nothing to do; `src/offline/integration.ts` picks up new pages at build time.

### Build order

| Milestone | Content |
|---|---|
| 9 | Shared changes, the checklist page with all rows, lessons 1 to 5 |
| 10 | Lessons 6 to 10 and 13 |
| 11 | Lessons 11, 12, 14, 15, 16; every checklist link checked against the lesson text; whole-part review |

A lesson is added to `sections.ts` only when its file exists (the site test allows no "soon" badge). Until then
its checklist rows say "not taught here yet". Working method as before: a fresh subagent per lesson, a math review
per task, the ledger in `.superpowers/sdd/`.

### Left to the builder

The wording of each "you can…" line; the exact datasets and numbers of each lesson; playground details beyond the
one-line idea above; the look of the checklist rows on a phone; new glossary wording; pinned package versions.
The "Taught in" column below is a proposal: the builder checks every link against the lesson text and uses
"in part" where the lesson only touches the topic.

## Next steps

1. This design is committed on the docs branch `statistics-design`, because the math walk-through was
   running on `milestone-8` at the time. The branch is merged into `milestone-9` when that is cut.
2. Write the build plan for milestone 9 with the superpowers:writing-plans skill into
   `docs/superpowers/plans/`. Plans for milestones 10 and 11 are written when each starts.
3. Finish the math walk-through first (record the Task 13 fix round, then Tasks 14 to 18), as the user chose.
4. Cut `milestone-9` from the finished `milestone-8` and build.
5. Add this project and its open decisions to the Obsidian note `Vault-MLEasy/MLEasy project status.md`
   (no email address in it), and update it after each milestone.

## Verification

- `npm test` (vitest): new tests for the checklist data (unique ids, every lesson slug exists in `SECTIONS`, valid
  depth), for each playground state file, and the updated counts.
- `npm run check`, `npm run build`, `npm run check:offline`, `npm run snippets:check` (every number in the new
  lessons asserted by its `check.py`).
- `npx playwright test` after a build: a new checklist spec (tick, reload, tick still set; section count changes;
  page works with storage blocked; no sideways scroll at phone width; keyboard use), plus the existing per-lesson
  checks now running over 58 lessons; no `katex-error` on any new page.
- By hand: open `/checklist/` offline after one visit; follow five links of different kinds (lesson, in part,
  not taught).

## Appendix: the checklist (depth, priority, where taught)

Depth: B = Basic understanding, W = Working knowledge, S = Strong understanding.
"new n" = new lesson number n. "—" = not taught here yet. Existing lessons are named by slug.

### 1. Mathematical foundations

| Topic | Depth | Priority | Taught in |
|---|---|---|---|
| Algebra, summations and logarithms | W | Essential | — (school math) |
| Functions and graphs | W | Essential | — (school math) |
| Derivatives and partial derivatives | W | Essential | slopes-derivatives-gradients |
| Integrals (as area under a curve) | B | Essential | new 2 (in part) |
| Vectors, matrices and basic linear algebra | W | Essential | vectors-and-matrices |
| Notation of probability and statistics | W | Essential | new 2 |

### 2. Descriptive statistics

| Topic | Depth | Priority | Taught in |
|---|---|---|---|
| Population vs sample | S | Essential | new 1 |
| Types of variables | W | Essential | new 1 |
| Mean, median, mode | S | Essential | new 1; probability-basics (mean only) |
| Range, variance and standard deviation | S | Essential | probability-basics; new 1 |
| Percentiles, quartiles and IQR | S | Essential | new 1 |
| Covariance and correlation | S | Essential | new 1; pca |
| Outliers and their detection | W | Essential | new 1; anomaly-detection |
| Exploratory data analysis | W | Essential | new 1 |
| Skewness | B | Essential | new 1 |
| Kurtosis | B | Study later | new 1 (in part) |

### 3. Probability fundamentals

| Topic | Depth | Priority | Taught in |
|---|---|---|---|
| Sample space, events and outcomes | W | Essential | probability-basics |
| Probability axioms and basic rules | W | Essential | probability-basics |
| Complement, union and intersection | S | Essential | probability-basics |
| Mutually exclusive and independent events | S | Essential | probability-basics |
| Conditional probability | S | Essential | probability-basics |
| Law of total probability | S | Essential | new 12 |
| Bayes' theorem | S | Essential | probability-basics; naive-bayes |
| Permutations and combinations | W | Essential | new 3 |

### 4. Random variables and distributions

| Topic | Depth | Priority | Taught in |
|---|---|---|---|
| Discrete and continuous random variables | S | Essential | new 2 |
| PMF, PDF and CDF | S | Essential | new 2 |
| Expected value and variance | S | Essential | new 2 |
| Joint, marginal and conditional distributions | W | Essential | new 2 |
| Independence of random variables | W | Essential | new 2 |
| Covariance and correlation of random variables | W | Essential | new 2 |
| Conditional expectation | B | Essential | new 2 |
| Law of large numbers | W | Essential | new 5; probability-basics (in part) |
| Central Limit Theorem | S | Essential | new 5 |
| Bernoulli | S | Essential | new 3 |
| Binomial | S | Essential | new 3 |
| Poisson | S | Essential | new 3 |
| Normal / Gaussian | S | Essential | probability-basics |
| Geometric | W | Essential | new 3 |
| Uniform | W | Essential | new 4 |
| Exponential | W | Essential | new 4 |
| Student's t | W | Essential | new 7 |
| Chi-square | W | Essential | new 9 |
| Beta | B | Essential | new 4; new 12 |
| F-distribution | B | Essential | new 9 |
| Gamma | B | Study later | new 4 |

### 5. Statistical inference

| Topic | Depth | Priority | Taught in |
|---|---|---|---|
| Population parameters vs sample statistics | S | Essential | new 5 |
| Sampling methods | W | Essential | new 5 |
| Sampling distributions | S | Essential | new 5 |
| Standard error | S | Essential | new 5 |
| Point estimation | W | Essential | new 6 |
| Bias and variance of estimators | W | Essential | new 6 |
| Maximum likelihood estimation | S | Essential | new 6 |
| Confidence intervals | S | Essential | new 7 |
| Hypothesis testing | S | Essential | new 8 |
| Null and alternative hypotheses | S | Essential | new 8 |
| Significance level and p-value | S | Essential | new 8 |
| Type I and Type II errors | S | Essential | new 8 |
| Statistical power | S | Essential | new 8; new 11 |
| One-tailed and two-tailed tests | W | Essential | new 8 |
| z-test and t-test | S | Essential | new 8 |
| Chi-square test | W | Essential | new 9 |
| F-test and ANOVA | B | Essential | new 9 |
| Multiple hypothesis testing | W | Essential | new 9 |
| Bonferroni correction | W | Essential | new 9 |
| False discovery rate | B | Essential | new 9 |
| Method of moments | B | Study later | new 6 (in part) |

### 6. Regression and statistical modelling

| Topic | Depth | Priority | Taught in |
|---|---|---|---|
| Simple and multiple linear regression | S | Essential | linear-regression (one input); new 10 (several inputs) |
| Ordinary least squares | S | Essential | new 10; linear-regression (in part) |
| Regression assumptions | S | Essential | new 10 |
| Residual analysis | W | Essential | new 10 |
| R-squared and adjusted R-squared | S | Essential | new 10 |
| Coefficients and their interpretation | S | Essential | new 10; linear-regression |
| Multicollinearity and VIF | W | Essential | new 10 |
| Heteroscedasticity | W | Essential | new 10 |
| Logistic regression | S | Essential | logistic-regression |
| Odds, odds ratio and log-odds | W | Essential | new 10 |
| Maximum likelihood in logistic regression | W | Essential | new 6; logistic-regression (in part: log loss, not named as likelihood) |
| Regularization: Ridge, Lasso, Elastic Net | S | Essential | ridge-lasso |
| Polynomial regression | W | Essential | polynomial-regression |
| Model diagnostics and statistical significance | W | Essential | new 10 |

### 7. Bayesian statistics

| Topic | Depth | Priority | Taught in |
|---|---|---|---|
| Frequentist vs Bayesian approach | W | Essential | new 12 |
| Prior, likelihood and posterior | S | Essential | new 12; naive-bayes |
| Bayes' theorem in statistical inference | W | Essential | new 12 |
| Bayesian updating | W | Essential | new 12 |
| MAP estimation | W | Essential | new 12 |
| Credible intervals | W | Essential | new 12 |
| Conjugate priors | B | Essential | new 12 |
| Bayesian hypothesis testing | B | Study later | new 12 (in part) |
| MCMC and sampling methods | B | Study later | new 16 (in part) |

### 8. Experimental design and A/B testing

| Topic | Depth | Priority | Taught in |
|---|---|---|---|
| Randomization and control groups | S | Essential | new 11 |
| Treatment and control effects | S | Essential | new 11 |
| A/B testing fundamentals | S | Essential | new 11 |
| Sample size and power calculation | S | Essential | new 11 |
| Minimum detectable effect | W | Essential | new 11 |
| Statistical vs practical significance | S | Essential | new 11 |
| Confidence intervals for treatment effects | W | Essential | new 11 |
| A/B test interpretation and decisions | S | Essential | new 11 |
| Confounding variables | S | Essential | new 15 |
| Selection bias | W | Essential | new 15 |
| Multiple testing in experiments | W | Essential | new 15 |
| Peeking | W | Essential | new 15 |
| Sequential testing methods | B | Study later | new 15 (in part) |

### 9. Statistical concepts for machine learning

| Topic | Depth | Priority | Taught in |
|---|---|---|---|
| Bias-variance trade-off | S | Essential | overfitting-underfitting (with the one new math step) |
| Overfitting and underfitting | S | Essential | overfitting-underfitting |
| Train, validation and test sets | S | Essential | train-test-split |
| Cross-validation | S | Essential | train-test-split |
| Data leakage | S | Essential | feature-scaling; full-project |
| Precision, recall, specificity and F1 | S | Essential | metrics; new 14 |
| ROC curve and AUC | S | Essential | new 14; metrics (in part) |
| Feature scaling and standardization | W | Essential | feature-scaling |
| Sampling bias and class imbalance | W | Essential | new 14; metrics (in part) |
| Probability calibration | W | Essential | new 14 |
| Log loss and Brier score | W | Essential | logistic-regression; new 14 |
| Bootstrap and permutation testing | W | Essential | new 13; random-forest (in part) |
| Statistical interpretation of model performance | W | Essential | new 13 |

### 10. Advanced / AI Scientist foundations

| Topic | Depth | Priority | Taught in |
|---|---|---|---|
| Entropy and cross-entropy | W | Essential | decision-tree; softmax-regression |
| Covariance matrices | W | Essential | pca |
| Principal component analysis | W | Essential | pca |
| Monte Carlo estimation | W | Essential | new 16 |
| KL divergence | B | Study later | tsne-umap (in part: the formula is there, not the name) |
| Multivariate Gaussian | W | Study later | gaussian-mixtures; anomaly-detection |
| Mixture models and Gaussian mixtures | B | Study later | gaussian-mixtures |
| Expectation-Maximization | B | Study later | gaussian-mixtures |
| Markov chains | B | Study later | new 16 |
| Maximum entropy principle | B | Study later | — |
| Mutual information | B | Study later | — |
| Stationarity and autocorrelation | B | Study later | — |
| Basic time-series probability and forecasting | B | Study later | — |
| Multivariate statistical analysis | B | Study later | — |
| Variational inference (the idea) | B | Study later | — |
| Statistical foundations of neural networks | B | Study later | logistic-regression, softmax-regression (in part) |

### 11. Practical implementation

| Topic | Depth | Priority | Taught in |
|---|---|---|---|
| Probability and statistics in Python | W | Essential | the code parts of every lesson |
| NumPy: random sampling and vectorized work | W | Essential | numpy-basics; new 3 to 5 |
| SciPy: distributions and tests | W | Essential | new 3, 4, 8, 9 |
| pandas: descriptive statistics and EDA | S | Essential | new 1 |
| statsmodels: modelling and inference | W | Essential | new 10; new 9 |
| scikit-learn: regression, cross-validation, evaluation | S | Essential | linear-regression; train-test-split; metrics |
| Simulating distributions and experiments | W | Essential | new 5, 11, 13 |
| Reading outputs and explaining findings | S | Essential | new 10; new 11 |
