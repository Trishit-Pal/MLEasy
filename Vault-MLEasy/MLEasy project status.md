---
project: MLEasy
updated: 2026-12-07
branch: milestone-11-experiments
status: Milestones 10 & 11 complete on milestone-11-experiments (commit 9cb5869; 58 lessons, 12 sections, 71 playgrounds, 0 planned, all 7 gates passing). Live session handoffs now live in memory.md at repo root; ready for Stage 6 merge to main and Vercel deployment upon confirmation.
tags:
  - mleasy
  - status
---

# MLEasy project status

> Historical milestone archive. For live repo state and the latest task brief, read `memory.md` at the repository root.

A website that teaches machine learning in simple English, from the first idea to neural networks. Every lesson has: how the algorithm works, the math one step at a time, code from scratch and with a Python library, and 2D and 3D graphs with sliders.

> [!info] Where the project lives
> - Live memory & latest task brief: `memory.md` (repo root)
> - Design: `docs/superpowers/specs/2026-11-17-mleasy-design.md`
> - Plans: `docs/superpowers/plans/`
> - Historical ledger: `.superpowers/sdd/2026-11-24-refactors-offline-math/progress.md`
> - Every ruling I made, with its cost if wrong: [[MLEasy rulings (refactors, offline, math)]]
> - To look at the site: `http://localhost:4321/` while the preview server runs (it shows the final build)

## What is done

| Step | Content | State |
|---|---|---|
| Milestones 1 to 6 | All 42 lessons, 53 playgrounds, glossary, comparison page | Done and reviewed |
| Part 1 | Refactors: shared helpers, one playground per file, tests split by section | Done and reviewed |
| Part 2 (Milestone 7) | Offline saving: the site saves itself in the browser and works without internet | Done and reviewed |
| Part 3 (Milestone 8) | Deeper math walk-through in 40 lessons | Done and reviewed (2026-11-30, final commit `6518859`) |

**Merged to `main` on 2026-11-30, locally, on your order.** `main` moved forward from the first commit to `6518859` (264 commits); it is the same commit as `milestone-8`, so the tested files are the merged files. The repository has no remote: nothing is pushed and nothing is published. The branches `milestone-1` … `milestone-8` still exist (I did not delete them); the working folder is still on `milestone-8`.

## Part 3: the math walk-through

For every formula: where it comes from, the formula in words, a table of its symbols, and a hand calculation with numbers. Every number in a hand calculation is checked by a Python assertion.

| Task | Section | Lessons | State |
|---|---|---|---|
| 11 | Starter | 5 | Done, reviewed |
| 12 | Core ideas | 5 | Done, reviewed |
| 13 | Optimization | 6 | Done, reviewed |
| 14 | Regression | 3 | Done, reviewed |
| 15 | Classification | 5 | Done, reviewed |
| 16 | Trees and ensembles | 5 | Done, reviewed |
| 17 | Unsupervised | 7 | Done, reviewed |
| 18 | Neural networks | 4 | Done, reviewed |

The temporary guard list is deleted: the structure test now checks all 40 lessons with a math section.

### Review of the whole part (2026-11-30)

Verdict: **Ready with fixes.** No mathematical error found. 2 important and 20 small findings; each had its exact wording. One fix pass applied the complete list (38 items, 4 cuts of new text, 1 new browser test). A second reviewer confirmed all 43 and found nothing that blocks.

> [!success] The one open point is fixed (you said "fix it" on 2026-11-30)
> "What is machine learning" (step 3) and "k-nearest neighbours" (step 1) said "the two differences are the short sides of a right-angled triangle", while the differences in both worked examples are negative. Both now say "without their minus signs" / "without their signs" (commit `6518859`). A second reviewer confirmed the two sentences, and all six checks passed again on that commit.

- Important 1: the overfitting lesson said in one step "a large gap means the model has memorised" and, 25 lines below, "the gap at degree 1 is not memorising".
- Important 2: the XGBoost lesson named two settings for its match with the library; the match needs four (also `reg_lambda` and the start at the mean).
- Links: 84 links between math sections, none broken, none pointing forward to a derivation.
- Python checks: 870 numbers of worked examples, none of the new ones without a check.
- All 40 pages in the browser: no sideways scrolling of the page at phone width (390 × 844), in classroom mode, and at 1024 × 768 in classroom mode; no formula error. On a phone 55 of 195 displayed formulas are wider than their box and scroll inside it, as the rule asks.
- Not done by the reviewer: no page was looked at by eye; 31 of the 40 math sections were searched by script, not read line by line (each was read line by line in its own task review).

### The six checks on the final commit `6518859`, the commit that `main` points at (run on 2026-11-30)

- 1,615 unit tests pass
- 436 browser tests pass, none failed, none flaky (42 of them are new: every lesson at 1024 × 768 in classroom mode)
- Type check: 0 errors, 0 warnings, 0 hints
- Build: 54 pages; the offline file list holds 238 addresses
- Offline check: nothing loads from another server
- Python snippet check: 41 folders pass

### How much longer the math sections are

All 40 together: 29,184 words before, 51,803 now, which is 1.78 times on average. 9 sections are at or under 1.6 times, 23 between 1.6 and 2 times, 8 at 2 times or more:

| Lesson | Words before | Words now | Factor |
|---|---|---|---|
| Probability basics | 936 | 2,259 | 2.41 |
| Slopes, derivatives, gradients | 924 | 2,215 | 2.40 |
| XGBoost and LightGBM | 651 | 1,479 | 2.27 |
| Train-test split | 504 | 1,127 | 2.24 |
| Hyperparameter tuning | 492 | 1,084 | 2.20 |
| What is machine learning | 478 | 1,030 | 2.15 |
| Vectors and matrices | 829 | 1,779 | 2.15 |
| Feature scaling | 733 | 1,500 | 2.05 |

You asked for "a bit more detailed". This is more than "a bit", most of all in the first lessons a beginner reads, which were written before I set a length stop of 1.6 times. If it is too long, the worked examples are the first thing to shorten.

### What the reviews corrected so far

- A false statement in the vectors lesson: multiplying an arrow by a negative number turns it round.
- A false statement in the gradient descent lesson: the walk reaches the bottom only if the learning rate is small enough. The limit for the lesson's own surfaces is now given.
- An old rounding error in the feature scaling lesson (−1.22 against −1.23).
- The overfitting lesson now says that part of the gap between training and test loss is chance.
- Missing formulas added: the chain rule, Bayes' rule, the spread of the folds, warm-up.
- Regression: the ridge and lasso lesson now says that its α is the penalty strength, not the learning rate; the polynomial lesson says that its column count leaves out the column of ones; the formula for the pull of the ridge penalty has its own hand calculation.

- Classification: the logistic regression lesson was missing one line of algebra on the way to "prediction minus answer" (without it a careful reader gets the wrong sign). The SVM lesson gave a false reason for the playground showing 1.37 where scikit-learn gives 1.36: the two solvers end at slightly different models (widths 1.3651 and 1.3646). The naive Bayes lesson now says that the words must be independent inside each group, and what `var_smoothing` really adds.
- Trees: the XGBoost lesson said three times that XGBoost gives the same numbers, without naming the settings. Now every match names them (one question, a learning rate of 1, λ = 0 or 2). One claim was false with XGBoost's default λ = 1: "with γ = 60 the question stays". The AdaBoost lesson now says that "the wrong points carry half of the weight" holds only with the full say. The random forest lesson describes the importance of an input as scikit-learn really calculates it.
- Unsupervised: the k-means lesson said "both moves lower this number"; the true claim is that neither move can raise it. An old division in the Gaussian mixtures lesson was wrong ("3.33 ÷ 6 = 0.55"; it is 0.555), and the first correction used rounded amounts too; the page now shows the rounded division and says what the unrounded values give. The t-SNE lesson now calculates the share itself in its example and says that each pair counts twice. The PCA lesson names the n − 1 convention of scikit-learn. Four Python checks that only repeated arithmetic on typed digits now compare with the library's own values.
- Neural networks: three products of rounded numbers in the backpropagation lesson showed 0.755 where the true value is 0.756, and the page now says once that the number is −0.3775 to four places. The training tricks lesson said "The biases are not decayed", which is false for its own PyTorch code, and "Libraries do this for you", which is not true for PyTorch's default start of a layer. The multi-layer network lesson now says that the step function has no slope at its jump.

> [!note] Two subagents stalled on 2026-11-26
> A writer and a reviewer each stopped working for one to three hours with no command running. I stopped and resumed both; no work was lost. I did not find the cause. If the computer goes to sleep, that would explain it. The night of 2026-11-26 fits this: no file changed from 23:51 to 08:23, and the writer went on by itself in the morning.
> **Cause found on 2026-11-27:** the Windows System log shows the computer entering standby at 11:14 ("Idle Timeout") and leaving it at 11:54 (a key was pressed). The writer did nothing in that time and went on afterwards. So the work pauses whenever the computer goes to standby. To let it run while you are away, set the sleep time to "Never" while plugged in (Settings → System → Power, or `powercfg /change standby-timeout-ac 0`). This is your setting; I did not change it.

> [!warning] One download without your yes (2026-11-27)
> The writer of Task 15 ran `npx esbuild` once to check a number. esbuild was not in the project, so npx downloaded it into its own cache outside the project. The project and its package files did not change. Later writers and reviewers are told not to do this.

## Milestone 9: statistics checklist and the first five statistics lessons (complete on `milestone-9`)

Approved by you on 2026-11-26, completed on 2026-12-01, and hardened, source-grounded, and UI/UX + React reviewed on 2026-12-02..03 (`FP-1`–`FP-11`, `R1`–`R9`, `/sources/`, `LICENSE`, SEO, UI/UX + React fixes) on `milestone-9` (final commit `3a6f734`, not merged to `main` yet).

| Task | Content | State |
|---|---|---|
| 1 to 3 | Checklist page with 139 topics and ticks | Done, reviewed |
| 4 | Lesson "Describing data" (adds pandas 3.0.6) | Done, reviewed |
| 5 | Lesson "Random variables and expected value" | Done, reviewed (`R2`, `d410ad0`) |
| 6 | Lesson "Bernoulli, binomial, geometric and Poisson" | Done, reviewed (`R2`, `d410ad0`) |
| 7 | Lesson "Uniform, exponential, gamma and beta" | Done, reviewed (`R2`, `d410ad0`) |
| 8 | Lesson "Law of large numbers and the Central Limit Theorem" | Done, reviewed (`R2`, `d410ad0`) |
| 9 | Finish: coverage audit, deferred minors, README, all six checks | Done (`6772486`) |
| FP-1..6 | Hardening: custom 404, clickjacking headers, `/_astro/*` cache, SW `redirect: 'error'`, `updateWatcher`, `PlaygroundErrorBoundary` | Done (`08ad97a`..`1d5df77`) |
| R1..R9 & FP-7..11 | Island-root error boundaries (100% coverage), `R2` lesson & `#anchor` audit, SW protocol/origin guards, WOFF2 KaTeX font pruning, streaming CSV caps, runtime `<select>` validation, `aria-busy` drag throttling | Done (`74fad1e`..`e6e4069`) |
| Sources, LICENSE & SEO | Central `src/data/sources.ts` + `/sources/` page + per-lesson citations, dual MIT / CC BY-NC-SA 4.0 `LICENSE`, OpenGraph/canonical/`robots.txt`/`sitemap.xml` | Done (`51317fe`, `8a7a2ff`) |
| UI/UX & React Review | Header `Sources` + `aria-current="page"`, Classroom URL wrapping, `44×44px` `.joint-cell` buttons, `tabular-nums`, `CltPlayground` & `DiePlayground` hook split, 2-decimal SVG path rounding, `O(1)` `Set` hit-testing | Done (`bbfa35b`, `3a6f734`) |

> [!info] Where the work is (changed on 2026-11-30)
> - The work is in `C:\Projects\MLEasy`, on the branch `milestone-9`. Only that folder has the Python environment that the lessons need.
> - To look at it: run `npm run preview` and open `http://localhost:4321/` (`http://localhost:4321/checklist/` for the checklist, `http://localhost:4321/sources/` for sources and datasets).
> - `milestone-9` was joined with the finished math walk-through by a merge of `main` (commit `77330c3`, no conflict). Nothing of Milestone 9 is merged to `main` yet (left for your review).
> - The old copy `C:\Projects\MLEasy-m9` still exists and is no longer used. I deleted nothing there. Say when it may go.
> - Ledger: `.superpowers/sdd/2026-11-26-milestone-9-statistics/progress.md` in the main folder.

### Checks on final commit `e4eed45` on `milestone-10-ux` (`main` at `3a6f734`, run on 2026-12-04)

- 2,001 unit tests pass across 135 files (`npx vitest run`)
- 501 browser tests pass across all 15 spec files (`330` Batch 1 + `171` Batch 2), 0 failed, 0 flaky
- Type check: 0 errors, 0 warnings, 0 hints (395 files)
- Build: 62 pages + `/search-index.json` (precached in `dist/sw.js`, 223 offline addresses); 0 `.katex-error`; 0 `class="soon"` badges on `/`
- Offline check: nothing loads from another server (`npm run -s check:offline`, auditing HTML, CSS, and app JS bundles)
- Python snippet check: all 46 folders pass (`npm run -s snippets:check`, now including real `umap-learn==0.5.12` output in `python/tsne-umap/umap_example.py`)
- New Study & Classroom UX on `milestone-10-ux` (`07c4d82`..`e4eed45`):
  - Offline `<dialog>` site search (`Ctrl/Cmd+K` + header `Search` button) over lessons, math headings, glossary terms, and checklist rows
  - `/checklist/` live filter bar (`Filter`, `Status`, `Priority`, `Lessons`, `Depth`) + inline two-step `Clear all ticks` confirmation
  - `/glossary/` live filter + automatic build-time `"Used in"` lesson backlinks
  - `PlaygroundFrame` `"Copy link"` control-snapshot URL sharing (`#pg-<slug>?...` with pre-hydration scroll trigger) + `"Save PNG"` (`2x` high-DPI composite) + `Plot2D` `K4`/`K6` visual refinements

What `/checklist/` shows today: 139 topics; 57 link fully to a lesson that teaches them, 18 say "in part" with a link, 61 say "not taught here yet", and 3 show a note (2 "school math: not taught here", 1 "practised in the code parts of every lesson"). `PLANNED` holds the 11 remaining slugs for Milestones 10 and 11.

> [!info] Where it is written down
> - Design: `docs/superpowers/specs/2026-11-26-statistics-checklist-design.md`
> - Build plan for Milestone 9: `docs/superpowers/plans/2026-11-26-milestone-9-statistics.md`
> - Both were written on the branch `statistics-design` (two documents, no code), kept apart because Part 3 was running on `milestone-8`. That branch is now part of `milestone-9`.

What you decided:

- A checklist page, `/checklist/`, with 139 probability and statistics topics. Each has a depth label (Basic understanding, Working knowledge, Strong understanding) and is marked Essential (121) or Study later (18).
- Ticks on that page, saved in the browser only. This is the one exception to "no progress tracking".
- 16 new lessons in three new sections, not a lesson for every topic.
- pandas and statsmodels may be installed.

| Milestone | Content | State |
|---|---|---|
| 9 | Checklist page; lessons: Describing data, Random variables, Discrete distributions, Continuous distributions, Central Limit Theorem; plus FP-1..6 hardening | Complete on `milestone-9` (`1d5df77`), ready to merge to `main` |
| 10 | Maximum likelihood, Confidence intervals, Hypothesis tests, Choosing a test, Bootstrap and permutation tests, Reading a regression table | Plan written when it starts |
| 11 | A/B testing, A/B testing pitfalls, Bayesian inference, ROC, AUC and calibration, Markov chains and Monte Carlo | Plan written when it starts |

Calls I made for this project (change any of them):

- **Readers.** I assumed the same learners as the rest of the site, not only your own interview preparation. *Cost if wrong: the order of the sidebar and the classroom checks would change.*
- **New lessons stay off the "Compare the algorithms" page.** *Cost if wrong: one setting per section.*
- **One existing lesson gets a new math step:** the bias-variance trade-off in "Overfitting and underfitting" (in Milestone 10 or 11). No other old lesson is changed. *Cost if wrong: that checklist row stays "in part".*
- **School math gets no lessons** (algebra, logarithms, functions and graphs). The checklist says "school math: not taught here".
- **The letter s.** The starter lesson writes `s` for the spread that divides by n. The statistics lessons write `σ` for that and `s` for the sample spread that divides by n − 1, as statistics books do. The first new lesson says so; the starter lesson is not changed. *Cost if wrong: a rename in the starter lesson and its tests.*
- **Long lessons.** A checklist row links to a lesson only when the lesson reaches the row's depth. Lessons 1, 2, 5, 9 and 10 carry 8 to 11 rows each and will be the longest pages of the site. A row that cannot be reached is marked "in part" and reported to you.
- **statsmodels is installed in Milestone 10**, where it is first used; pandas in Milestone 9.
- **"In part" while a lesson is missing.** A topic whose main lesson is not written yet, but which an old lesson touches, shows "in part: " before the link (for example "Mean, median, mode" → Probability basics, which teaches the mean only). When the new lesson exists, the words go away by themselves. *Cost if wrong: a few topics that an old lesson already teaches fully say "in part" for some weeks.*
- **Two open tabs.** Ticks are not synced between two open tabs of the checklist: the tab ticked last wins. Your design asks for no syncing, so this is only noted in the code.
- **Without JavaScript** the page shows every topic and says "Ticks need JavaScript. Without it your ticks are not counted and not kept."

## Rulings I made (the ones you may want to change)

Each ruling has its cost if it is wrong. The full list (65 rulings, in the order I made them) is in [[MLEasy rulings (refactors, offline, math)]]. The ones below are the ones you are most likely to want to change.

> [!warning] Length of the math sections
> You asked for "a bit more detailed". The math sections of the core lessons are now about twice as long as before (for example overfitting: 605 → 1,164 words). From Task 13 on there is a hard stop at 1.6 times, and the optimization lessons are at 1.52 to 1.59 times. Regression: linear regression 1.63, polynomial regression 1.50, ridge and lasso 1.79 (1,166 words; it was the shortest section, and every added part was demanded by the review, so I accepted it). Classification: logistic regression 1.85 (1,548 words), softmax regression 1.62, k-nearest neighbours 1.59, naive Bayes 1.63, support vector machines 1.72 (1,549 words). The reviewer found only required parts left, so I accepted these too. Trees: decision tree 1.71, random forest 1.62, AdaBoost 1.62, gradient boosting 1.62, **XGBoost and LightGBM 2.21 (651 → 1,441 words)**. The XGBoost section is the longest growth of all: the plan asked for two new steps and two new derivations there, and the review demanded the settings of every XGBoost match. I cut no old text, because your rule was "remove nothing". If you want it shorter, the first candidates are the old passages "Other losses" and "200 points against 2". Unsupervised: k-means 1.62, hierarchical clustering 1.67, DBSCAN 1.48, Gaussian mixtures 1.65 (1,591 words), PCA 1.73, t-SNE and UMAP 1.71, anomaly detection 1.63. Every added word of the fix round was demanded by a finding; only new text was cut. Neural networks: perceptron 1.64, multi-layer network 1.83 (1,408 words), backpropagation 1.48, training tricks 1.76 (the plan required a new batch normalisation step there).
> **Cost if wrong:** the sections are too long for you. Then the worked examples are the first thing to shorten.

- **Offline message position.** The first "Saved for offline" in a tab and "New version available" appear as a bar at the bottom of the window. On later pages "Saved" stays quietly above the footer. *Cost if wrong: one CSS class to remove.*
- **Offline downloads.** The saving step asks the server about every file but lets it answer "not changed". *Cost if wrong: on a host that sends no file versions, every update downloads all 11.7 MB again.*
- **Redirecting host.** Service worker precaching sets `redirect: 'error'` (`FP-3`), so captive portals or SSO redirects fail loudly instead of caching HTML under a lesson URL. *Cost if wrong: if a host intentionally redirects saved routes, precaching refuses until redirects are removed at the host.*
- **NumPy lesson heading.** It stays "The rules, one at a time" (not "The math, one step at a time"). *Cost if wrong: one heading to rename.*
- **Letters for the learning rate.** The starter lesson writes η, the optimization lessons write α. Nothing was renamed; the symbol table says so. *Cost if wrong: a search and replace in six lessons and their tests.*
- **Do not teach twice.** A rule that another lesson teaches is used in one line with a link. The home of a derivation is the lesson that is read first: linear regression derives the gradients of the mean squared error itself, and later lessons link back to it. (I first ruled the other way round; the review showed that link was circular, and I reversed it.) *Cost if wrong: a learner who opens only one lesson must follow a link.*
- **Small findings.** Review findings rated "minor" are noted in the ledger and decided at the review of the whole part, unless they are about truth; those are fixed at once.

## Open for you

- [x] Merge the branches `milestone-1` … `milestone-8` to `main`: done on 2026-11-30, locally, on your order (fast-forward to `6518859`)
- [ ] Say if the branch names `milestone-1` … `milestone-8` may be deleted now that `main` holds everything (`git branch -d` is safe; I kept them)
- [ ] Choose a host and publish
- [ ] Say yes or no to installing `umap-learn` (needed only for the UMAP part of one lesson)
- [ ] Decide when to delete the backup file `C:\Projects\MLEasy-backup-before-history-rewrite.bundle` (it still holds the old email address)
- [ ] Read one finished math section and tell me if the length is right (for example the gradient descent lesson, 1.56 times, and the slopes lesson, 2.40 times). This is the main open question of Part 3.
- [x] The open point "the two differences are the short sides": you said "fix it" on 2026-11-30; fixed and re-checked (commit `6518859`)
- [ ] Old text I did not cut, because your rule was "remove nothing": in XGBoost the passages "Other losses", "200 points against 2" and the closing paragraph of step 5. Say if they may go.
- [ ] The work folders `.superpowers/sdd/2026-11-24-refactors-offline-math/` and `.superpowers/sdd/2026-11-24-milestone-7-offline/` (not in git) are still kept after the merge: the statistics project reads rule files from the first one, and deleting them cannot be undone. Say when they may go.
- [x] Build plan for Milestone 9 (statistics): you said yes on 2026-11-26. The checklist page is built; the lessons start when Part 3 is finished.
- [ ] Look at the checklist page (see "Where the checklist page is") and tell me if the depth labels and the Essential / Study later split are right for you

## Host-day checklist (from the offline review & FP-1..FP-6)

- [x] Header rules configured in `vercel.json` and `public/_headers` for `/sw.js` (`Cache-Control: no-cache`, explicit JS `Content-Type`), clickjacking (`X-Frame-Options: DENY`, `CSP: frame-ancestors 'none'`), and immutable `/_astro/*` caching — verify live response headers on host day
- [x] Client-side SW guards in place (`trailingSlash: 'always'`, `redirect: 'error'` on `SAVE`, `watchForUpdate` race fix) — verify live host answers 200 without redirect
- [x] Custom `src/pages/404.astro` built (`dist/404.html`, excluded from `sw.js` precache) — verify live host serves HTTP 404 for unknown paths
- [ ] The site is served over HTTPS at the root of its address
- [ ] Compression is on; measure the real size of a first save
- [ ] Walk the offline check and one real update in Chrome, Firefox and Safari on a phone
- [ ] Optional post-launch hardening items `FP-7`–`FP-11` (`REVIEW_AND_FIX_PLAN.md`) if desired after deploy
- [ ] The Node version of the build is 20.12 or later

## Not tested

- Firefox and Safari (the browser tests run in Chromium only)
- Touch on a real phone (tested under emulation only)
- A real host
