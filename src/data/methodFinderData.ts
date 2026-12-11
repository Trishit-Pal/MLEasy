export type MethodGoal =
  | 'predict-number'
  | 'predict-category'
  | 'find-groups'
  | 'compare-groups'
  | 'run-experiment'
  | 'forecast-time'
  | 'estimate-uncertainty';

export type MethodConstraint =
  | 'interpretable'
  | 'small-data'
  | 'nonlinear'
  | 'rare-events'
  | 'non-normal';

export type MethodEntry = {
  slug: string;
  title: string;
  section: string;
  goals: readonly MethodGoal[];
  tags: readonly MethodConstraint[];
  summary: string;
  watchOut: string;
};

export const METHOD_GOALS: readonly { id: MethodGoal; label: string }[] = [
  { id: 'predict-number', label: 'Predict a number' },
  { id: 'predict-category', label: 'Predict a category' },
  { id: 'find-groups', label: 'Find groups or structure' },
  { id: 'compare-groups', label: 'Compare groups or test a claim' },
  { id: 'run-experiment', label: 'Size or evaluate an A/B test' },
  { id: 'forecast-time', label: 'Forecast over time' },
  { id: 'estimate-uncertainty', label: 'Estimate uncertainty or posterior' },
];

export const METHOD_CONSTRAINTS: readonly { id: MethodConstraint; label: string }[] = [
  { id: 'interpretable', label: 'Easy to explain' },
  { id: 'small-data', label: 'Small dataset' },
  { id: 'nonlinear', label: 'Curved or complex patterns' },
  { id: 'rare-events', label: 'Rare positives / imbalance' },
  { id: 'non-normal', label: 'Skewed or non-normal data' },
];

export const METHOD_ENTRIES: readonly MethodEntry[] = [
  {
    slug: 'regression/linear-regression',
    title: 'Linear regression',
    section: 'Regression',
    goals: ['predict-number'],
    tags: ['interpretable', 'small-data'],
    summary: 'Fits a straight line (or plane) with one clear weight per feature.',
    watchOut: 'Misses curved trends unless you add polynomial or interaction terms.',
  },
  {
    slug: 'regression/ridge-lasso',
    title: 'Ridge and lasso',
    section: 'Regression',
    goals: ['predict-number'],
    tags: ['interpretable', 'small-data'],
    summary: 'Linear regression with a weight penalty to stop overfitting; lasso can drop unused features to zero.',
    watchOut: 'Always scale features first so the penalty treats columns fairly.',
  },
  {
    slug: 'trees/gradient-boosting',
    title: 'Gradient boosting',
    section: 'Trees and ensembles',
    goals: ['predict-number', 'predict-category'],
    tags: ['nonlinear', 'rare-events'],
    summary: 'Builds shallow trees one after another, each correcting the previous mistakes — strong on tabular data.',
    watchOut: 'Can overfit noisy tables if depth or tree count grows unchecked.',
  },
  {
    slug: 'trees/random-forest',
    title: 'Random forest',
    section: 'Trees and ensembles',
    goals: ['predict-number', 'predict-category'],
    tags: ['nonlinear', 'non-normal'],
    summary: 'Averages many independent trees trained on random subsets — sturdy default with minimal tuning.',
    watchOut: 'Less transparent than a single tree and cannot extrapolate outside the training range.',
  },
  {
    slug: 'classification/logistic-regression',
    title: 'Logistic regression',
    section: 'Classification',
    goals: ['predict-category'],
    tags: ['interpretable', 'small-data', 'rare-events'],
    summary: 'Outputs calibrated class probabilities from a linear score, ideal as a first binary classifier.',
    watchOut: 'Assumes a straight decision boundary unless you engineer nonlinear features.',
  },
  {
    slug: 'classification/support-vector-machines',
    title: 'Support vector machines',
    section: 'Classification',
    goals: ['predict-category'],
    tags: ['small-data', 'nonlinear'],
    summary: 'Finds the widest margin separating classes, using kernels for curved boundaries.',
    watchOut: 'Needs feature scaling and slows down on very large datasets.',
  },
  {
    slug: 'neural/multi-layer-network',
    title: 'Multi-layer neural network',
    section: 'Neural networks',
    goals: ['predict-number', 'predict-category'],
    tags: ['nonlinear'],
    summary: 'Stacks nonlinear layers to learn rich representations on complex or high-dimensional inputs.',
    watchOut: 'Needs more data, careful tuning, and is harder to explain than linear or tree models.',
  },
  {
    slug: 'unsupervised/k-means',
    title: 'K-means clustering',
    section: 'Unsupervised',
    goals: ['find-groups'],
    tags: ['interpretable'],
    summary: 'Splits unlabelled rows into k compact, round clusters quickly.',
    watchOut: 'You must pick k upfront, and it struggles with rings, crescents, or outliers.',
  },
  {
    slug: 'unsupervised/dbscan',
    title: 'DBSCAN',
    section: 'Unsupervised',
    goals: ['find-groups'],
    tags: ['nonlinear', 'non-normal'],
    summary: 'Groups dense clouds of any shape and flags isolated points as noise automatically.',
    watchOut: 'Sensitive to the radius (eps) when clusters have very different densities.',
  },
  {
    slug: 'unsupervised/pca',
    title: 'Principal component analysis (PCA)',
    section: 'Unsupervised',
    goals: ['find-groups'],
    tags: ['interpretable'],
    summary: 'Compresses many correlated columns into a few uncorrelated axes keeping the most variance.',
    watchOut: 'Only captures linear directions and requires standardised features.',
  },
  {
    slug: 'unsupervised/anomaly-detection',
    title: 'Anomaly detection',
    section: 'Unsupervised',
    goals: ['find-groups', 'predict-category'],
    tags: ['rare-events', 'non-normal'],
    summary: 'Scores unusual rows without needing labelled fraud or failure examples.',
    watchOut: 'Anomalies are defined relative to training data — verify flagged rows with domain checks.',
  },
  {
    slug: 'inference/choosing-a-test',
    title: 'Choosing a statistical test',
    section: 'Statistical inference',
    goals: ['compare-groups'],
    tags: ['interpretable', 'small-data', 'non-normal'],
    summary: 'Matches your question to Welch t-test, Mann-Whitney rank test, chi-square, or ANOVA.',
    watchOut: 'Heavy outliers can distort mean-based t-tests — switch to rank or permutation tests.',
  },
  {
    slug: 'inference/bootstrap-permutation',
    title: 'Bootstrap and permutation tests',
    section: 'Statistical inference',
    goals: ['compare-groups', 'estimate-uncertainty'],
    tags: ['non-normal', 'small-data'],
    summary: 'Resamples your data directly to build intervals and p-values without bell-curve assumptions.',
    watchOut: 'Still requires independent observations; tiny samples under ~10 rows can under-cover.',
  },
  {
    slug: 'inference/regression-table',
    title: 'Reading a regression table',
    section: 'Statistical inference',
    goals: ['compare-groups', 'predict-number'],
    tags: ['interpretable'],
    summary: 'Checks slopes, standard errors, p-values, and R² to separate real effects from noise.',
    watchOut: 'Collinear predictors inflate standard errors and can flip individual slope signs.',
  },
  {
    slug: 'experiments/ab-testing',
    title: 'A/B testing',
    section: 'Experiments & evaluation',
    goals: ['run-experiment', 'compare-groups'],
    tags: ['interpretable'],
    summary: 'Sizes required traffic from baseline rate and MDE, then scores lift with a 95% CI.',
    watchOut: 'Never stop early on p < 0.05 without sequential bounds — check guardrails and sample ratio.',
  },
  {
    slug: 'experiments/ab-testing-pitfalls',
    title: 'A/B testing pitfalls',
    section: 'Experiments & evaluation',
    goals: ['run-experiment'],
    tags: ['interpretable'],
    summary: 'Protects experiments against daily peeking, multi-metric inflation, confounding, and selection bias.',
    watchOut: 'Checking 10 unadjusted metrics creates a 40% false-win rate even when nothing changed.',
  },
  {
    slug: 'experiments/roc-auc-calibration',
    title: 'ROC, AUC and calibration',
    section: 'Experiments & evaluation',
    goals: ['predict-category', 'run-experiment'],
    tags: ['rare-events', 'interpretable'],
    summary: 'Separates ranking power (AUC) from honest probabilities (Brier score, log loss) under imbalance.',
    watchOut: 'At 1% prevalence, a high ROC AUC can still yield mostly false alarms without calibration.',
  },
  {
    slug: 'advanced/time-series-foundations',
    title: 'Time series foundations',
    section: 'Advanced topics',
    goals: ['forecast-time'],
    tags: ['interpretable', 'non-normal'],
    summary: 'Checks stationarity and autocorrelation (ACF), enforces chronological splits, and scores baselines.',
    watchOut: 'Random k-fold shuffling leaks future timestamps into training and hides forecast failure.',
  },
  {
    slug: 'inference/confidence-intervals',
    title: 'Confidence intervals',
    section: 'Statistical inference',
    goals: ['estimate-uncertainty'],
    tags: ['interpretable', 'small-data'],
    summary: 'Wraps a plausible range around a sample mean or proportion using t or Wilson intervals.',
    watchOut: 'A 95% CI describes long-run coverage across repeated samples, not a 95% chance for one fixed truth.',
  },
  {
    slug: 'inference/bayesian-inference',
    title: 'Bayesian inference',
    section: 'Statistical inference',
    goals: ['estimate-uncertainty', 'run-experiment'],
    tags: ['small-data', 'interpretable'],
    summary: 'Combines a prior with observed data into a full posterior curve and direct 95% credible intervals.',
    watchOut: 'Strong wrong priors can dominate tiny datasets — always test sensitivity to the prior.',
  },
  {
    slug: 'advanced/variational-multivariate',
    title: 'Variational inference & multivariate methods',
    section: 'Advanced topics',
    goals: ['estimate-uncertainty', 'find-groups'],
    tags: ['nonlinear'],
    summary: 'Approximates complex posteriors quickly by optimising the ELBO instead of slow MCMC sampling.',
    watchOut: 'Reverse KL hugs one peak tightly and can understate spread on multi-peaked posteriors.',
  },
];

export type RankedMethod = {
  entry: MethodEntry;
  matchedTags: MethodConstraint[];
};

export function rankMethods(
  goal: MethodGoal,
  constraints: ReadonlySet<MethodConstraint>,
): RankedMethod[] {
  const candidates = METHOD_ENTRIES.filter((entry) => entry.goals.includes(goal));
  const ranked = candidates.map((entry) => {
    const matchedTags = entry.tags.filter((tag) => constraints.has(tag));
    return { entry, matchedTags };
  });
  ranked.sort((a, b) => b.matchedTags.length - a.matchedTags.length);
  return ranked;
}
