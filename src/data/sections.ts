// The whole course map. The sidebar, home page and previous/next links are built from this.
// A topic only becomes a link once its content file exists in src/content/topics/.

export type TopicRef = { slug: string; title: string };
// compare: false keeps a section off the comparison pages (its lessons have no summary card to compare).
export type Section = { id: string; title: string; topics: TopicRef[]; compare: boolean };

function section(id: string, title: string, topics: [string, string][], options: { compare?: boolean } = {}): Section {
  return {
    id,
    title,
    topics: topics.map(([name, topicTitle]) => ({ slug: `${id}/${name}`, title: topicTitle })),
    compare: options.compare ?? true,
  };
}

export const SECTIONS: Section[] = [
  section('starter', 'Starter lessons', [
    ['what-is-ml', 'What is machine learning?'],
    ['numpy-basics', 'NumPy basics'],
    ['vectors-and-matrices', 'Vectors and matrices'],
    ['slopes-derivatives-gradients', 'Slopes, derivatives and gradients'],
    ['probability-basics', 'Probability basics'],
  ]),
  section('core', 'Core ideas', [
    ['train-test-split', 'Train/test split and cross-validation'],
    ['overfitting-underfitting', 'Overfitting and underfitting'],
    ['feature-scaling', 'Feature scaling and encoding'],
    ['metrics', 'Measuring how good a model is'],
    ['hyperparameter-tuning', 'Hyperparameter tuning'],
  ]),
  section('optimization', 'Optimization', [
    ['gradient-descent', 'Gradient descent'],
    ['stochastic-gradient-descent', 'Stochastic and mini-batch gradient descent'],
    ['momentum', 'Momentum and Nesterov'],
    ['adagrad-rmsprop', 'AdaGrad and RMSProp'],
    ['adam', 'Adam'],
    ['learning-rate-schedules', 'Learning rate schedules'],
  ]),
  section('regression', 'Regression', [
    ['linear-regression', 'Linear regression'],
    ['polynomial-regression', 'Polynomial regression'],
    ['ridge-lasso', 'Ridge, Lasso and Elastic Net'],
  ]),
  section('classification', 'Classification', [
    ['logistic-regression', 'Logistic regression'],
    ['softmax-regression', 'Softmax regression'],
    ['k-nearest-neighbours', 'K-nearest neighbours'],
    ['naive-bayes', 'Naive Bayes'],
    ['support-vector-machines', 'Support vector machines and kernels'],
  ]),
  section('trees', 'Trees and ensembles', [
    ['decision-tree', 'Decision tree'],
    ['random-forest', 'Bagging and random forest'],
    ['adaboost', 'AdaBoost'],
    ['gradient-boosting', 'Gradient boosting'],
    ['xgboost-lightgbm', 'XGBoost and LightGBM'],
  ]),
  section('unsupervised', 'Unsupervised learning', [
    ['k-means', 'K-means clustering'],
    ['hierarchical-clustering', 'Hierarchical clustering'],
    ['dbscan', 'DBSCAN'],
    ['gaussian-mixtures', 'Gaussian mixtures (EM)'],
    ['pca', 'Principal component analysis (PCA)'],
    ['tsne-umap', 't-SNE and UMAP'],
    ['anomaly-detection', 'Anomaly detection'],
  ]),
  section('neural', 'Neural networks', [
    ['perceptron', 'Perceptron'],
    ['multi-layer-network', 'Multi-layer network and activations'],
    ['backpropagation', 'Backpropagation'],
    ['training-tricks', 'Training tricks'],
  ]),
  section('wrap-up', 'Wrap-up', [
    ['which-algorithm-when', 'Which algorithm when?'],
    ['full-project', 'One full project, start to end'],
  ]),
  section('probability', 'Probability and distributions', [
    ['describing-data', 'Describing data'],
    ['random-variables', 'Random variables and expected value'],
    ['discrete-distributions', 'Bernoulli, binomial, geometric and Poisson'],
    ['continuous-distributions', 'Uniform, exponential, gamma and beta'],
    ['central-limit-theorem', 'Law of large numbers and the Central Limit Theorem'],
    ['markov-chains-monte-carlo', 'Markov chains and Monte Carlo'],
  ], { compare: false }),
  section('inference', 'Statistical inference', [
    ['maximum-likelihood', 'Maximum likelihood estimation'],
    ['confidence-intervals', 'Confidence intervals'],
    ['hypothesis-tests', 'Hypothesis testing, power and multiple testing'],
    ['choosing-a-test', 'Choosing a test: t, chi-square and rank tests'],
    ['regression-table', 'Reading a regression table'],
    ['bootstrap-permutation', 'Bootstrap and permutation tests'],
    ['bayesian-inference', 'Bayesian inference'],
  ], { compare: false }),
  section('experiments', 'Experiments and model checks', [
    ['ab-testing', 'A/B testing'],
    ['ab-testing-pitfalls', 'A/B testing pitfalls'],
    ['roc-auc-calibration', 'ROC, AUC and calibration'],
  ], { compare: false }),
  section('advanced', 'Advanced foundations', [
    ['information-theory', 'Information theory: entropy, KL, mutual information and MaxEnt'],
    ['time-series-foundations', 'Time series: stationarity, autocorrelation and forecasting'],
    ['variational-multivariate', 'Variational inference and multivariate methods'],
  ], { compare: false }),
];

export function allTopics(): (TopicRef & { sectionId: string })[] {
  return SECTIONS.flatMap((s) => s.topics.map((t) => ({ ...t, sectionId: s.id })));
}

// What the comparison pages show.
export function comparedSections(sections: Section[] = SECTIONS): Section[] {
  return sections.filter((s) => s.compare);
}

export function comparedTopics(sections: Section[] = SECTIONS): (TopicRef & { sectionId: string })[] {
  return comparedSections(sections).flatMap((s) => s.topics.map((t) => ({ ...t, sectionId: s.id })));
}
