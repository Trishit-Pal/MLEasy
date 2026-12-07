// Authoritative references, dataset origins and pinned verification libraries for MLEasy.
// Shown on /sources/ and at the bottom of every lesson via Topic.astro.

export type SourceKind = 'textbook' | 'paper' | 'docs' | 'dataset';

export type SourceRef = {
  id: string;
  title: string;
  authors: string;
  year: string;
  kind: SourceKind;
  url: string;
  /** How to access or retrieve the source, and how it is used here. */
  retrieval: string;
};

export type DatasetSource = {
  id: string;
  name: string;
  usedIn: string;
  origin: 'Synthetic' | 'Public benchmark';
  retrieval: string;
  url?: string;
};

export type VerificationLibrary = {
  /** Exact package name as pinned in requirements.txt. */
  packageName: string;
  label: string;
  version: string;
  role: string;
  url: string;
};

export const SOURCES: Record<string, SourceRef> = {
  islr: {
    id: 'islr',
    title: 'An Introduction to Statistical Learning (2nd ed.)',
    authors: 'Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani',
    year: '2021',
    kind: 'textbook',
    url: 'https://www.statlearning.com/',
    retrieval: 'Free PDF from the authors at statlearning.com (Springer, ISBN 978-1-0716-1417-4).',
  },
  esl: {
    id: 'esl',
    title: 'The Elements of Statistical Learning (2nd ed.)',
    authors: 'Trevor Hastie, Robert Tibshirani, Jerome Friedman',
    year: '2009',
    kind: 'textbook',
    url: 'https://hastie.su.domains/ElemStatLearn/',
    retrieval: 'Free PDF from the authors at hastie.su.domains/ElemStatLearn/ (Springer).',
  },
  prml: {
    id: 'prml',
    title: 'Pattern Recognition and Machine Learning',
    authors: 'Christopher M. Bishop',
    year: '2006',
    kind: 'textbook',
    url: 'https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/',
    retrieval: 'Free PDF from Microsoft Research (Springer, ISBN 978-0-387-31073-2).',
  },
  dlbook: {
    id: 'dlbook',
    title: 'Deep Learning',
    authors: 'Ian Goodfellow, Yoshua Bengio, Aaron Courville',
    year: '2016',
    kind: 'textbook',
    url: 'https://www.deeplearningbook.org/',
    retrieval: 'Free online HTML edition at deeplearningbook.org (MIT Press).',
  },
  blitzstein: {
    id: 'blitzstein',
    title: 'Introduction to Probability (2nd ed.)',
    authors: 'Joseph K. Blitzstein, Jessica Hwang',
    year: '2019',
    kind: 'textbook',
    url: 'https://projects.iq.harvard.edu/stat110/home',
    retrieval: 'Free online edition and Harvard Stat 110 course materials at projects.iq.harvard.edu/stat110.',
  },
  wasserman: {
    id: 'wasserman',
    title: 'All of Statistics: A Concise Course in Statistical Inference',
    authors: 'Larry Wasserman',
    year: '2004',
    kind: 'textbook',
    url: 'https://link.springer.com/book/10.1007/978-0-387-21736-9',
    retrieval: 'Springer textbook (DOI 10.1007/978-0-387-21736-9).',
  },
  numpyDocs: {
    id: 'numpyDocs',
    title: 'NumPy Reference Documentation',
    authors: 'NumPy Developers',
    year: '2024',
    kind: 'docs',
    url: 'https://numpy.org/doc/stable/',
    retrieval: 'Official online reference at numpy.org/doc/stable/; verified locally with numpy==1.26.4.',
  },
  scipyDocs: {
    id: 'scipyDocs',
    title: 'SciPy Statistical Functions (scipy.stats)',
    authors: 'SciPy Developers',
    year: '2025',
    kind: 'docs',
    url: 'https://docs.scipy.org/doc/scipy/reference/stats.html',
    retrieval: 'Official online reference at docs.scipy.org; verified locally with scipy==1.17.1.',
  },
  sklearnDocs: {
    id: 'sklearnDocs',
    title: 'scikit-learn User Guide and API Reference',
    authors: 'Fabian Pedregosa et al.',
    year: '2011',
    kind: 'docs',
    url: 'https://scikit-learn.org/stable/user_guide.html',
    retrieval: 'Official online documentation at scikit-learn.org (JMLR 12:2825-2830); verified locally with scikit-learn==1.8.0.',
  },
  pandasDocs: {
    id: 'pandasDocs',
    title: 'pandas User Guide and API Reference',
    authors: 'pandas Development Team',
    year: '2025',
    kind: 'docs',
    url: 'https://pandas.pydata.org/docs/',
    retrieval: 'Official online documentation at pandas.pydata.org/docs/; verified locally with pandas==3.0.6.',
  },
  pytorchDocs: {
    id: 'pytorchDocs',
    title: 'PyTorch Documentation (torch.nn & torch.optim)',
    authors: 'PyTorch Contributors',
    year: '2025',
    kind: 'docs',
    url: 'https://pytorch.org/docs/stable/',
    retrieval: 'Official online documentation at pytorch.org/docs/stable/; verified locally with torch==2.15.0.',
  },
  ruderOptim: {
    id: 'ruderOptim',
    title: 'An overview of gradient descent optimization algorithms',
    authors: 'Sebastian Ruder',
    year: '2016',
    kind: 'paper',
    url: 'https://arxiv.org/abs/1609.04747',
    retrieval: 'Open-access preprint on arXiv (arXiv:1609.04747).',
  },
  nesterov: {
    id: 'nesterov',
    title: 'A method for unconstrained convex minimization problem with the rate of convergence O(1/k^2)',
    authors: 'Yurii Nesterov',
    year: '1983',
    kind: 'paper',
    url: 'https://www.mathnet.ru/eng/dan46009',
    retrieval: 'Doklady AN SSSR 269(3):543-547; summarized in Goodfellow et al. Deep Learning ch. 8.3.',
  },
  adagrad: {
    id: 'adagrad',
    title: 'Adaptive Subgradient Methods for Online Learning and Stochastic Optimization',
    authors: 'John Duchi, Elad Hazan, Yoram Singer',
    year: '2011',
    kind: 'paper',
    url: 'https://jmlr.org/papers/v12/duchi11a.html',
    retrieval: 'Open-access PDF at Journal of Machine Learning Research (JMLR 12:2121-2159).',
  },
  adam: {
    id: 'adam',
    title: 'Adam: A Method for Stochastic Optimization',
    authors: 'Diederik P. Kingma, Jimmy Ba',
    year: '2015',
    kind: 'paper',
    url: 'https://arxiv.org/abs/1412.6980',
    retrieval: 'Open-access ICLR 2015 paper on arXiv (arXiv:1412.6980).',
  },
  loshchilov: {
    id: 'loshchilov',
    title: 'SGDR: Stochastic Gradient Descent with Warm Restarts',
    authors: 'Ilya Loshchilov, Frank Hutter',
    year: '2017',
    kind: 'paper',
    url: 'https://arxiv.org/abs/1608.03983',
    retrieval: 'Open-access ICLR 2017 paper on arXiv (arXiv:1608.03983).',
  },
  lasso: {
    id: 'lasso',
    title: 'Regression Shrinkage and Selection via the Lasso',
    authors: 'Robert Tibshirani',
    year: '1996',
    kind: 'paper',
    url: 'https://academic.oup.com/jrsssb/article/58/1/267/7027929',
    retrieval: 'Journal of the Royal Statistical Society: Series B 58(1):267-288.',
  },
  svm: {
    id: 'svm',
    title: 'Support-Vector Networks',
    authors: 'Corinna Cortes, Vladimir Vapnik',
    year: '1995',
    kind: 'paper',
    url: 'https://link.springer.com/article/10.1007/BF00994018',
    retrieval: 'Machine Learning 20:273-297 (DOI 10.1007/BF00994018).',
  },
  randomForest: {
    id: 'randomForest',
    title: 'Random Forests',
    authors: 'Leo Breiman',
    year: '2001',
    kind: 'paper',
    url: 'https://link.springer.com/article/10.1023/A:1010933404324',
    retrieval: 'Machine Learning 45:5-32 (DOI 10.1023/A:1010933404324).',
  },
  adaboost: {
    id: 'adaboost',
    title: 'A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting',
    authors: 'Yoav Freund, Robert E. Schapire',
    year: '1997',
    kind: 'paper',
    url: 'https://www.sciencedirect.com/science/article/pii/S002200009791504X',
    retrieval: 'Journal of Computer and System Sciences 55(1):119-139.',
  },
  gradBoost: {
    id: 'gradBoost',
    title: 'Greedy Function Approximation: A Gradient Boosting Machine',
    authors: 'Jerome H. Friedman',
    year: '2001',
    kind: 'paper',
    url: 'https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full',
    retrieval: 'Open-access PDF at Project Euclid (Annals of Statistics 29(5):1189-1232).',
  },
  xgboost: {
    id: 'xgboost',
    title: 'XGBoost: A Scalable Tree Boosting System',
    authors: 'Tianqi Chen, Carlos Guestrin',
    year: '2016',
    kind: 'paper',
    url: 'https://arxiv.org/abs/1603.02754',
    retrieval: 'Open-access KDD 2016 paper on arXiv (arXiv:1603.02754); verified locally with xgboost==3.2.0.',
  },
  lightgbm: {
    id: 'lightgbm',
    title: 'LightGBM: A Highly Efficient Gradient Boosting Decision Tree',
    authors: 'Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, Tie-Yan Liu',
    year: '2017',
    kind: 'paper',
    url: 'https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree',
    retrieval: 'Open-access NeurIPS 2017 paper; verified locally with lightgbm==4.7.0.',
  },
  dbscan: {
    id: 'dbscan',
    title: 'A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise',
    authors: 'Martin Ester, Hans-Peter Kriegel, Jorg Sander, Xiaowei Xu',
    year: '1996',
    kind: 'paper',
    url: 'https://cdn.aaai.org/KDD/1996/KDD96-037.pdf',
    retrieval: 'Open-access KDD 1996 proceedings PDF at AAAI.',
  },
  tsne: {
    id: 'tsne',
    title: 'Visualizing Data using t-SNE',
    authors: 'Laurens van der Maaten, Geoffrey Hinton',
    year: '2008',
    kind: 'paper',
    url: 'https://jmlr.org/papers/v9/vandermaaten08a.html',
    retrieval: 'Open-access PDF at Journal of Machine Learning Research (JMLR 9:2579-2605).',
  },
  umap: {
    id: 'umap',
    title: 'UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction',
    authors: 'Leland McInnes, John Healy, James Melville',
    year: '2018',
    kind: 'paper',
    url: 'https://arxiv.org/abs/1802.03426',
    retrieval: 'Open-access preprint on arXiv (arXiv:1802.03426).',
  },
  isolationForest: {
    id: 'isolationForest',
    title: 'Isolation Forest',
    authors: 'Fei Tony Liu, Kai Ming Ting, Zhi-Hua Zhou',
    year: '2008',
    kind: 'paper',
    url: 'https://ieeexplore.ieee.org/document/4781136',
    retrieval: 'IEEE International Conference on Data Mining (ICDM 2008), pp. 413-422.',
  },
  uciDigits: {
    id: 'uciDigits',
    title: 'Optical Recognition of Handwritten Digits',
    authors: 'E. Alpaydin, C. Kaynak',
    year: '1998',
    kind: 'dataset',
    url: 'https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits',
    retrieval: 'UCI Machine Learning Repository (ID 80), retrieved via sklearn.datasets.load_digits() in python/datasets/make_datasets.py.',
  },
  backprop: {
    id: 'backprop',
    title: 'Learning representations by back-propagating errors',
    authors: 'David E. Rumelhart, Geoffrey E. Hinton, Ronald J. Williams',
    year: '1986',
    kind: 'paper',
    url: 'https://www.nature.com/articles/323533a0',
    retrieval: 'Nature 323:533-536 (DOI 10.1038/323533a0).',
  },
  dropout: {
    id: 'dropout',
    title: 'Dropout: A Simple Way to Prevent Neural Networks from Overfitting',
    authors: 'Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever, Ruslan Salakhutdinov',
    year: '2014',
    kind: 'paper',
    url: 'https://jmlr.org/papers/v15/srivastava14a.html',
    retrieval: 'Open-access PDF at Journal of Machine Learning Research (JMLR 15:1929-1958).',
  },
  batchNorm: {
    id: 'batchNorm',
    title: 'Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift',
    authors: 'Sergey Ioffe, Christian Szegedy',
    year: '2015',
    kind: 'paper',
    url: 'https://arxiv.org/abs/1502.03167',
    retrieval: 'Open-access ICML 2015 paper on arXiv (arXiv:1502.03167).',
  },
  marsagliaTsang: {
    id: 'marsagliaTsang',
    title: 'A Simple Method for Generating Gamma Variables',
    authors: 'George Marsaglia, Wai Wan Tsang',
    year: '2000',
    kind: 'paper',
    url: 'https://dl.acm.org/doi/10.1145/358407.358414',
    retrieval: 'ACM Transactions on Mathematical Software 26(3):363-372; used for Gamma and Beta sampling in src/ml/distributions.ts.',
  },
  statsmodelsDocs: {
    id: 'statsmodelsDocs',
    title: 'statsmodels Documentation: Regression and Statistical Tests',
    authors: 'Josef Perktold, Skipper Seabold, Jonathan Taylor and statsmodels contributors',
    year: '2026',
    kind: 'docs',
    url: 'https://www.statsmodels.org/stable/',
    retrieval: 'Official documentation (OLS, proportions and hypothesis tests); verified locally with statsmodels==0.15.0.',
  },
  benjaminiHochberg: {
    id: 'benjaminiHochberg',
    title: 'Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing',
    authors: 'Yoav Benjamini, Yosef Hochberg',
    year: '1995',
    kind: 'paper',
    url: 'https://rss.onlinelibrary.wiley.com/doi/10.1111/j.2517-6161.1995.tb02031.x',
    retrieval: 'Journal of the Royal Statistical Society Series B 57(1):289-300; step-up Benjamini-Hochberg procedure verified against scipy.stats.false_discovery_control.',
  },
  efronBootstrap: {
    id: 'efronBootstrap',
    title: 'Bootstrap Methods: Another Look at the Jackknife',
    authors: 'Bradley Efron',
    year: '1979',
    kind: 'paper',
    url: 'https://projecteuclid.org/journals/annals-of-statistics/volume-7/issue-1/Bootstrap-Methods-Another-Look-at-the-Jackknife/10.1214/aos/1176344552.full',
    retrieval: 'Open-access Annals of Statistics 7(1):1-26 at Project Euclid.',
  },
  gelmanBda: {
    id: 'gelmanBda',
    title: 'Bayesian Data Analysis (3rd Edition)',
    authors: 'Andrew Gelman, John B. Carlin, Hal S. Stern, David B. Dunson, Aki Vehtari, Donald B. Rubin',
    year: '2013',
    kind: 'textbook',
    url: 'https://sites.stat.columbia.edu/gelman/book/',
    retrieval: 'Author book companion (Chapman & Hall/CRC), reference for Beta-Binomial conjugacy, credible intervals and MCMC.',
  },
  kohaviTrustworthy: {
    id: 'kohaviTrustworthy',
    title: 'Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing',
    authors: 'Ron Kohavi, Diane Tang, Ya Xu',
    year: '2020',
    kind: 'textbook',
    url: 'https://experimentguide.com/',
    retrieval: 'Cambridge University Press companion site; reference for power sizing, peeking inflation and multiple-metric pitfalls.',
  },
  niculescuCaruana: {
    id: 'niculescuCaruana',
    title: 'Predicting Good Probabilities With Supervised Learning',
    authors: 'Alexandru Niculescu-Mizil, Rich Caruana',
    year: '2005',
    kind: 'paper',
    url: 'https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf',
    retrieval: 'Open-access ICML 2005 paper; reference for reliability diagrams, Brier score and probability calibration.',
  },
  coverThomas: {
    id: 'coverThomas',
    title: 'Elements of Information Theory (2nd ed.)',
    authors: 'Thomas M. Cover, Joy A. Thomas',
    year: '2006',
    kind: 'textbook',
    url: 'https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X',
    retrieval: 'Wiley monograph (ISBN 978-0-471-24195-9); canonical reference for Shannon entropy, KL divergence, mutual information and Maximum Entropy.',
  },
  hyndmanFpp3: {
    id: 'hyndmanFpp3',
    title: 'Forecasting: Principles and Practice (3rd ed.)',
    authors: 'Rob J. Hyndman, George Athanasopoulos',
    year: '2021',
    kind: 'textbook',
    url: 'https://otexts.com/fpp3/',
    retrieval: 'Free online textbook at otexts.com/fpp3/; reference for stationarity, autocorrelation (ACF), chronological splits and baseline forecasts.',
  },
  bleiVi: {
    id: 'bleiVi',
    title: 'Variational Inference: A Review for Statisticians',
    authors: 'David M. Blei, Alp Kucukelbir, Jon D. McAuliffe',
    year: '2017',
    kind: 'paper',
    url: 'https://arxiv.org/abs/1601.00670',
    retrieval: 'Open-access review paper on arXiv (arXiv:1601.00670); reference for ELBO derivation and reverse KL behavior.',
  },
};

export const DATASET_SOURCES: DatasetSource[] = [
  {
    id: 'synthetic-playgrounds',
    name: '2D and 3D playground datasets (blobs, moons, circles, rings, regression curves)',
    usedIn: 'Classification, regression, trees, clustering, PCA and neural network lessons',
    origin: 'Synthetic',
    retrieval: 'Generated reproducibly with fixed random_state seeds using scikit-learn make_blobs, make_moons and make_circles in python/datasets/make_datasets.py.',
    url: 'https://scikit-learn.org/stable/datasets/sample_generators.html',
  },
  {
    id: 'uci-digits',
    name: 'Handwritten digits 0 to 5 (150 rows, 64 pixel features)',
    usedIn: 't-SNE and UMAP lesson (/topics/unsupervised/tsne-umap/)',
    origin: 'Public benchmark',
    retrieval: 'First 25 examples of digits 0-5 extracted via sklearn.datasets.load_digits() in python/datasets/make_datasets.py from UCI Optical Recognition of Handwritten Digits (Alpaydin & Kaynak, 1998).',
    url: 'https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits',
  },
  {
    id: 'customers-csv',
    name: 'Streaming service customers table (2,000 rows, public/downloads/customers.csv)',
    usedIn: 'One full project, start to end (/topics/wrap-up/full-project/)',
    origin: 'Synthetic',
    retrieval: 'Generated locally with NumPy default_rng(7) from a transparent synthetic churn rule in python/full-project/make_data.py.',
  },
  {
    id: 'worked-examples',
    name: 'Small hand-calculation tables (travel times, exam scores, family counts, loaded die)',
    usedIn: 'Starter, regression, core and probability/statistics lessons',
    origin: 'Synthetic',
    retrieval: 'Original small teaching lists authored directly in src/content/topics/, python/*/, and src/playgrounds/ so every step can be checked by hand.',
  },
];

export const VERIFICATION_LIBRARIES: VerificationLibrary[] = [
  { packageName: 'numpy', label: 'NumPy', version: '1.26.4', role: 'From-scratch array math and seeded RNG reference', url: 'https://numpy.org/doc/stable/' },
  { packageName: 'scipy', label: 'SciPy', version: '1.17.1', role: 'Statistical moments, quantiles, skewness, kurtosis and distribution PDF/CDF fixtures', url: 'https://docs.scipy.org/doc/scipy/' },
  { packageName: 'scikit-learn', label: 'scikit-learn', version: '1.8.0', role: 'Reference ML models, cross-validation, metrics and dataset generators', url: 'https://scikit-learn.org/stable/' },
  { packageName: 'pandas', label: 'pandas', version: '3.0.6', role: 'DataFrame summary statistics and missing-value comparison', url: 'https://pandas.pydata.org/docs/' },
  { packageName: 'statsmodels', label: 'statsmodels', version: '0.15.0', role: 'OLS regression tables, standard errors, t/F statistics, p-values and confidence intervals', url: 'https://www.statsmodels.org/stable/' },
  { packageName: 'xgboost', label: 'XGBoost', version: '3.2.0', role: 'Gradient-boosted tree reference outputs', url: 'https://xgboost.readthedocs.io/en/stable/' },
  { packageName: 'lightgbm', label: 'LightGBM', version: '4.7.0', role: 'Leaf-wise gradient-boosted tree reference outputs', url: 'https://lightgbm.readthedocs.io/en/stable/' },
  { packageName: 'umap-learn', label: 'UMAP', version: '0.5.12', role: 'Manifold neighbour-graph embedding and out-of-sample transform reference', url: 'https://umap-learn.readthedocs.io/en/latest/' },
  { packageName: 'torch', label: 'PyTorch', version: '2.15.0', role: 'Optimizers, autograd backpropagation and neural network training reference', url: 'https://pytorch.org/docs/stable/' },
];

const SECTION_SOURCE_IDS: Record<string, string[]> = {
  starter: ['islr', 'numpyDocs', 'blitzstein'],
  core: ['islr', 'esl', 'sklearnDocs'],
  optimization: ['dlbook', 'ruderOptim', 'pytorchDocs'],
  regression: ['islr', 'esl', 'sklearnDocs'],
  classification: ['islr', 'prml', 'sklearnDocs'],
  trees: ['islr', 'esl', 'sklearnDocs'],
  unsupervised: ['islr', 'esl', 'sklearnDocs'],
  neural: ['dlbook', 'prml', 'pytorchDocs'],
  'wrap-up': ['islr', 'sklearnDocs'],
  probability: ['blitzstein', 'wasserman', 'scipyDocs'],
  inference: ['wasserman', 'islr', 'scipyDocs', 'statsmodelsDocs'],
  experiments: ['kohaviTrustworthy', 'islr', 'scipyDocs', 'statsmodelsDocs'],
  advanced: ['prml', 'scipyDocs'],
};

const TOPIC_EXTRA_SOURCE_IDS: Record<string, string[]> = {
  'optimization/momentum': ['nesterov'],
  'optimization/adagrad-rmsprop': ['adagrad'],
  'optimization/adam': ['adam'],
  'optimization/learning-rate-schedules': ['loshchilov'],
  'regression/ridge-lasso': ['lasso'],
  'classification/support-vector-machines': ['svm'],
  'trees/random-forest': ['randomForest'],
  'trees/adaboost': ['adaboost'],
  'trees/gradient-boosting': ['gradBoost'],
  'trees/xgboost-lightgbm': ['xgboost', 'lightgbm'],
  'unsupervised/dbscan': ['dbscan'],
  'unsupervised/tsne-umap': ['tsne', 'umap', 'uciDigits'],
  'unsupervised/anomaly-detection': ['isolationForest'],
  'neural/backpropagation': ['backprop'],
  'neural/training-tricks': ['dropout', 'batchNorm'],
  'probability/describing-data': ['pandasDocs', 'numpyDocs'],
  'probability/continuous-distributions': ['marsagliaTsang'],
  'inference/hypothesis-tests': ['benjaminiHochberg'],
  'inference/bootstrap-permutation': ['efronBootstrap'],
  'inference/bayesian-inference': ['gelmanBda'],
  'experiments/roc-auc-calibration': ['niculescuCaruana', 'sklearnDocs'],
  'advanced/information-theory': ['coverThomas', 'sklearnDocs'],
  'advanced/time-series-foundations': ['hyndmanFpp3', 'statsmodelsDocs'],
  'advanced/variational-multivariate': ['bleiVi', 'islr'],
};

/** Returns deduplicated authoritative sources for a given lesson slug ("section/topic"). */
export function sourcesForTopic(slug: string): SourceRef[] {
  const sectionId = slug.split('/')[0] ?? '';
  const ids = [...(SECTION_SOURCE_IDS[sectionId] ?? []), ...(TOPIC_EXTRA_SOURCE_IDS[slug] ?? [])];
  const seen = new Set<string>();
  const refs: SourceRef[] = [];
  for (const id of ids) {
    if (seen.has(id)) continue;
    const ref = SOURCES[id];
    if (ref) {
      seen.add(id);
      refs.push(ref);
    }
  }
  return refs;
}
