// Every jargon word used on the site, explained in one or two short sentences.
// <Term id="..."> looks words up here; an unknown id stops the build.

export type GlossaryEntry = { term: string; meaning: string };

export const GLOSSARY: Record<string, GlossaryEntry> = {
  model: {
    term: 'Model',
    meaning: 'A rule that turns an input into a guess. The computer learns the rule from examples.',
  },
  feature: {
    term: 'Feature',
    meaning: 'One piece of information we give the model as input. Example: hours studied.',
  },
  label: {
    term: 'Label',
    meaning: 'The right answer for one example. Example: the real exam score.',
  },
  prediction: {
    term: 'Prediction',
    meaning: 'The answer the model gives for an input. It is a guess, so it can be wrong.',
  },
  parameter: {
    term: 'Parameter',
    meaning: 'A number inside the model that the computer learns from the data. Example: the slope of a line.',
  },
  hyperparameter: {
    term: 'Hyperparameter',
    meaning: 'A setting that you choose before training starts. The computer does not learn it. Example: the learning rate.',
  },
  slope: {
    term: 'Slope',
    meaning: 'How steep a line is. It tells how much y changes when x grows by 1.',
  },
  intercept: {
    term: 'Intercept',
    meaning: 'The value of y when x is 0. It is where the line crosses the up-down axis.',
  },
  error: {
    term: 'Error',
    meaning: 'The gap between the prediction and the right answer for one example.',
  },
  loss: {
    term: 'Loss',
    meaning: 'One number that says how wrong the model is on all the examples together. Smaller is better.',
  },
  mse: {
    term: 'Mean squared error (MSE)',
    meaning: 'A kind of loss. Square every error, then take the average.',
  },
  gradient: {
    term: 'Gradient',
    meaning: 'The numbers that tell which way is uphill on the loss, and how steep it is.',
  },
  'gradient-descent': {
    term: 'Gradient descent',
    meaning: 'A way to find good parameters. Take many small steps downhill on the loss.',
  },
  'learning-rate': {
    term: 'Learning rate',
    meaning: 'How big each step of gradient descent is.',
  },
  step: {
    term: 'Step',
    meaning: 'One small change to the parameters during training.',
  },
  converge: {
    term: 'Converge',
    meaning: 'To settle down. Training has converged when more steps almost do not change the answer.',
  },
  outlier: {
    term: 'Outlier',
    meaning: 'A point that is very far from the other points.',
  },
  training: {
    term: 'Training',
    meaning: 'The work of finding good parameters by looking at examples.',
  },
  scaling: {
    term: 'Scaling',
    meaning: 'Changing the numbers so that every input has a similar size. It makes training easier.',
  },
  'blow-up': {
    term: 'Blow up',
    meaning: 'The numbers grow bigger and bigger at every step, until they are useless. It happens when the steps are too big.',
  },
  csv: {
    term: 'CSV file',
    meaning: 'A simple text file that holds a table. Each line is one row, and commas separate the columns. Spreadsheet programs can save one.',
  },
  optimizer: {
    term: 'Optimizer',
    meaning: 'A method that changes the parameters, step by step, to make the loss smaller. Gradient descent is the simplest one.',
  },
  'loss-surface': {
    term: 'Loss surface',
    meaning: 'A picture of the loss for every possible value of the parameters. It looks like a landscape with hills and valleys. The best parameters are at the lowest point.',
  },
  minimum: {
    term: 'Minimum',
    meaning: 'The lowest point. At a minimum the ground is flat, so the gradient is zero.',
  },
  'local-minimum': {
    term: 'Local minimum',
    meaning: 'A dip that is lower than the ground around it, but not the lowest point of the whole surface.',
  },
  'global-minimum': {
    term: 'Global minimum',
    meaning: 'The lowest point of the whole surface.',
  },
  derivative: {
    term: 'Derivative',
    meaning: 'The slope of a curve at one point. It tells how fast the value changes when the input grows a little.',
  },
  momentum: {
    term: 'Momentum',
    meaning: 'A way to make gradient descent faster. Each step keeps part of the speed of the steps before it, like a rolling ball.',
  },
  overshoot: {
    term: 'Overshoot',
    meaning: 'To go past the place you wanted to reach. A walk that overshoots runs through the lowest point and up the other side.',
  },
  adaptive: {
    term: 'Adaptive learning rate',
    meaning: 'A learning rate that the optimizer changes by itself, separately for each parameter, while it trains.',
  },
  'running-average': {
    term: 'Running average',
    meaning: 'An average that is updated at every step. New values count the most, and old values slowly fade away.',
  },
  'bias-correction': {
    term: 'Bias correction',
    meaning: 'A small repair in Adam. Its two averages start at zero, so at first they are too small. Dividing by a known number makes them the right size.',
  },
  schedule: {
    term: 'Learning rate schedule',
    meaning: 'A plan that changes the learning rate during training. Most schedules start with a big learning rate and make it smaller over time.',
  },
  stochastic: {
    term: 'Stochastic',
    meaning: 'A word that means "with randomness in it". Stochastic gradient descent picks its examples at random.',
  },
  batch: {
    term: 'Batch',
    meaning: 'The group of examples that is used to work out one gradient. A small group is called a mini-batch.',
  },
  epoch: {
    term: 'Epoch',
    meaning: 'One full pass over all the training examples.',
  },
  underfitting: {
    term: 'Underfitting',
    meaning: 'The model is too simple. It cannot follow the pattern in the data, so it is wrong even on the examples it learned from.',
  },
  overfitting: {
    term: 'Overfitting',
    meaning: 'The model is too flexible. It learns the training examples by heart, with their random noise, and is wrong on new examples.',
  },
  'training-data': {
    term: 'Training data',
    meaning: 'The examples that the model learns from.',
  },
  'test-data': {
    term: 'Test data',
    meaning: 'Examples that are kept away from the model while it learns. They are used afterwards to check how good the model is on new data.',
  },
  noise: {
    term: 'Noise',
    meaning: 'Random ups and downs in the data that do not belong to the real pattern. Measuring mistakes and luck are noise.',
  },
  generalize: {
    term: 'Generalize',
    meaning: 'To work well on new examples, not only on the examples used for learning.',
  },
  degree: {
    term: 'Degree',
    meaning: 'The highest power of x in a curve. Degree 1 is a straight line. Degree 2 has one bend. A higher degree can bend more often.',
  },
  'cross-validation': {
    term: 'Cross-validation',
    meaning: 'A way to test a model several times. The data is cut into groups. Each group takes one turn as the test data, while the model learns from the others.',
  },
  fold: {
    term: 'Fold',
    meaning: 'One of the groups that the data is cut into for cross-validation.',
  },
  metric: {
    term: 'Metric',
    meaning: 'A number that says how good a model is. Different metrics look at the mistakes in different ways.',
  },
  regression: {
    term: 'Regression',
    meaning: 'A task where the model predicts a number, such as a price or a score.',
  },
  classification: {
    term: 'Classification',
    meaning: 'A task where the model chooses a group, such as "spam" or "not spam".',
  },
  threshold: {
    term: 'Threshold',
    meaning: 'A cut-off value. A score at or above the threshold is treated as "yes", and a score below it as "no".',
  },
  'confusion-matrix': {
    term: 'Confusion matrix',
    meaning: 'A small table that counts the right and wrong answers of a classifier, separately for each real answer.',
  },
  accuracy: {
    term: 'Accuracy',
    meaning: 'The share of all answers that are right.',
  },
  precision: {
    term: 'Precision',
    meaning: 'Of all the examples the model called "yes", the share that really are "yes".',
  },
  recall: {
    term: 'Recall',
    meaning: 'Of all the examples that really are "yes", the share that the model found.',
  },
  'min-max-scaling': {
    term: 'Min-max scaling',
    meaning: 'A way of scaling. The smallest value of an input becomes 0, the largest becomes 1, and the others land in between.',
  },
  'standard-scaling': {
    term: 'Standard scaling',
    meaning: 'A way of scaling. After it, an input has an average of 0 and a spread of 1. It is also called standardization.',
  },
  'one-hot': {
    term: 'One-hot encoding',
    meaning: 'A way to turn words into numbers. Each different word gets its own column, which holds 1 for rows with that word and 0 for all others.',
  },
  encoding: {
    term: 'Encoding',
    meaning: 'Turning information that is not a number, such as the name of a city, into numbers that a model can use.',
  },
  'validation-data': {
    term: 'Validation data',
    meaning: 'Examples kept aside to compare different settings of a model. The test data is saved for the final check.',
  },
  'grid-search': {
    term: 'Grid search',
    meaning: 'A way to find good hyperparameters. Choose a few values for each one, and try every combination.',
  },
  'random-search': {
    term: 'Random search',
    meaning: 'A way to find good hyperparameters. Try a fixed number of combinations that are picked at random.',
  },
  ridge: {
    term: 'Ridge penalty',
    meaning: 'An extra cost for large weights. It keeps a flexible model smooth. A bigger ridge strength means a smoother, simpler curve.',
  },
  function: {
    term: 'Function',
    meaning: 'A rule that turns an input number into an output number. Example: "square the input". A function with one input can be drawn as a curve.',
  },
  tangent: {
    term: 'Tangent line',
    meaning: 'A straight line that touches a curve at one point and has the same slope as the curve there.',
  },
  'partial-derivative': {
    term: 'Partial derivative',
    meaning: 'The slope for one input of a function that has several inputs, while all the other inputs stay still.',
  },
  vector: {
    term: 'Vector',
    meaning: 'An ordered list of numbers. One example of the data, with all its inputs, is a vector. A vector with two numbers can be drawn as an arrow.',
  },
  matrix: {
    term: 'Matrix',
    meaning: 'A table of numbers with rows and columns. A whole dataset is a matrix: one row for each example, one column for each input.',
  },
  'dot-product': {
    term: 'Dot product',
    meaning: 'A way to multiply two vectors. Multiply the matching numbers, then add the results. The answer is one number.',
  },
  transpose: {
    term: 'Transpose',
    meaning: 'A matrix turned on its side: its rows become columns and its columns become rows.',
  },
  shape: {
    term: 'Shape',
    meaning: 'The size of a matrix: its number of rows and its number of columns. A matrix with 3 rows and 2 columns has the shape (3, 2).',
  },
  probability: {
    term: 'Probability',
    meaning: 'A number between 0 and 1 that says how likely something is. 0 means it never happens. 1 means it always happens. It is also called chance.',
  },
  distribution: {
    term: 'Distribution',
    meaning: 'A description of which values can come up, and how often each one does.',
  },
  mean: {
    term: 'Mean',
    meaning: 'The average: add all the values and divide by how many there are.',
  },
  'standard-deviation': {
    term: 'Standard deviation',
    meaning: 'A number that says how spread out the values are: the typical distance of a value from the mean. This site also calls it the spread.',
  },
  'normal-distribution': {
    term: 'Normal distribution',
    meaning: 'The bell curve. Most values are near the mean, and values far from the mean are rare. Many things in nature and in data follow it.',
  },
  'conditional-probability': {
    term: 'Conditional probability',
    meaning: 'The chance of something, when we already know that something else is true.',
  },
  independent: {
    term: 'Independent',
    meaning: 'Two things are independent when one of them tells nothing about the other. Two throws of a coin are independent.',
  },
  array: {
    term: 'Array',
    meaning: 'A row or a table of numbers that NumPy stores together, so that it can calculate with all of them at once.',
  },
  'element-wise': {
    term: 'Element-wise',
    meaning: 'An operation done separately at every position: the first number with the first, the second with the second, and so on.',
  },
  axis: {
    term: 'Axis',
    meaning: 'A direction of a table. Axis 0 runs down the rows. Axis 1 runs along the columns.',
  },
  seed: {
    term: 'Seed',
    meaning: 'A starting number for a random number maker. The same seed always gives the same "random" numbers, so results can be repeated.',
  },
  'machine-learning': {
    term: 'Machine learning',
    meaning: 'A way to make a computer do a task by showing it examples, so that it finds the rule by itself, instead of writing the rule by hand.',
  },
  example: {
    term: 'Example',
    meaning: 'One item of the data: one house, one email, one student. It has inputs, and often the right answer too.',
  },
  supervised: {
    term: 'Supervised learning',
    meaning: 'Learning from examples that come with the right answer. The model learns to give the answer for new inputs.',
  },
  unsupervised: {
    term: 'Unsupervised learning',
    meaning: 'Learning from examples that have no answers. The model looks for structure in the data, such as groups.',
  },
  clustering: {
    term: 'Clustering',
    meaning: 'A task where the model finds groups of similar examples by itself, without being told which groups exist.',
  },
  weight: {
    term: 'Weight',
    meaning: 'A number that a model multiplies an input by. A big weight means that this input matters a lot for the prediction. The weights are learned from the data.',
  },
  'neural-network': {
    term: 'Neural network',
    meaning: 'A model built from many small units that each do a simple calculation. Together they can learn very complicated patterns. A later section of this site explains them.',
  },
  'decision-tree': {
    term: 'Decision tree',
    meaning: 'A model that asks a chain of yes-or-no questions about the inputs, such as "is the age above 30?", and gives its answer at the end of the chain.',
  },
  'roc-curve': {
    term: 'ROC curve',
    meaning: 'A graph that shows, for every possible threshold, how many of the real "yes" cases a model finds against how many false alarms it gives.',
  },
  polynomial: {
    term: 'Polynomial',
    meaning: 'A sum of powers of x, each multiplied by its own number, such as 3 + 2x + 5x². Its graph is a smooth curve.',
  },
  coefficient: {
    term: 'Coefficient',
    meaning: 'A number that something is multiplied by. In 5x², the coefficient is 5. The weights of a model are coefficients.',
  },
  'least-squares': {
    term: 'Least squares',
    meaning: 'The exact method that finds the weights with the smallest sum of squared errors in one calculation, without taking many small steps.',
  },
  extrapolation: {
    term: 'Extrapolation',
    meaning: 'Predicting for an input that lies outside the range of the data the model learned from. Such predictions are much less reliable.',
  },
  penalty: {
    term: 'Penalty',
    meaning: 'An extra cost that is added to the loss. Here it grows with the size of the weights, so the model prefers small weights.',
  },
  regularization: {
    term: 'Regularization',
    meaning: 'Any way of holding a model back so that it does not overfit. The most common way is a penalty on big weights.',
  },
  lasso: {
    term: 'Lasso',
    meaning: 'Linear regression with a penalty on the sizes of the weights. It makes weights smaller and sets some of them to exactly 0.',
  },
  'elastic-net': {
    term: 'Elastic net',
    meaning: 'Linear regression with a mix of the ridge penalty and the lasso penalty.',
  },
  sigmoid: {
    term: 'Sigmoid',
    meaning: 'A function that squeezes any number into the range 0 to 1. Its graph has the shape of an S. Very negative numbers become almost 0, and large numbers almost 1.',
  },
  'log-loss': {
    term: 'Log loss',
    meaning: 'The loss for models that predict a chance. It is small when the right answers get a high chance, and very large when the model is sure and wrong.',
  },
  'decision-boundary': {
    term: 'Decision boundary',
    meaning: 'The border between the areas where a model chooses one group and where it chooses another.',
  },
  softmax: {
    term: 'Softmax',
    meaning: 'A function that turns one score for each group into chances that add up to 1. The group with the highest score gets the highest chance.',
  },
  'cross-entropy': {
    term: 'Cross-entropy',
    meaning: 'The loss for models that give a chance to each of several groups. It is minus the logarithm of the chance given to the right group, averaged over all examples.',
  },
  distance: {
    term: 'Distance',
    meaning: 'A number that says how far apart two examples are. A small distance means that the two examples are similar.',
  },
  neighbour: {
    term: 'Nearest neighbours',
    meaning: 'The stored examples with the smallest distance to a new example.',
  },
  prior: {
    term: 'Prior',
    meaning: 'The chance of a group before any input of the example has been looked at. Usually it is the share of the group in the training data.',
  },
  'bayes-rule': {
    term: "Bayes' rule",
    meaning: 'A rule that turns "how likely is this input in each group" into "how likely is each group, given this input".',
  },
  'laplace-smoothing': {
    term: 'Laplace smoothing',
    meaning: 'Adding a small number, usually 1, to every count, so that something that was never seen does not get a chance of exactly 0.',
  },
  margin: {
    term: 'Margin',
    meaning: 'The width of the empty street that a support vector machine leaves between two groups. A wide margin is a safer border.',
  },
  'support-vector': {
    term: 'Support vector',
    meaning: 'A training point on the edge of the margin, inside it, or on the wrong side. Only these points decide where the border of a support vector machine lies.',
  },
  kernel: {
    term: 'Kernel',
    meaning: 'A function that measures how similar two points are. With a kernel, a support vector machine can draw curved borders.',
  },
  'hinge-loss': {
    term: 'Hinge loss',
    meaning: 'The cost used by support vector machines. A point on its own side and outside the margin costs nothing. Other points cost more the further they are on the wrong side.',
  },
  node: {
    term: 'Node',
    meaning: 'One box of a decision tree: either a question about one input, or a final answer.',
  },
  leaf: {
    term: 'Leaf',
    meaning: 'A node at the end of a decision tree. It holds a final answer and asks no further question.',
  },
  'tree-depth': {
    term: 'Depth (of a tree)',
    meaning: 'The largest number of questions that a decision tree asks in a row before it answers.',
  },
  impurity: {
    term: 'Impurity',
    meaning: 'A number that says how mixed a set of points is. It is 0 when all the points belong to one group.',
  },
  entropy: {
    term: 'Entropy',
    meaning: 'One way to measure how mixed a set of points is. It is 0 for one group only, and 1 for two groups that are half and half.',
  },
  variance: {
    term: 'Variance',
    meaning: 'The average squared distance of some numbers from their mean. It is the square of the standard deviation.',
  },
  ensemble: {
    term: 'Ensemble',
    meaning: 'A model that is made of many models. Their answers are put together, for example by a vote or an average.',
  },
  bootstrap: {
    term: 'Bootstrap sample',
    meaning: 'A random sample of the data that is as big as the data itself, where a point can be drawn more than once. About 63% of the different points end up in it.',
  },
  bagging: {
    term: 'Bagging',
    meaning: 'Training many models, each on its own bootstrap sample, and putting their answers together by a vote or an average.',
  },
  'random-forest': {
    term: 'Random forest',
    meaning: 'Bagging of decision trees, where each question of a tree may only look at a few randomly chosen inputs.',
  },
  'out-of-bag': {
    term: 'Out-of-bag score',
    meaning: 'A test score for bagging. Every point is judged only by the models that did not have it in their sample.',
  },
  boosting: {
    term: 'Boosting',
    meaning: 'Building many simple models one after the other, where each new model is made to repair the mistakes of the ones before it. Their answers are added up.',
  },
  'weak-learner': {
    term: 'Weak learner',
    meaning: 'A very simple model that is only a little better than guessing. Boosting puts many of them together into a strong model.',
  },
  stump: {
    term: 'Stump',
    meaning: 'A decision tree that asks only one question. It cuts the data into two parts.',
  },
  residual: {
    term: 'Residual',
    meaning: 'The real answer minus the prediction, for one example. It says how much is still missing, and in which direction.',
  },
  'gradient-boosting': {
    term: 'Gradient boosting',
    meaning: 'Boosting where each new small tree learns the errors (residuals) that the model so far still makes, and a share of it is added to the model.',
  },
  'early-stopping': {
    term: 'Early stopping',
    meaning: 'Stopping the training when the loss on data that was kept aside has not improved for some rounds.',
  },
  gain: {
    term: 'Gain',
    meaning: 'A number that says how much a question of a tree helps. The tree asks the question with the biggest gain.',
  },
  bin: {
    term: 'Bin',
    meaning: 'One of a few ranges that the values of an input are sorted into, like the bars of a histogram. Boosting libraries try questions only at the borders between bins, which is fast.',
  },
  cluster: {
    term: 'Cluster',
    meaning: 'A group of examples that are similar to each other, found without labels.',
  },
  centroid: {
    term: 'Centroid',
    meaning: 'The centre of a cluster: the mean of the points in it.',
  },
  inertia: {
    term: 'Inertia',
    meaning: 'The sum of the squared distances from every point to the centre of its cluster. Smaller means tighter clusters.',
  },
  'k-means-plus-plus': {
    term: 'K-means++',
    meaning: 'A careful way to choose the first centres of k-means: each new centre is likely to be far from the centres chosen so far.',
  },
  silhouette: {
    term: 'Silhouette score',
    meaning: 'A number between -1 and 1 that says how well the points sit in their clusters: close to their own cluster and far from the next one. Higher is better.',
  },
  dendrogram: {
    term: 'Dendrogram',
    meaning: 'A tree picture of hierarchical clustering. Every bracket joins two clusters, and its height is the distance between them.',
  },
  linkage: {
    term: 'Linkage',
    meaning: 'The rule for the distance between two clusters, for example the distance of their two closest points (single) or of their two farthest points (complete).',
  },
  'core-point': {
    term: 'Core point',
    meaning: 'In DBSCAN: a point with at least the needed number of points within its radius. Clusters are built from core points.',
  },
  'border-point': {
    term: 'Border point',
    meaning: 'In DBSCAN: a point that is not a core point but lies within the radius of one. It joins that cluster, but does not pass the cluster on.',
  },
  'noise-point': {
    term: 'Noise (in clustering)',
    meaning: 'In DBSCAN: a point in a thin region, which belongs to no cluster.',
  },
  'gaussian-mixture': {
    term: 'Gaussian mixture',
    meaning: 'A model that describes data as a sum of bell-shaped hills. Each bell has a weight, a middle and a shape.',
  },
  responsibility: {
    term: 'Responsibility',
    meaning: 'The share of a point that belongs to one bell of a mixture. The shares of a point add up to 1.',
  },
  'em-algorithm': {
    term: 'EM algorithm',
    meaning: 'A way to fit a mixture by taking turns: share the points out between the bells (E step), then fit the bells to their shares (M step).',
  },
  covariance: {
    term: 'Covariance matrix',
    meaning: 'A small table of numbers for the shape of a cloud of points with several inputs: the variance (the spread, squared) of each input, and how much two inputs rise and fall together.',
  },
  likelihood: {
    term: 'Likelihood',
    meaning: 'A number that says how well a model fits the data: how likely the model makes the data that we really saw. Its logarithm is called the log-likelihood.',
  },
  'dimensionality-reduction': {
    term: 'Dimensionality reduction',
    meaning: 'Describing every example with fewer numbers than before, while losing as little as possible.',
  },
  'principal-component': {
    term: 'Principal component',
    meaning: 'One of the new directions that PCA finds. The first one is the direction in which the data spreads most; each next one is at a right angle to all the earlier ones.',
  },
  eigenvector: {
    term: 'Eigenvector',
    meaning: 'A direction that a table of numbers (a matrix) only stretches and does not turn. The factor of the stretch is called the eigenvalue.',
  },
  'explained-variance': {
    term: 'Explained variance ratio',
    meaning: 'The share of the total variance (the spread, squared) of the data that lies along one principal component.',
  },
  anomaly: {
    term: 'Anomaly',
    meaning: 'An example that does not fit the pattern of the other examples. Also called an outlier.',
  },
  'isolation-forest': {
    term: 'Isolation forest',
    meaning: 'A method that finds strange examples with many trees of random cuts. An example that is alone after only a few cuts gets a high score.',
  },
  'z-score': {
    term: 'Z-score',
    meaning: 'How many spreads (standard deviations) a value lies away from the mean: the value minus the mean, divided by the spread.',
  },
  't-sne': {
    term: 't-SNE',
    meaning: 'A method that draws data with many inputs as a flat picture in which neighbours stay neighbours. Distances between far-apart groups in the picture mean little.',
  },
  umap: {
    term: 'UMAP',
    meaning: 'A method with the same goal as t-SNE: a flat picture that keeps neighbours. It is faster on large data and can place new examples in a finished picture.',
  },
  perplexity: {
    term: 'Perplexity',
    meaning: 'A setting of t-SNE: about how many neighbours each point looks at.',
  },
  'neighbour-score': {
    term: 'Neighbour score (trustworthiness)',
    meaning: 'A number between 0 and 1 for a flat picture of data with many inputs. It asks whether the closest points of each point in the picture are also close to it in the data. 1 is perfect, and random places give about 0.5.',
  },
  'log-likelihood': {
    term: 'Log-likelihood',
    meaning: 'A number that says how well a model with chances fits the data: the logarithm of the chance (or height of the bells) that the model gives to each data point, as a mean over the points. Higher is better.',
  },
  bic: {
    term: 'BIC (Bayesian information criterion)',
    meaning: 'A score for choosing between models. It starts from the log-likelihood and adds a penalty for every number that the model has to learn. Lower is better.',
  },
  neuron: {
    term: 'Neuron',
    meaning: 'The small unit that neural networks are built from. It multiplies its inputs by weights, adds them up with a bias, and puts the sum through one function.',
  },
  perceptron: {
    term: 'Perceptron',
    meaning: 'A single neuron that answers 1 when its weighted sum is 0 or more, and 0 otherwise. It learns by changing its weights after every mistake.',
  },
  bias: {
    term: 'Bias (of a neuron)',
    meaning: 'A number that a neuron always adds to its weighted sum. It moves the border away from the point where all inputs are 0, like the intercept of a line.',
  },
  'hidden-layer': {
    term: 'Hidden layer',
    meaning: 'A layer of neurons between the inputs and the output of a network. Its outputs are not answers: they are the inputs of the next layer.',
  },
  'activation-function': {
    term: 'Activation function',
    meaning: 'The function that a neuron applies to its weighted sum before it sends the result on, for example ReLU, tanh or the sigmoid. Without it, a network of many layers could only draw a straight line.',
  },
  relu: {
    term: 'ReLU',
    meaning: 'An activation function: a negative sum becomes 0, and a positive sum stays as it is. The name is short for "rectified linear unit".',
  },
  tanh: {
    term: 'Tanh',
    meaning: 'An activation function with the shape of an S between −1 and 1. It is 0 for a sum of 0.',
  },
  pytorch: {
    term: 'PyTorch',
    meaning: 'A Python library for building and training neural networks. It works out the gradients by itself.',
  },
  backpropagation: {
    term: 'Backpropagation',
    meaning: 'The way to calculate the gradient of every weight of a network: the error at the output is passed back through the layers, one layer at a time.',
  },
  'chain-rule': {
    term: 'Chain rule',
    meaning: 'A rule for slopes: when one thing depends on a second and the second on a third, the effects are multiplied along the chain.',
  },
  'error-signal': {
    term: 'Error signal (delta)',
    meaning: 'A number for each neuron during backpropagation: how much the loss changes when the weighted sum of this neuron changes a little.',
  },
  'vanishing-gradient': {
    term: 'Vanishing gradient',
    meaning: 'A problem of deep networks: the error signal is multiplied by a small slope in every layer, so the early layers get almost no gradient and learn very slowly.',
  },
  'weight-decay': {
    term: 'Weight decay',
    meaning: 'A training trick: in every step each weight is also pulled a little towards 0. Big weights cost something, so the model stays smoother. It is the same idea as the penalty of ridge regression.',
  },
  dropout: {
    term: 'Dropout',
    meaning: 'A training trick for networks: in every training step a random part of the hidden neurons is switched off. For predictions all the neurons are used.',
  },
  'batch-normalization': {
    term: 'Batch normalization',
    meaning: 'A layer inside a network that scales the outputs of the layer before it to mean 0 and spread 1 for each mini-batch. Deep networks train faster with it.',
  },
  'data-augmentation': {
    term: 'Data augmentation',
    meaning: 'Making more training examples from the ones you have, by small changes that do not change the answer, such as turning or mirroring a picture.',
  },
  baseline: {
    term: 'Baseline',
    meaning: 'The score of the simplest possible guess, such as always giving the most common answer. A real model must beat it clearly.',
  },
  leakage: {
    term: 'Data leakage',
    meaning: 'An input that holds information about the answer which you would not have when the model is used. It makes the score look far better than it really is.',
  },
  pipeline: {
    term: 'Pipeline',
    meaning: 'A chain of steps, such as filling empty cells, scaling and a model, joined into one. Training it runs every step on the training rows only.',
  },
  'bias-variance': {
    term: 'Bias and variance (of a model)',
    meaning: 'Two ways a model can fail. High bias: the model is too simple, so it is wrong in the same way whatever training data it gets (underfitting). High variance: the model changes a lot when the training data changes (overfitting).',
  },
  'harmonic-mean': {
    term: 'Harmonic mean',
    meaning: 'A kind of average. Take 1 divided by each number, average these, and take 1 divided by the result. It stays small when one of the numbers is small.',
  },
  'warm-up': {
    term: 'Warm-up',
    meaning: 'The first few steps of training, in which the learning rate grows from very small to its full size.',
  },
  'soft-threshold': {
    term: 'Soft threshold',
    meaning: 'A rule that moves a number towards 0 by a fixed amount, and gives exactly 0 when the number is closer to 0 than that amount. Lasso uses it, which is why it can set weights to exactly 0.',
  },
  'kl-divergence': {
    term: 'Kullback–Leibler divergence',
    meaning: 'A number that measures how much one table of shares differs from another. It is 0 when the two tables are equal, and bigger when they differ more.',
  },
  population: {
    term: 'Population',
    meaning: 'The whole group you want to know about, for example all students of a school. You can rarely measure all of it.',
  },
  sample: {
    term: 'Sample',
    meaning: 'The part of a population that you really measure, for example 50 students of the school. It should be picked at random.',
  },
  variable: {
    term: 'Variable',
    meaning: 'One thing that is measured or recorded for every example: one column of a table, such as the height or the city.',
  },
  categorical: {
    term: 'Categorical variable',
    meaning: 'A variable whose values are groups, not amounts, such as a city or a T-shirt size.',
  },
  nominal: {
    term: 'Nominal variable',
    meaning: 'A categorical variable whose groups have no order, such as bus, bike and walk.',
  },
  ordinal: {
    term: 'Ordinal variable',
    meaning: 'A categorical variable whose groups have an order, such as small, medium and large.',
  },
  median: {
    term: 'Median',
    meaning: 'The middle value of a sorted list: half of the values lie below it and half above.',
  },
  mode: {
    term: 'Mode',
    meaning: 'The value that appears most often in a list.',
  },
  percentile: {
    term: 'Percentile',
    meaning: 'The value below which about a given share of the values lies. About 90% of the values lie below the 90th percentile.',
  },
  quartile: {
    term: 'Quartile',
    meaning: 'One of the three values that cut a sorted list into four parts of about the same size: Q1 (about 25% below it), the median and Q3 (about 75% below it).',
  },
  iqr: {
    term: 'Interquartile range (IQR)',
    meaning: 'The third quartile minus the first: the width of the middle half of the values.',
  },
  'box-plot': {
    term: 'Box plot',
    meaning: 'A picture of a list of numbers: a box from the first to the third quartile, a line at the median, and lines out to the furthest values that are not outliers.',
  },
  skewness: {
    term: 'Skewness',
    meaning: 'A number that says whether a list has a long tail on one side. Above 0: usually a long tail to the right. Below 0: to the left.',
  },
  kurtosis: {
    term: 'Kurtosis',
    meaning: 'A number that says how heavy the tails of a list are: how often values far from the mean appear.',
  },
  'covariance-pair': {
    term: 'Covariance',
    meaning: 'A number that says whether two lists rise and fall together: above 0 when they rise together, below 0 when one falls as the other rises.',
  },
  correlation: {
    term: 'Correlation',
    meaning: 'The covariance put on a scale from −1 to 1. Near 1 or −1: the points lie close to a straight line. Near 0: no straight-line link.',
  },
  eda: {
    term: 'Exploratory data analysis (EDA)',
    meaning: 'The first look at new data before any model: its size, missing values, summaries, pictures and links between columns.',
  },
  pandas: {
    term: 'pandas',
    meaning: 'A Python library for tables of data: reading, cleaning, summing up and grouping them.',
  },
  dataframe: {
    term: 'DataFrame',
    meaning: 'A table in pandas: one row for each example and one named column for each variable.',
  },
  histogram: {
    term: 'Histogram',
    meaning: 'A bar chart of a list of numbers. The number line is cut into bins of the same width, and each bar shows how many values fall into its bin.',
  },
  'random-variable': {
    term: 'Random variable',
    meaning: 'A number whose value is decided by chance, such as the score on a thrown die or tomorrow’s wait for a bus.',
  },
  'discrete-random-variable': {
    term: 'Discrete random variable',
    meaning: 'A random variable whose possible values can be listed one by one, usually whole numbers you count.',
  },
  'continuous-random-variable': {
    term: 'Continuous random variable',
    meaning: 'A random variable that can take any number inside a range, such as a waiting time or a height.',
  },
  pmf: {
    term: 'Probability mass function (PMF)',
    meaning: 'A rule p(x) that gives the chance of each separate value x of a discrete random variable. Its bars add up to 1.',
  },
  pdf: {
    term: 'Probability density function (PDF)',
    meaning: 'A curve f(x) for a continuous random variable. The chance of landing between two bounds is the area under the curve between them.',
  },
  cdf: {
    term: 'Cumulative distribution function (CDF)',
    meaning: 'A rule F(x) that gives the chance that a random variable X is at most x: P(X ≤ x).',
  },
  'expected-value': {
    term: 'Expected value',
    meaning: 'The long-run average of a random variable, written E[X]: each value multiplied by its chance, added together.',
  },
  'joint-distribution': {
    term: 'Joint distribution',
    meaning: 'The chances of every pair of values of two random variables together, written p(x, y).',
  },
  'marginal-distribution': {
    term: 'Marginal distribution',
    meaning: 'The distribution of one random variable alone, found by adding across the rows or down the columns of a joint table.',
  },
  'conditional-distribution': {
    term: 'Conditional distribution',
    meaning: 'The chances for one random variable when the value of another variable is already known: one row or column divided by its total.',
  },
  'conditional-expectation': {
    term: 'Conditional expectation',
    meaning: 'The expected value of one variable when the value of another variable is already known, written E[Y | X = x].',
  },
  integral: {
    term: 'Integral',
    meaning: 'The area under a curve between two bounds, written with the sign ∫.',
  },
  factorial: {
    term: 'Factorial',
    meaning: 'The product of all whole numbers from 1 up to n, written n!. By rule, 0! equals 1.',
  },
  permutation: {
    term: 'Permutation (arrangement)',
    meaning: 'A choice of k items from n where the order matters. Counted by n! / (n − k)!.',
  },
  combination: {
    term: 'Combination',
    meaning: 'A choice of k items from n where the order does not matter. Counted by n choose k = n! / (k! (n − k)!).',
  },
  'bernoulli-distribution': {
    term: 'Bernoulli distribution',
    meaning: 'The distribution of one yes-or-no trial with chance p of success (1) and 1 − p of failure (0).',
  },
  'binomial-distribution': {
    term: 'Binomial distribution',
    meaning: 'The distribution of the number of successes in n independent Bernoulli trials, each with the same chance p.',
  },
  'geometric-distribution': {
    term: 'Geometric distribution',
    meaning: 'The distribution of how many independent trials it takes to get the first success, when each trial has chance p.',
  },
  'poisson-distribution': {
    term: 'Poisson distribution',
    meaning: 'The distribution of how many independent events happen in a fixed window when they arrive at a steady average rate λ.',
  },
  'hypergeometric-distribution': {
    term: 'Hypergeometric distribution',
    meaning: 'The distribution of successes when drawing without putting items back, so the chance changes after each draw.',
  },
  'uniform-distribution': {
    term: 'Uniform distribution',
    meaning: 'A distribution where every value inside an interval [a, b] has the same flat density height 1 / (b − a).',
  },
  'exponential-distribution': {
    term: 'Exponential distribution',
    meaning: 'The distribution of the waiting time until the next Poisson event, when events arrive at a steady average rate λ.',
  },
  memoryless: {
    term: 'Memoryless property',
    meaning: 'Having already waited t minutes gives no clue about how much longer you still have to wait. Only the exponential (and geometric) have this property.',
  },
  'gamma-distribution': {
    term: 'Gamma distribution',
    meaning: 'A continuous distribution for positive skewed amounts, such as the total waiting time for α independent Poisson events.',
  },
  'beta-distribution': {
    term: 'Beta distribution',
    meaning: 'A continuous distribution defined on [0, 1], used to model an unknown chance or rate such as a click-through rate.',
  },
  'population-parameter': {
    term: 'Population parameter',
    meaning: 'A fixed number that describes the whole population, such as the true mean μ or spread σ.',
  },
  'sample-statistic': {
    term: 'Sample statistic',
    meaning: 'A number calculated from one sample, such as the sample mean x̄ or sample spread s. It changes from sample to sample.',
  },
  'sampling-distribution': {
    term: 'Sampling distribution',
    meaning: 'The distribution of a sample statistic (such as x̄) across many repeated samples of the same size n.',
  },
  'standard-error': {
    term: 'Standard error (SE)',
    meaning: 'The standard deviation of a sample statistic across repeated samples. For a sample mean, SE = σ / √n.',
  },
  'law-of-large-numbers': {
    term: 'Law of large numbers',
    meaning: 'As the sample size n grows, the sample mean x̄ gets closer and closer to the true population mean μ.',
  },
  'central-limit-theorem': {
    term: 'Central Limit Theorem (CLT)',
    meaning: 'For independent draws with finite spread σ, the distribution of sample averages looks more and more like a bell curve N(μ, σ / √n) as n grows, whatever shape the population has.',
  },
  'stratified-sample': {
    term: 'Stratified sample',
    meaning: 'A sample drawn separately inside each group (stratum) so every group keeps its share in the sample.',
  },
  'cluster-sample': {
    term: 'Cluster sample',
    meaning: 'A sample that picks whole groups (clusters) at random and measures every item inside the chosen groups.',
  },
  mle: {
    term: 'Maximum likelihood estimation (MLE)',
    meaning: 'Finding the parameter values that give the highest probability or density to the data we actually observed.',
  },
  'fisher-information': {
    term: 'Fisher information',
    meaning: 'How sharply curved the log-likelihood peak is at its top. Greater curvature means a narrower standard error and more certainty.',
  },
  'confidence-interval': {
    term: 'Confidence interval',
    meaning: 'An interval built from one sample using a recipe that traps the true unknown parameter in 95% (or another chosen share) of repeated samples.',
  },
  'margin-of-error': {
    term: 'Margin of error',
    meaning: 'The half-width around the sample estimate inside a confidence interval: critical value × standard error.',
  },
  'student-t': {
    term: "Student's t distribution",
    meaning: 'A bell-shaped distribution with heavier tails than the normal curve, used when the population spread σ is unknown and estimated from the sample.',
  },
  'degrees-of-freedom': {
    term: 'Degrees of freedom (df)',
    meaning: 'The number of independent pieces of information left to estimate variability (such as n − 1 for a sample spread, or n − 2 for a line).',
  },
  'null-hypothesis': {
    term: 'Null hypothesis (H₀)',
    meaning: 'The baseline "no difference" or "no effect" claim against which sample evidence is measured.',
  },
  'alternative-hypothesis': {
    term: 'Alternative hypothesis (H₁)',
    meaning: 'The claim of a real difference or non-zero effect that we adopt if the data make the null hypothesis unlikely.',
  },
  'p-value': {
    term: 'p-value',
    meaning: 'Assuming the null hypothesis is true, the chance of seeing a test statistic at least as extreme as the one observed.',
  },
  'significance-level': {
    term: 'Significance level (α)',
    meaning: 'The pre-chosen cutoff (often 0.05) below which a p-value leads to rejecting the null hypothesis.',
  },
  'type-i-error': {
    term: 'Type I error (false positive)',
    meaning: 'Rejecting the null hypothesis when it is actually true; its rate under H₀ equals α.',
  },
  'type-ii-error': {
    term: 'Type II error (false negative)',
    meaning: 'Failing to reject the null hypothesis when a real effect is present; its rate is called β.',
  },
  'statistical-power': {
    term: 'Statistical power (1 − β)',
    meaning: 'The probability that a test correctly detects a true effect of a given size instead of missing it.',
  },
  'effect-size': {
    term: 'Effect size',
    meaning: 'How large a difference or relationship actually is in practical or standardized units, independent of sample size.',
  },
  bonferroni: {
    term: 'Bonferroni correction',
    meaning: 'Dividing the significance threshold α by the number of simultaneous tests m to guard against any false positive across the family.',
  },
  fdr: {
    term: 'False discovery rate (FDR / Benjamini-Hochberg)',
    meaning: 'Controlling the expected fraction of rejected tests that are false positives rather than guarding against even a single mistake.',
  },
  'welch-t-test': {
    term: "Welch's t-test",
    meaning: 'A two-sample comparison of means that does not assume equal spreads across groups and adjusts the degrees of freedom automatically.',
  },
  'chi-square-test': {
    term: 'Chi-square test',
    meaning: 'A test on count tables comparing observed cell frequencies against what would be expected if categories were independent or matched reference shares.',
  },
  'mann-whitney': {
    term: 'Mann-Whitney U test',
    meaning: 'A rank-based test comparing whether values in one group tend to sit above values in another, resilient against outliers and skew.',
  },
  nonparametric: {
    term: 'Nonparametric test',
    meaning: 'A test based on ranks, signs, or resampling rather than assuming the data follow a bell curve.',
  },
  'f-test': {
    term: 'Overall F-test',
    meaning: 'Tests whether all slope terms in a regression model are jointly zero compared with predicting only the overall mean.',
  },
  'adjusted-r-squared': {
    term: 'Adjusted R²',
    meaning: 'R² penalized for the number of predictors in the model so adding useless columns cannot make fit score look artificially better.',
  },
  'prediction-interval': {
    term: 'Prediction interval',
    meaning: 'The wider band that covers where a single new observation will land, adding irreducible noise σ to uncertainty about the average line.',
  },
  'permutation-test': {
    term: 'Permutation test',
    meaning: 'A randomization test that builds the null distribution directly by shuffling group labels across observations.',
  },
  resampling: {
    term: 'Resampling',
    meaning: 'Estimating uncertainty or p-values by repeatedly drawing subsets (with replacement for bootstrap, or shuffling labels for permutation) from the observed sample.',
  },
  'markov-chain': {
    term: 'Markov chain',
    meaning: 'A step-by-step random process whose next state probabilities depend only on the current state, never on earlier history.',
  },
  'stationary-distribution': {
    term: 'Stationary distribution (π)',
    meaning: 'Long-run state shares of a Markov chain that stay unchanged after applying one more transition step: πP = π.',
  },
  'monte-carlo': {
    term: 'Monte Carlo method',
    meaning: 'Estimating an average, area, or probability by drawing many random samples and computing the observed fraction or mean.',
  },
  mcmc: {
    term: 'Markov chain Monte Carlo (MCMC)',
    meaning: 'A family of algorithms that walks randomly across parameter values so long-run visit frequencies match a target posterior distribution.',
  },
  posterior: {
    term: 'Posterior distribution',
    meaning: 'The updated probability belief over an unknown parameter after combining prior knowledge with observed data via Bayes rule.',
  },
  'credible-interval': {
    term: 'Credible interval',
    meaning: 'A Bayesian interval built directly from posterior quantiles inside which the unknown parameter lies with 95% (or chosen) posterior probability given the prior and data.',
  },
  'conjugate-prior': {
    term: 'Conjugate prior',
    meaning: 'A prior distribution whose formula combines with the likelihood to produce a posterior of the exact same distribution family (such as Beta with Binomial counts).',
  },
  'map-estimate': {
    term: 'MAP estimate (Maximum A Posteriori)',
    meaning: 'The parameter value sitting at the highest peak of the posterior distribution, blending prior and likelihood.',
  },
  'bayes-factor': {
    term: 'Bayes factor',
    meaning: 'The ratio of how well two competing hypotheses predict the observed data before locking onto a threshold.',
  },
  'law-of-total-probability': {
    term: 'Law of total probability',
    meaning: 'Computing an overall probability P(A) by weighting conditional probabilities P(A | Bᵢ) by the prior share P(Bᵢ) across non-overlapping cases.',
  },
  'ab-test': {
    term: 'A/B test',
    meaning: 'A controlled experiment that splits users randomly between a baseline (control) and a new change (treatment) to measure causal lift.',
  },
  randomization: {
    term: 'Randomization',
    meaning: 'Assigning subjects to treatment or control by chance so measured and unmeasured background differences balance out on average.',
  },
  mde: {
    term: 'Minimum detectable effect (MDE)',
    meaning: 'The smallest real improvement a planned experiment can catch reliably at target power (commonly 80%) and significance level α.',
  },
  confounding: {
    term: 'Confounding variable',
    meaning: 'A hidden outside factor influencing both which option users get and the outcome, creating false associations if groups are not randomized.',
  },
  'selection-bias': {
    term: 'Selection bias',
    meaning: 'Distorting an analysis by analyzing a non-representative subset of users (such as counting only survivors or self-selected volunteers).',
  },
  peeking: {
    term: 'Peeking (optional stopping)',
    meaning: 'Checking A/B test results repeatedly as data stream in and stopping early as soon as p falls below α, inflating false wins well past α.',
  },
  'sequential-testing': {
    term: 'Sequential testing',
    meaning: 'Pre-planned rules that adjust significance cutoffs across interim checks so teams can stop early for strong effects without breaking false-alarm guarantees.',
  },
  auc: {
    term: 'ROC AUC',
    meaning: 'Area under the ROC curve: the probability that a randomly picked positive example receives a higher model score than a randomly picked negative example.',
  },
  'brier-score': {
    term: 'Brier score',
    meaning: 'Mean squared error between predicted probabilities and actual 0/1 outcomes: lower means better probability accuracy and calibration.',
  },
  calibration: {
    term: 'Probability calibration',
    meaning: 'How closely predicted confidence matches real frequencies: among predictions near 80%, roughly 80% truly turn out positive.',
  },
  'class-imbalance': {
    term: 'Class imbalance',
    meaning: 'When one outcome (such as fraud or rare clicks) makes up a tiny share of rows, causing plain accuracy and precision to diverge sharply from balanced datasets.',
  },
  'mutual-information': {
    term: 'Mutual information',
    meaning: 'A non-negative score in bits measuring how much knowing X reduces uncertainty about Y, detecting linear as well as curved or multi-modal links.',
  },
  'max-entropy': {
    term: 'Maximum Entropy (MaxEnt)',
    meaning: 'The rule of picking the probability distribution with the largest entropy among all distributions matching known facts, adding zero unverified structure.',
  },
  stationarity: {
    term: 'Stationarity',
    meaning: 'When a time series keeps a constant average level, steady finite spread, and lag correlations that depend only on step separation rather than clock time.',
  },
  autocorrelation: {
    term: 'Autocorrelation (ACF)',
    meaning: 'The linear correlation between a time series and a lagged copy of itself shifted backward by k steps.',
  },
  'variational-inference': {
    term: 'Variational inference',
    meaning: 'A fast approximate Bayesian method that frames posterior estimation as optimizing a simpler distribution q(z) instead of running slow random walks.',
  },
  elbo: {
    term: 'ELBO (Evidence Lower Bound)',
    meaning: 'A tractable lower bound on log model evidence ln Z; pushing ELBO upward pulls the approximation q(z) closer to the true posterior by shrinking reverse KL(q || p).',
  },
  dataset: {
    term: 'Dataset',
    meaning: 'A collection of examples. Each example has inputs, and often the right answer too.',
  },
};
