// Characterisation of the numbers that the shared helpers of src/ml/stats.ts, the shared sigmoid and
// standardizeInputs replaced (refactor of 2026-11-24). Every result is written with every digit to a file in
// tests/fixtures/refactor/ that was recorded before the change; the code must still give exactly the same numbers,
// because lessons quote them and a small change grows over hundreds of training steps.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS, type ClassDatasetId } from '../../src/ml/classData';
import { extractClasses, parseCsv } from '../../src/ml/csv';
import { HOURS_SCORE } from '../../src/ml/datasets';
import { runGradientBoosting } from '../../src/ml/gradientBoosting';
import { fitLogistic, runLogistic } from '../../src/ml/logistic';
import { mae, meanSquaredError, r2, rmse } from '../../src/ml/metrics';
import { createNetwork, logLossOf, type Activation } from '../../src/ml/mlp';
import { meanGradients } from '../../src/ml/mlpGradients';
import { trainNetwork, type TrainingOptions } from '../../src/ml/mlpTraining';
import { fitGaussianNB } from '../../src/ml/naiveBayes';
import { DEFAULT_HYPER, SCHEDULE_LABELS, runOptimizer, type OptimizerId, type ScheduleId } from '../../src/ml/optimizers';
import { average, standardDeviation } from '../../src/ml/probability';
import { fitRegularized, polynomialTable } from '../../src/ml/regularized';
import { minMaxScale, standardScale, standardize, standardizeX } from '../../src/ml/scaling';
import { runSoftmax } from '../../src/ml/softmax';
import { SURFACES, type SurfaceId } from '../../src/ml/surfaces';
import { fitSvm } from '../../src/ml/svm';
import { twoInputProblem } from '../../src/ml/twoInputRegression';
import * as anomaly from '../../src/playgrounds/anomalyState';
import * as backprop from '../../src/playgrounds/backpropState';
import * as boostedSurface from '../../src/playgrounds/boostedSurfaceState';
import * as boosting from '../../src/playgrounds/boostingState';
import type { CsvClasses } from '../../src/playgrounds/classDataState';
import * as classificationMetrics from '../../src/playgrounds/classificationMetricsState';
import * as gradient from '../../src/playgrounds/gradientState';
import * as linearRegression from '../../src/playgrounds/linearRegressionState';
import * as logistic from '../../src/playgrounds/logisticState';
import * as naiveBayes from '../../src/playgrounds/naiveBayesState';
import * as optimizer from '../../src/playgrounds/optimizerState';
import * as network from '../../src/playgrounds/networkState';
import * as project from '../../src/playgrounds/projectState';
import * as regressionMetrics from '../../src/playgrounds/regressionMetricsState';
import * as regularized from '../../src/playgrounds/regularizedState';
import * as scaling from '../../src/playgrounds/scalingState';
import * as sgd from '../../src/playgrounds/sgdState';
import * as softmax from '../../src/playgrounds/softmaxState';
import * as svm from '../../src/playgrounds/svmState';
import * as training from '../../src/playgrounds/trainingState';
import * as xgb from '../../src/playgrounds/xgbState';

/** JSON with every number written in full (JSON keeps all digits of a finite number); -0, NaN and the infinities are kept apart. */
const exact = (value: unknown) =>
  JSON.stringify(value, (_key, v: unknown) => {
    if (typeof v !== 'number') return v;
    if (Object.is(v, -0)) return '#-0';
    return Number.isFinite(v) ? v : `#${v}`;
  });

/**
 * The full results are megabytes long, so the file keeps, for every part, the length and the SHA-256 of its exact JSON.
 * One changed digit anywhere changes the fingerprint, and the diff names the part that changed.
 */
const recorded = (name: string, parts: Record<string, unknown>) => {
  const fingerprints = Object.fromEntries(
    Object.entries(parts).map(([key, value]) => {
      const text = exact(value);
      return [key, `${text.length} characters, sha256 ${createHash('sha256').update(text).digest('hex')}`];
    }),
  );
  return expect(`${JSON.stringify(fingerprints, null, 2)}\n`).toMatchFileSnapshot(`../fixtures/refactor/${name}.json`);
};

const DATASETS = Object.keys(CLASS_DATASETS) as ClassDatasetId[];
const TWO_CLASS = DATASETS.filter((id) => CLASS_DATASETS[id].classes === 2);

// the file of the full-project lesson, read the way the upload box reads a file: inputs age and monthly fee, group "left"
const customerFile = (() => {
  const table = parseCsv(readFileSync('public/downloads/customers.csv', 'utf8'));
  if (!table.ok) throw new Error(table.message);
  const classes = extractClasses(table.value, 'age', 'monthly_fee', 'left');
  if (!classes.ok) throw new Error(classes.message);
  return classes.value;
})();
const customers = customerFile.points;
const csvOf = (count: number): CsvClasses => ({ points: customers.slice(0, count), names: ['age', 'monthly_fee', 'left'], classNames: customerFile.classNames });
const withCsv = <S extends { data: object }>(state: S, count: number): S => ({ ...state, data: { ...state.data, csv: csvOf(count) } });
const withDataset = <S extends { data: object }>(state: S, dataset: ClassDatasetId): S => ({ ...state, data: { ...state.data, dataset } });
// an input that never changes: its spread is 0
const FLAT_X = CLASS_DATASETS.overlap.points.map((p) => ({ ...p, x: 0.1 }));

describe('numbers that must stay the same, digit for digit, through the refactor of the shared helpers', () => {
  test('gradient boosting and XGBoost (the mean of the answers is the start)', async () => {
    const run = boosting.computeRun(boosting.INITIAL);
    await recorded('boosting', {
      run,
      view: boosting.view(boosting.INITIAL, run),
      surface: boostedSurface.view(boostedSurface.INITIAL),
      direct: runGradientBoosting(boosting.TRAIN_POINTS, boosting.TRAIN_POINTS.map((p) => p.y), { learningRate: 0.3, maxDepth: 3, trees: 20 }),
      xgb: xgb.view(xgb.INITIAL),
    });
  });

  test('logistic regression on every two-group dataset and on the customers file', async () => {
    const sets = [...TWO_CLASS.map((id) => CLASS_DATASETS[id].points), customers.slice(0, 200), FLAT_X];
    await recorded('logistic', {
      runs: sets.map((points) => runLogistic(points, 1, 300)),
      fits: sets.map((points) => fitLogistic(points)),
      view: logistic.view(logistic.INITIAL),
      csvView: logistic.view(withCsv(logistic.INITIAL, 200)),
    });
  });

  test('softmax regression on every dataset and on the customers file', async () => {
    const sets = [...DATASETS.map((id) => CLASS_DATASETS[id].points), customers.slice(0, 200), FLAT_X];
    await recorded('softmax', {
      runs: sets.map((points) => runSoftmax(points, 3, 1, 300)),
      view: softmax.view(softmax.INITIAL),
      csvView: softmax.view(withCsv(softmax.INITIAL, 200)),
    });
  });

  test('naive Bayes on every dataset', async () => {
    const models = DATASETS.map((id) => {
      const points = CLASS_DATASETS[id].points;
      const model = fitGaussianNB(points);
      return model && { ...model, predictions: points.map((p) => model.predict(p)) };
    });
    await recorded('naiveBayes', { models, view: naiveBayes.view(naiveBayes.INITIAL) });
  });

  test('ridge, lasso and elastic net', async () => {
    const penalties = ['none', 'ridge', 'lasso', 'elastic'] as const;
    const views = penalties.flatMap((penalty) => [-4, -2, 0, 3].map((logAlpha) => regularized.view({ ...regularized.INITIAL, penalty, logAlpha })));
    const table = polynomialTable(regularized.TRAIN.map((p) => p.x), 5);
    const direct = penalties.map((penalty) => fitRegularized(table, regularized.TRAIN.map((p) => p.y), penalty, 0.1, 0.5));
    await recorded('regularized', { views, direct });
  });

  test('scaling, the two-input loss surface, and the playgrounds that scale', async () => {
    const problem = twoInputProblem(scaling.AGE, scaling.SALARY, scaling.SPEND);
    const scaledX = standardizeX(HOURS_SCORE)!;
    const scaledBoth = standardize(HOURS_SCORE)!;
    await recorded('scaling', {
      columns: [scaling.AGE, scaling.SALARY, scaling.SPEND].map((column) => [standardScale(column), minMaxScale(column)]),
      standardizeX: { points: scaledX.points, line: scaledX.toOriginal({ w: 0.7, b: -0.3 }) },
      standardize: { points: scaledBoth.points, line: scaledBoth.toOriginal({ w: 0.7, b: -0.3 }) },
      problem: { ...problem, at: [{ x: 1, y: 2 }, { x: -0.5, y: 0.25 }].map((w) => [problem.f(w), problem.grad(w)]) },
      views: (['none', 'minmax', 'standard'] as const).map((mode) => scaling.view({ ...scaling.INITIAL, mode })),
      sgd: sgd.view(sgd.INITIAL),
      linearRegression: linearRegression.view(linearRegression.INITIAL),
    });
  });

  test('metrics and the average and spread of the probability lesson', async () => {
    const answers = HOURS_SCORE.map((p) => p.y);
    const guesses = HOURS_SCORE.map((p) => 5 * p.x + 20);
    await recorded('metrics', {
      regression: [mae(answers, guesses), meanSquaredError(answers, guesses), rmse(answers, guesses), r2(answers, guesses)],
      regressionView: regressionMetrics.view(regressionMetrics.INITIAL),
      classification: [0.3, 0.5, 0.7].map((threshold) => classificationMetrics.view(threshold)),
      project: [0.3, 0.5].map((threshold) => project.view({ ...project.INITIAL, threshold })),
      probability: [answers, HOURS_SCORE.map((p) => p.x), scaling.SALARY].map((values) => [average(values), standardDeviation(values)]),
    });
  });

  test('the neural network playgrounds (sigmoid output and scaled inputs)', async () => {
    const states = [
      network.INITIAL,
      { ...network.INITIAL, activation: 'sigmoid' as const },
      withDataset({ ...network.INITIAL, activation: 'relu' as const, layers: 2 }, 'circles'),
      withCsv({ ...network.INITIAL, steps: 300 }, 200),
    ];
    const runs = states.map((state) => network.computeRun(state));
    const trainingRun = training.computeRun(training.INITIAL);
    await recorded('network', {
      runs,
      views: states.map((state, i) => network.view(state, runs[i])),
      training: { run: trainingRun, view: training.view(training.INITIAL, trainingRun) },
      backprop: (['relu', 'sigmoid', 'tanh'] as const).map((activation) => backprop.view({ ...backprop.INITIAL, activation })),
    });
  });

  test('the support vector machine with an uploaded file (its inputs are scaled)', async () => {
    const kernels = ['linear', 'rbf'] as const;
    await recorded('svm', {
      builtIn: svm.view(svm.INITIAL),
      csv: kernels.map((kernel) => svm.view(withCsv({ ...svm.INITIAL, kernel }, 80))),
    });
  });
});

// Task 4 of the same refactor: the network module is split into three files, and long functions (the SVM solver,
// the optimizers, four playground views) are cut into named steps. These results were recorded before that change.
describe('numbers that must stay the same through the split of the network module and of the long functions', () => {
  const moonRows = CLASS_DATASETS.moons.points.map((p) => [(p.x - 5) / 3, (p.y - 5) / 3]);
  const moonLabels = CLASS_DATASETS.moons.points.map((p) => (p.label === 1 ? 1 : 0));

  test('training a network: weight decay, dropout, small batches, every activation, and a huge learning rate', async () => {
    const setups: { sizes: number[]; hidden: Activation; options: TrainingOptions }[] = [
      { sizes: [2, 4, 1], hidden: 'tanh', options: { learningRate: 1, steps: 200, seed: 1, weightDecay: 0.01 } },
      { sizes: [2, 6, 1], hidden: 'tanh', options: { learningRate: 0.5, steps: 200, seed: 2, dropout: 0.3 } },
      { sizes: [2, 5, 4, 1], hidden: 'relu', options: { learningRate: 0.5, steps: 200, seed: 3, dropout: 0.2, weightDecay: 0.02, batchSize: 16, keepEvery: 10 } },
      { sizes: [2, 4, 1], hidden: 'sigmoid', options: { learningRate: 2, steps: 150, seed: 4, batchSize: 8, keepEvery: 5, dropout: 0.5 } },
      { sizes: [2, 3, 3, 1], hidden: 'identity', options: { learningRate: 0.3, steps: 100, seed: 5, weightDecay: 0.05 } },
      { sizes: [2, 4, 1], hidden: 'step', options: { learningRate: 0.3, steps: 50, seed: 6 } },
      { sizes: [2, 8, 1], hidden: 'relu', options: { learningRate: 1e6, steps: 50, seed: 7, dropout: 0.1 } },
    ];
    const starts = setups.map(({ sizes, hidden, options }) => createNetwork(sizes, hidden, options.seed));
    await recorded('mlpTraining', {
      runs: setups.map(({ options }, i) => trainNetwork(starts[i], moonRows, moonLabels, options)),
      gradients: starts.map((start) => [0, 0.05].map((decay) => meanGradients(start, moonRows, moonLabels, decay))),
      losses: starts.map((start) => logLossOf(start, moonRows, moonLabels)),
      trainingViews: [
        { ...training.INITIAL, dropout: 0.3 },
        { ...training.INITIAL, weightDecay: 0.02, batchSize: 16 },
        { ...training.INITIAL, dropout: 0.5, weightDecay: 0.05, batchSize: 8, earlyStopping: true },
      ].map((state) => training.view(state, training.computeRun(state))),
    });
  });

  test('every optimizer on every surface, with every learning-rate schedule, also when the steps are too big', async () => {
    const ids: OptimizerId[] = ['gd', 'momentum', 'nesterov', 'adagrad', 'rmsprop', 'adam'];
    const schedules: ScheduleId[] = ['constant', 'step', 'exponential', 'cosine'];
    const runs = Object.values(SURFACES).flatMap((surface) =>
      ids.flatMap((id) =>
        schedules.flatMap((schedule) =>
          [0.05, 0.5, 3].map((learningRate) => runOptimizer(id, surface.grad, surface.f, surface.start, { ...DEFAULT_HYPER, learningRate }, 100, schedule)),
        ),
      ),
    );
    await recorded('optimizers', { runs });
  });

  test('the SVM solver with both kernels, several C and gamma, on every dataset', async () => {
    const probes = [0, 2.5, 5, 7.5, 10].flatMap((x) => [0, 2.5, 5, 7.5, 10].map((y) => ({ x, y })));
    const fits = DATASETS.flatMap((id) => {
      const points = CLASS_DATASETS[id].points;
      const linear = [0.01, 1, 100].map((C) => fitSvm(points, 'linear', C, 1));
      const rbf = [0.01, 1, 100].flatMap((C) => [0.01, 1, 10].map((gamma) => fitSvm(points, 'rbf', C, gamma)));
      return [...linear, ...rbf].map((model) => model && { ...model, decisions: [...points, ...probes].map((p) => [model.decision(p), model.predict(p)]) });
    });
    const oneGroup = fitSvm(CLASS_DATASETS.overlap.points.map((p) => ({ ...p, label: 1 })), 'linear', 1, 1);
    await recorded('svmFit', { fits, oneGroup });
  });

  test('the views of the backpropagation, network, anomaly and SVM playgrounds in many states', async () => {
    const backpropStates: backprop.State[] = [
      ...(['relu', 'sigmoid', 'tanh'] as const).flatMap((activation) =>
        [0, 1, 2, 3].flatMap((stage) => [0, 4, 8].map((checkIndex) => ({ ...backprop.INITIAL, activation, stage, checkIndex }))),
      ),
      { ...backprop.INITIAL, x: [0, 1] as [number, number], stage: 2 },
      { ...backprop.INITIAL, params: [-1, -1, -1, 0.5, 0.5, -1, 1, -2, 0.5], stage: 2 },
      { ...backprop.INITIAL, params: [1, -1, -2, 0.5, 0.5, -1, 1, -2, 0.5], checkIndex: 2 },
      { ...backprop.INITIAL, label: 0 as const, stage: 1 },
      { ...backprop.INITIAL, params: [5, -5, 5, 5, 5, -5, 5, -5, 5], learningRate: 1, stage: 3, activation: 'sigmoid' as const },
      { ...backprop.INITIAL, params: [5, 5, 5, 5, 5, 5, 5, 5, 5], x: [3, 3] as [number, number], label: 0 as const, stage: 1 },
      [1, 2, 3, 4, 5].reduce<backprop.State>((state) => backprop.reduce(state, { type: 'takeStep' }), { ...backprop.INITIAL, activation: 'tanh', stage: 3 }),
    ];

    const networkStates = [
      { ...network.INITIAL, stepIndex: 0 },
      { ...network.INITIAL, stepIndex: 37 },
      { ...network.INITIAL, activation: 'identity' as const },
      { ...network.INITIAL, activation: 'relu' as const, learningRate: 3, neurons: 2, seed: 4 },
      withDataset({ ...network.INITIAL, layers: 2, neurons: 8, steps: 400 }, 'xor'),
      withDataset(network.INITIAL, 'blobs'),
      { ...network.INITIAL, learningRate: 0.05, steps: 100 },
      { ...network.INITIAL, data: { ...network.INITIAL.data, added: [{ x: 1, y: 1, label: 2 }] } },
    ];

    const fewPoints = (points: { x: number; y: number }[]) => ({ ...anomaly.INITIAL.data, csv: { names: ['a', 'b'] as [string, string], points } });
    const anomalyStates = [
      ...(['spreads', 'isolation'] as const).flatMap((method) =>
        (['withOutliers', 'blobs', 'rings', 'stretched'] as const).flatMap((dataset) =>
          [0, 0.1, 0.3].map((share) => ({ ...anomaly.INITIAL, method, share, data: { ...anomaly.INITIAL.data, dataset } })),
        ),
      ),
      { ...anomaly.INITIAL, method: 'isolation' as const, probe: { x: 0.5, y: 9.5 }, treeIndex: 17, seed: 3 },
      { ...anomaly.INITIAL, method: 'isolation' as const, probe: { x: 5, y: 5 }, treeIndex: 99 },
      { ...anomaly.INITIAL, data: fewPoints([{ x: 1, y: 1 }, { x: 2, y: 2 }]) },
      { ...anomaly.INITIAL, data: fewPoints([{ x: 3, y: 3 }, { x: 3, y: 3 }, { x: 3, y: 3 }]) },
      { ...anomaly.INITIAL, method: 'isolation' as const, data: fewPoints([{ x: 3, y: 3 }, { x: 3, y: 3 }, { x: 3, y: 3 }]) },
      { ...anomaly.INITIAL, data: fewPoints([{ x: 1, y: 1 }, { x: 2, y: 2 }, { x: 3, y: 3 }, { x: 4, y: 4 }]) },
    ];

    const svmStates = [
      ...DATASETS.flatMap((dataset) => [
        ...[-2, 0, 2].map((logC) => withDataset({ ...svm.INITIAL, logC }, dataset)),
        ...[-2, 0, 1].map((logGamma) => withDataset({ ...svm.INITIAL, kernel: 'rbf' as const, logC: 1, logGamma }, dataset)),
      ]),
      { ...svm.INITIAL, data: { ...svm.INITIAL.data, added: [{ x: 9, y: 9, label: 0 }, { x: 1, y: 9, label: 1 }], moved: { 3: { x: 2, y: 2 } } } },
      { ...svm.INITIAL, data: { ...svm.INITIAL.data, csv: { ...csvOf(30), points: csvOf(30).points.map((p) => ({ ...p, label: 0 })) } } },
      withCsv({ ...svm.INITIAL, logC: 2 }, 40),
    ];

    await recorded('playgroundViews', {
      backprop: backpropStates.map((state) => backprop.view(state)),
      network: networkStates.map((state) => network.view(state)),
      anomaly: anomalyStates.map((state) => anomaly.view(state)),
      anomalyModels: anomalyStates.map((state) => anomaly.computeModel(state).scores),
      svm: svmStates.map((state) => svm.view(state)),
    });
  });

  test('the drawing data that the optimizer, gradient and project playgrounds build', async () => {
    const surfaceIds = Object.keys(SURFACES) as SurfaceId[];
    const optimizerStates = surfaceIds.flatMap((surface) =>
      (Object.keys(SCHEDULE_LABELS) as ScheduleId[]).flatMap((schedule) =>
        [0, 37, 9999].map((stepIndex) => ({
          ...optimizer.initialState({ optimizers: ['gd', 'momentum', 'adam'], surfaces: [surface], controls: [], defaults: { schedule, steps: 80 } }),
          stepIndex,
        })),
      ),
    );
    const starts = [...surfaceIds.map((id) => SURFACES[id].start), { x: 1.5, y: -0.5 }];
    await recorded('drawingData', {
      optimizerPictures: surfaceIds.map((surface) => optimizer.computePictures({ surface })),
      optimizerStartMarkers: starts.map((start) => optimizer.view({ ...optimizerStates[0], start }).startMarker),
      optimizerRatePaths: optimizerStates.map((state) => optimizer.view(state).ratePath),
      gradientPictures: surfaceIds.map((surface) => gradient.computePictures({ surface })),
      projectPlots: { models: project.MODEL_PLOT, leak: project.LEAK_PLOT, curves: project.CURVE_PATHS },
    });
  });
});
