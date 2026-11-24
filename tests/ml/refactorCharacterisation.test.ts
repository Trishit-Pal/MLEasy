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
import { fitGaussianNB } from '../../src/ml/naiveBayes';
import { average, standardDeviation } from '../../src/ml/probability';
import { fitRegularized, polynomialTable } from '../../src/ml/regularized';
import { minMaxScale, standardScale, standardize, standardizeX } from '../../src/ml/scaling';
import { runSoftmax } from '../../src/ml/softmax';
import { twoInputProblem } from '../../src/ml/twoInputRegression';
import * as backprop from '../../src/playgrounds/backpropState';
import * as boosting from '../../src/playgrounds/boostingState';
import type { CsvClasses } from '../../src/playgrounds/classDataState';
import * as linearRegression from '../../src/playgrounds/linearRegressionState';
import * as logistic from '../../src/playgrounds/logisticState';
import * as metrics from '../../src/playgrounds/metricsState';
import * as naiveBayes from '../../src/playgrounds/naiveBayesState';
import * as network from '../../src/playgrounds/networkState';
import * as project from '../../src/playgrounds/projectState';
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
      surface: boosting.surfaceView(boosting.SURFACE_INITIAL),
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
      regressionView: metrics.regressionView(metrics.REGRESSION_INITIAL),
      classification: [0.3, 0.5, 0.7].map((threshold) => metrics.classificationView(threshold)),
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
