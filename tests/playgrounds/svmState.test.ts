import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { fitSvm } from '../../src/ml/svm';
import {
  INITIAL,
  LIFT_INITIAL,
  LIFT_RANGE,
  LOG_C_RANGE,
  LOG_GAMMA_RANGE,
  POINT_CAP,
  computeModel,
  liftView,
  reduce,
  reduceLift,
  view,
  type Action,
  type State,
} from '../../src/playgrounds/svmState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const OVERLAP = CLASS_DATASETS.overlap.points;

describe('the support vector machine playground', () => {
  test('starts with a straight border (linear kernel, C = 1) on the two overlapping groups', () => {
    const v = view(INITIAL);
    expect(INITIAL).toMatchObject({ kernel: 'linear', logC: 0 });
    expect(v.C).toBe(1);
    expect(v.points).toHaveLength(OVERLAP.length);
    expect(v.supportCount).toBe(13);
    expect(v.accuracy!).toBeCloseTo(0.95, 9);
    expect(v.message).toBeNull();
  });

  test('the support vectors, and only they, carry a ring', () => {
    const v = view(INITIAL);
    const model = fitSvm(OVERLAP, 'linear', 1, 1)!;
    expect(v.points.flatMap((p, index) => (p.ring ? [index] : []))).toEqual(model.supportVectors);
  });

  test('a linear kernel shows the border and the two edges of the street; the street is as wide as the model says', () => {
    const v = view(INITIAL);
    const model = fitSvm(OVERLAP, 'linear', 1, 1)!;
    expect(v.boundary).not.toBeNull();
    expect(v.margins).toHaveLength(2);
    for (const end of v.boundary!) expect(model.decision(end)).toBeCloseTo(0, 6);
    for (const end of v.margins[0]!) expect(model.decision(end)).toBeCloseTo(1, 6);
    for (const end of v.margins[1]!) expect(model.decision(end)).toBeCloseTo(-1, 6);
    expect(v.margin!).toBeCloseTo(model.margin!, 12);
  });

  test('a small C gives a wide street with many support vectors; a large C a narrow one with few', () => {
    const loose = view(after({ type: 'setLogC', logC: -2 }));
    const strict = view(after({ type: 'setLogC', logC: 2 }));
    expect(loose.margin!).toBeGreaterThan(strict.margin!);
    expect(loose.supportCount).toBeGreaterThan(strict.supportCount);
  });

  test('the RBF kernel solves the ring; it has no straight lines to draw', () => {
    const linear = view(after({ type: 'data', action: { type: 'setDataset', dataset: 'circles' } }));
    const rbf = view(after({ type: 'data', action: { type: 'setDataset', dataset: 'circles' } }, { type: 'setKernel', kernel: 'rbf' }));
    expect(linear.accuracy!).toBeLessThan(0.7);
    expect(rbf.accuracy).toBe(1);
    expect(rbf.boundary).toBeNull();
    expect(rbf.margins).toEqual([null, null]);
    expect(rbf.margin).toBeNull();
    expect(new Set(rbf.regions!.values.flat())).toEqual(new Set([0, 1]));
  });

  test('a large gamma makes every point an island: all training points right, and almost every point a support vector', () => {
    const state = after({ type: 'data', action: { type: 'setDataset', dataset: 'moons' } }, { type: 'setKernel', kernel: 'rbf' }, { type: 'setLogGamma', logGamma: LOG_GAMMA_RANGE[1] }, { type: 'setLogC', logC: 2 });
    const v = view(state);
    expect(v.accuracy).toBe(1);
    expect(v.supportCount).toBeGreaterThan(40);
  });

  test('four corners with a straight border: the street is wider than the graph, so no width is shown and the page can say so', () => {
    const v = view(after({ type: 'data', action: { type: 'setDataset', dataset: 'xor' } }));
    expect(v.isTooWide).toBe(true);
    expect(v.margin).toBeNull();
    expect(view(INITIAL).isTooWide).toBe(false);
  });

  test('the settings stay inside their ranges', () => {
    expect(after({ type: 'setLogC', logC: 99 }).logC).toBe(LOG_C_RANGE[1]);
    expect(after({ type: 'setLogC', logC: -99 }).logC).toBe(LOG_C_RANGE[0]);
    expect(after({ type: 'setLogGamma', logGamma: 99 }).logGamma).toBe(LOG_GAMMA_RANGE[1]);
    expect(after({ type: 'setLogGamma', logGamma: NaN }).logGamma).toBe(INITIAL.logGamma);
    expect(reduce(after({ type: 'setKernel', kernel: 'rbf' }, { type: 'setLogC', logC: 1 }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('no more than 80 points: a click on a full graph is refused', () => {
    let state = INITIAL;
    for (let i = 0; i < 60; i++) state = reduce(state, { type: 'data', action: { type: 'addPoint', p: { x: 1 + (i % 9), y: 2 } } });
    expect(view(state).points).toHaveLength(POINT_CAP);
    expect(POINT_CAP).toBe(80);
  });

  test('at every corner of the settings, on every dataset, all numbers are finite and the regions hold only 0 and 1', () => {
    for (const dataset of ['overlap', 'blobs', 'moons', 'circles', 'xor'] as const) {
      for (const kernel of ['linear', 'rbf'] as const) {
        for (const logC of LOG_C_RANGE) {
          const v = view(after({ type: 'data', action: { type: 'setDataset', dataset } }, { type: 'setKernel', kernel }, { type: 'setLogC', logC }));
          expect([v.accuracy!, v.supportCount, v.margin ?? 0].every(Number.isFinite), `${dataset} ${kernel} ${logC}`).toBe(true);
          expect(v.regions!.values.flat().every((value) => value === 0 || value === 1)).toBe(true);
        }
      }
    }
  });

  test('with examples of one group only there is no model, and the page says what is missing', () => {
    const one = { points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 3, label: 0 }], names: ['a', 'b', 'c'] as [string, string, string], classNames: ['only'] };
    const v = view(after({ type: 'data', action: { type: 'setCsv', csv: one } }));
    expect(v.message?.text).toBe('The model needs examples of at least two groups.');
    expect(v.regions).toBeNull();
    expect(v.boundary).toBeNull();
    expect(v.accuracy).toBeNull();
    expect(v.supportCount).toBe(0);
  });

  test('a file with three groups: the second group against all the others, and the page says so', () => {
    const three = {
      points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 1, label: 0 }, { x: 8, y: 8, label: 1 }, { x: 9, y: 7, label: 1 }, { x: 1, y: 9, label: 2 }, { x: 2, y: 8, label: 2 }],
      names: ['a', 'b', 'kind'] as [string, string, string],
      classNames: ['cat', 'dog', 'bird'],
    };
    const v = view(after({ type: 'data', action: { type: 'setCsv', csv: three } }));
    expect(v.message?.text).toContain('"dog"');
    expect(v.message?.text).toContain('3 groups');
  });
});

describe('the lifting picture: a ring becomes separable when a third number is added', () => {
  test('every point is lifted to its squared distance from the centre; the inner group ends up low and the ring high', () => {
    const v = liftView(LIFT_INITIAL);
    expect(v.points).toHaveLength(CLASS_DATASETS.circles.points.length);
    v.points.forEach((p) => expect(p.z).toBeCloseTo((p.x - v.centre.x) ** 2 + (p.y - v.centre.y) ** 2, 12));
    expect(v.innerTop).toBeLessThan(v.outerBottom);
  });

  test('a flat plane between the two groups sorts every point right; a plane below or above all of them does not', () => {
    const between = liftView(reduceLift(LIFT_INITIAL, { type: 'setHeight', height: (liftView(LIFT_INITIAL).innerTop + liftView(LIFT_INITIAL).outerBottom) / 2 }));
    expect(between.accuracy).toBe(1);
    expect(liftView(reduceLift(LIFT_INITIAL, { type: 'setHeight', height: LIFT_RANGE[0] })).accuracy).toBeLessThan(0.6);
    expect(liftView(reduceLift(LIFT_INITIAL, { type: 'setHeight', height: LIFT_RANGE[1] })).accuracy).toBeLessThan(0.6);
  });

  test('the plane is flat at the chosen height, the first view is not yet perfect, and the height stays in range', () => {
    const v = liftView(LIFT_INITIAL);
    expect(new Set(v.plane.z.flat())).toEqual(new Set([LIFT_INITIAL.height]));
    expect(v.accuracy).toBeLessThan(1);
    expect(reduceLift(LIFT_INITIAL, { type: 'setHeight', height: 999 }).height).toBe(LIFT_RANGE[1]);
    expect(reduceLift(LIFT_INITIAL, { type: 'setHeight', height: NaN })).toEqual(LIFT_INITIAL);
    expect(reduceLift(reduceLift(LIFT_INITIAL, { type: 'setHeight', height: 9 }), { type: 'reset' })).toEqual(LIFT_INITIAL);
  });

  test('the circle on the floor where the plane cuts the bowl has the radius of the square root of the height', () => {
    const v = liftView(reduceLift(LIFT_INITIAL, { type: 'setHeight', height: 4 }));
    expect(v.radius).toBeCloseTo(2, 12);
  });
});

describe('an uploaded file with inputs of very different sizes (age and salary)', () => {
  // two groups that a straight line separates easily: young with a low salary, older with a high salary
  const rows = Array.from({ length: 40 }, (_, i) => {
    const isOlder = i % 2 === 1;
    return { x: (isOlder ? 40 : 22) + (i % 7), y: (isOlder ? 58000 : 31000) + 900 * (i % 9), label: isOlder ? 1 : 0 };
  });
  const csv = { points: rows, names: ['age', 'salary', 'kind'] as [string, string, string], classNames: ['young', 'older'] };
  const state = (kernel: 'linear' | 'rbf') => after({ type: 'data', action: { type: 'setCsv', csv } }, { type: 'setKernel', kernel });

  test('the inputs are scaled before fitting, so the groups are separated and the page says that it scaled them', () => {
    for (const kernel of ['linear', 'rbf'] as const) {
      const v = view(state(kernel));
      expect(v.isScaled).toBe(true);
      expect(v.accuracy, kernel).toBe(1);
      expect(v.supportCount, kernel).toBeGreaterThanOrEqual(2);
      expect(v.message, kernel).toBeNull();
    }
    expect(view(INITIAL).isScaled).toBe(false);
  });

  test('the border of the straight model is drawn inside the graph, between the two groups', () => {
    const v = view(state('linear'));
    expect(v.boundary).not.toBeNull();
    for (const end of v.boundary!) {
      expect(end.x >= v.xDomain[0] && end.x <= v.xDomain[1]).toBe(true);
      expect(end.y >= v.yDomain[0] && end.y <= v.yDomain[1]).toBe(true);
    }
    expect(v.margin!).toBeGreaterThan(0);
    expect(v.margin!).toBeLessThan(10); // in scaled units, not in salary units
  });
});

describe('the fit is its own stage: computeModel, then view', () => {
  const states = [
    INITIAL,
    after({ type: 'setKernel', kernel: 'rbf' }, { type: 'setLogGamma', logGamma: 0.5 }),
    after({ type: 'data', action: { type: 'setDataset', dataset: 'circles' } }, { type: 'setLogC', logC: 2 }),
    after({ type: 'data', action: { type: 'addPoint', p: { x: 9, y: 1 } } }),
  ];

  test('view(state) is the same as view(state, computeModel(state))', () => {
    for (const state of states) expect(view(state, computeModel(state))).toEqual(view(state));
  });

  test('choosing the group of the next clicked point does not change the model, so the page does not need to fit again', () => {
    for (const state of states) {
      const other = reduce(state, { type: 'data', action: { type: 'setAddLabel', label: 1 } });
      expect(other.data.addLabel).not.toBe(state.data.addLabel);
      const [first, second] = [computeModel(state), computeModel(other)];
      expect(second).toEqual({ ...first, fitted: second.fitted && { ...first.fitted, decision: second.fitted.decision, predict: second.fitted.predict } });
      const probes = [{ x: 1, y: 2 }, { x: 5, y: 5 }, { x: 8.5, y: 0.5 }];
      expect(probes.map((p) => second.fitted?.decision(p))).toEqual(probes.map((p) => first.fitted?.decision(p)));
      expect(view(other, first)).toEqual(view(other));
    }
  });
});
