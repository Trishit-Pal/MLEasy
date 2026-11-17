import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/linear-regression.json';
import { fitExact, type Point } from '../../src/ml/linearRegression';
import { INITIAL, MAX_POINTS, reduce, view, type Action, type State } from '../../src/playgrounds/linearRegressionState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}

const BLOW_UP = 'The steps got too big and the model blew up. Try a smaller learning rate.';

/** x between 1000 and 5000, like prices or salaries in an uploaded file */
const BIG_X: Point[] = Array.from({ length: 11 }, (_, i) => {
  const x = 1000 + i * 400;
  return { x, y: 3 * x + 7 + (i % 2 === 0 ? 5 : -5) };
});
const pickCsv: Action = {
  type: 'pickSource',
  source: { kind: 'csv', xName: 'price', yName: 'sales', notice: '' },
  csvPoints: BIG_X,
};

describe('first view of the playground', () => {
  const v = view(INITIAL);

  test('shows the 30 study-hours points and no message', () => {
    expect(v.points).toHaveLength(30);
    expect(v.points.every((p) => p.kind === 'data')).toBe(true);
    expect(v.message).toBeNull();
  });

  test('has trained for 200 steps and shows the last step', () => {
    expect(v.run?.history).toHaveLength(201);
    expect(v.lastStep).toBe(200);
    expect(v.stepIndex).toBe(200);
  });

  test('the best line is the scikit-learn line', () => {
    expect(v.best?.w).toBeCloseTo(fixture.exact.w, 9);
    expect(v.best?.b).toBeCloseTo(fixture.exact.b, 9);
  });

  test('the 3D surface is a 41 by 41 grid of finite numbers', () => {
    expect(v.surface?.z).toHaveLength(41);
    expect(v.surface?.z.every((row) => row.length === 41 && row.every(Number.isFinite))).toBe(true);
    expect(v.surface?.w).toHaveLength(41);
    expect(v.surface?.b).toHaveLength(41);
  });

  test('the surface covers both the start (0, 0) and the best line', () => {
    const { w, b } = v.surface!;
    expect(w[0]).toBeLessThan(0);
    expect(w[40]).toBeGreaterThan(fixture.exact.w);
    expect(b[0]).toBeLessThan(0);
    expect(b[40]).toBeGreaterThan(fixture.exact.b);
  });

  test('the axes include the points and the starting line y = 0', () => {
    expect(INITIAL.yDomain[0]).toBeLessThan(0);
    for (const p of v.points) {
      expect(p.x).toBeGreaterThan(INITIAL.xDomain[0]);
      expect(p.x).toBeLessThan(INITIAL.xDomain[1]);
      expect(p.y).toBeLessThan(INITIAL.yDomain[1]);
    }
  });
});

describe('training settings', () => {
  test('changing the number of steps jumps to the new last step', () => {
    const state = after({ type: 'setSteps', v: 50 });
    expect(state.stepIndex).toBe(50);
    expect(view(state).run?.history).toHaveLength(51);
  });

  test('a learning rate that is too big gives the blow-up warning and only finite numbers', () => {
    const v = view(after({ type: 'setLearningRate', v: 0.15 }));
    expect(v.run?.diverged).toBe(true);
    expect(v.message).toEqual({ tone: 'warning', text: BLOW_UP });
    expect(Number.isFinite(v.current!.w)).toBe(true);
    expect(Number.isFinite(v.current!.b)).toBe(true);
    expect(Number.isFinite(v.loss!)).toBe(true);
    expect(v.stepIndex).toBe(v.lastStep);
    expect(v.surface!.path.z.every(Number.isFinite)).toBe(true);
  });

  test('stepping back shows an earlier line with a bigger loss', () => {
    const end = view(INITIAL);
    const early = view(after({ type: 'setStepIndex', i: 3 }));
    expect(early.stepIndex).toBe(3);
    expect(early.loss!).toBeGreaterThan(end.loss!);
  });

  test('the step cannot go below 0 or past the last step', () => {
    expect(view(after({ type: 'setStepIndex', i: -5 })).stepIndex).toBe(0);
    expect(view(after({ type: 'setStepIndex', i: 9999 })).stepIndex).toBe(200);
  });
});

describe('points', () => {
  test('moving a point changes the fitted line', () => {
    const before = view(INITIAL).best!;
    const moved = view(after({ type: 'movePoint', index: 0, p: { x: 1, y: 60 } })).best!;
    expect(moved.w).not.toBeCloseTo(before.w, 3);
  });

  test('an added point is marked as added and can be moved', () => {
    const state = after({ type: 'addPoint', p: { x: 2, y: 50 } }, { type: 'movePoint', index: 30, p: { x: 3, y: 40 } });
    const v = view(state);
    expect(v.points).toHaveLength(31);
    expect(v.points[30]).toEqual({ x: 3, y: 40, kind: 'added' });
  });

  test('the graph stops taking new points at the limit and says so (Review Focus 3)', () => {
    let state = INITIAL;
    for (let i = 0; i < MAX_POINTS; i++) state = reduce(state, { type: 'addPoint', p: { x: 1 + i / 100, y: 20 } });
    state = reduce(state, { type: 'addPoint', p: { x: 2, y: 2 } });
    const v = view(state);
    expect(v.points).toHaveLength(MAX_POINTS);
    expect(v.message?.text).toBe('The graph is full, so no more points can be added. Press Reset to start again.');
  });

  test('reset brings back the first state exactly', () => {
    const changed = after(
      { type: 'addPoint', p: { x: 2, y: 50 } },
      { type: 'setLearningRate', v: 0.01 },
      { type: 'toggle', key: 'showErrors' },
      { type: 'pickSource', source: { kind: 'generated', id: 'curve' } },
    );
    expect(reduce(changed, { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('made-up datasets', () => {
  test('picking one uses the slider values for points and noise', () => {
    const state = after({ type: 'pickSource', source: { kind: 'generated', id: 'line' } }, { type: 'setN', n: 12 });
    expect(view(state).points).toHaveLength(12);
  });

  test('"new random data" changes the points', () => {
    const picked = after({ type: 'pickSource', source: { kind: 'generated', id: 'line' } });
    const again = reduce(picked, { type: 'newRandomData' });
    expect(again.basePoints).not.toEqual(picked.basePoints);
    expect(again.basePoints).toHaveLength(picked.basePoints.length);
  });

  test('the points and noise sliders do nothing for the fixed dataset', () => {
    expect(after({ type: 'setN', n: 12 }).basePoints).toEqual(INITIAL.basePoints);
    expect(after({ type: 'setNoise', noise: 15 }).basePoints).toEqual(INITIAL.basePoints);
  });

  test('changing the data removes points the learner added', () => {
    const state = after({ type: 'addPoint', p: { x: 2, y: 50 } }, { type: 'pickSource', source: { kind: 'generated', id: 'outlier' } });
    expect(state.addedPoints).toHaveLength(0);
  });
});

describe('data a line cannot be fitted to', () => {
  const empty = after({ type: 'pickSource', source: { kind: 'generated', id: 'line' } }, { type: 'setN', n: 0 });

  test('no points', () => {
    const v = view(empty);
    expect(v.message?.text).toBe('There are no points yet. Click on the graph to add some.');
    expect(v.run).toBeNull();
    expect(v.current).toBeNull();
    expect(v.best).toBeNull();
    expect(v.surface).toBeNull();
    expect(v.loss).toBeNull();
  });

  test('one point', () => {
    const v = view(reduce(empty, { type: 'addPoint', p: { x: 2, y: 3 } }));
    expect(v.message?.text).toBe('One point is not enough. Many different lines pass through one point. Add another.');
    expect(v.current).toBeNull();
  });

  test('all points above each other', () => {
    const state = [{ x: 2, y: 3 }, { x: 2, y: 9 }].reduce((s, p) => reduce(s, { type: 'addPoint', p }), empty);
    const v = view(state);
    expect(v.message?.text).toBe(
      'All the points have the same x value, so a line cannot tell how y changes with x. Move a point left or right.',
    );
    expect(v.current).toBeNull();
  });
});

describe('uploaded data with very large numbers (Review Focus 1)', () => {
  test('scaling is switched on when a file is loaded', () => {
    expect(after(pickCsv).scaleInputs).toBe(true);
    expect(after(pickCsv, { type: 'pickSource', source: { kind: 'hours-score' } }).scaleInputs).toBe(false);
  });

  test('without scaling the model blows up, and nothing drawn is infinite', () => {
    const v = view(after(pickCsv, { type: 'toggle', key: 'scaleInputs' }));
    expect(v.run?.diverged).toBe(true);
    expect(v.message).toEqual({ tone: 'warning', text: BLOW_UP });
    expect(Number.isFinite(v.current!.w)).toBe(true);
    expect(Number.isFinite(v.current!.b)).toBe(true);
    expect(Number.isFinite(v.loss!)).toBe(true);
    expect(v.surface!.z.every((row) => row.every(Number.isFinite))).toBe(true);
  });

  test('with scaling the same data trains fine and the line is given in the real units', () => {
    const v = view(after(pickCsv));
    const exact = fitExact(BIG_X)!;
    expect(v.run?.diverged).toBe(false);
    expect(v.message).toBeNull();
    expect(Math.abs(v.current!.w - exact.w)).toBeLessThan(1e-2);
    expect(Math.abs(v.current!.b - exact.b)).toBeLessThan(1e-2);
    expect(v.best!.w).toBeCloseTo(exact.w, 6);
    expect(v.spaceNote).toBe('The 3D graph and the loss number use the scaled data.');
  });

  test('there is no note about scaled data when scaling is off', () => {
    expect(view(INITIAL).spaceNote).toBeNull();
  });

  test('the axes are named after the chosen columns', () => {
    const state = after(pickCsv);
    expect(state.xLabel).toBe('price');
    expect(state.yLabel).toBe('sales');
  });

  test('scaling data that has no spread falls back to no scaling instead of failing', () => {
    const flat: Action = {
      type: 'pickSource',
      source: { kind: 'csv', xName: 'a', yName: 'b', notice: '' },
      csvPoints: [{ x: 1, y: 4 }, { x: 2, y: 4 }, { x: 3, y: 4 }],
    };
    const v = view(after(flat));
    expect(v.best!.w).toBeCloseTo(0, 9); // the best line through flat data is flat
    expect(Number.isFinite(v.current!.w)).toBe(true);
    expect(v.spaceNote).toBeNull();
  });
});
