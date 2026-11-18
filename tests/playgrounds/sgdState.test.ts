import { describe, expect, test } from 'vitest';
import { B_DOMAIN, INITIAL, METHODS, POINT_COUNT, W_DOMAIN, computeRuns, lossMap, reduce, view, type Action, type State } from '../../src/playgrounds/sgdState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRuns(state));

describe('first view', () => {
  const v = show(INITIAL);

  test('three walks: all the points, a mini-batch, and one point at a time', () => {
    expect(METHODS.map((m) => m.id)).toEqual(['all', 'mini', 'one']);
    expect(v.paths.map((p) => p.id)).toEqual(['all', 'mini', 'one']);
    expect(v.paths.every((p) => p.points.length === INITIAL.updates + 1)).toBe(true);
    expect(v.message).toBeNull();
  });

  test('every walk starts at slope 0 and intercept 0', () => {
    for (const path of v.paths) expect(path.points[0]).toEqual({ x: 0, y: 0 });
  });

  test('the table counts how many points each walk has looked at', () => {
    const seen = Object.fromEntries(v.rows.map((row) => [row.id, row.pointsSeen]));
    expect(seen).toEqual({ all: INITIAL.updates * POINT_COUNT, mini: INITIAL.updates * INITIAL.batchSize, one: INITIAL.updates });
  });

  test('the walk with all the points has the smoothest loss; one point at a time wobbles the most', () => {
    const rises = (id: string) => {
      const curve = v.lossCurves.find((c) => c.id === id)!.points;
      return curve.filter((p, i) => i > 0 && p.y > curve[i - 1].y).length;
    };
    expect(rises('all')).toBe(0);
    expect(rises('one')).toBeGreaterThan(rises('mini'));
  });

  test('all three end with a loss far below the start', () => {
    for (const row of v.rows) expect(row.lossNow).toBeLessThan(0.3); // the start loss is 1
  });
});

describe('controls', () => {
  test('the batch size changes only the mini-batch walk', () => {
    const before = show(INITIAL);
    const after8 = show(after({ type: 'setBatchSize', batchSize: 10 }));
    const path = (v: ReturnType<typeof show>, id: string) => v.paths.find((p) => p.id === id)!.points;
    expect(path(after8, 'mini')).not.toEqual(path(before, 'mini'));
    expect(path(after8, 'all')).toEqual(path(before, 'all'));
    expect(path(after8, 'one')).toEqual(path(before, 'one'));
  });

  test('the batch size stays between 2 and one less than the number of points', () => {
    expect(after({ type: 'setBatchSize', batchSize: 0 }).batchSize).toBe(2);
    expect(after({ type: 'setBatchSize', batchSize: 999 }).batchSize).toBe(POINT_COUNT - 1);
  });

  test('"shuffle again" changes the random walks but not the walk with all the points', () => {
    const before = show(INITIAL);
    const shuffled = show(after({ type: 'shuffle' }));
    const path = (v: ReturnType<typeof show>, id: string) => v.paths.find((p) => p.id === id)!.points;
    expect(path(shuffled, 'one')).not.toEqual(path(before, 'one'));
    expect(path(shuffled, 'mini')).not.toEqual(path(before, 'mini'));
    expect(path(shuffled, 'all')).toEqual(path(before, 'all'));
  });

  test('stepping back shortens the paths and lowers the "points looked at" count', () => {
    const v = show(after({ type: 'setStepIndex', i: 10 }));
    expect(v.stepIndex).toBe(10);
    expect(v.paths.every((p) => p.points.length === 11)).toBe(true);
    expect(v.rows.find((row) => row.id === 'one')!.pointsSeen).toBe(10);
  });

  test('changing a setting shows the end of the new run', () => {
    const state = after({ type: 'setStepIndex', i: 3 }, { type: 'setUpdates', updates: 40 });
    expect(state.stepIndex).toBe(40);
    expect(after({ type: 'setStepIndex', i: 3 }, { type: 'setLearningRate', learningRate: 0.02 }).stepIndex).toBe(INITIAL.updates);
  });

  test('reset brings back the first state', () => {
    expect(reduce(after({ type: 'shuffle' }, { type: 'setBatchSize', batchSize: 9 }), { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('a learning rate that is too big', () => {
  const v = show(after({ type: 'setLearningRate', learningRate: 1.2 }));

  test('gives a warning that names the walks that blew up', () => {
    expect(v.message?.tone).toBe('warning');
    expect(v.message?.text).toMatch(/^The steps got too big and .+ blew up\. Try a smaller learning rate\.$/);
  });

  test('nothing drawn or printed is NaN or infinite', () => {
    for (const path of [...v.paths, ...v.lossCurves]) {
      expect(path.points.length).toBeGreaterThanOrEqual(1);
      expect(path.points.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
    }
    expect(v.rows.every((row) => Number.isFinite(row.lossNow))).toBe(true);
    expect(v.stepIndex).toBeLessThanOrEqual(v.lastStep);
  });
});

describe('the loss map', () => {
  test('covers the start and the best line, and its lowest cell is near the best line', () => {
    const map = lossMap(60, 40);
    expect(map.values).toHaveLength(40);
    expect(map.values[0]).toHaveLength(60);
    let best = { value: Infinity, row: 0, column: 0 };
    map.values.forEach((row, r) => row.forEach((value, c) => value < best.value && (best = { value, row: r, column: c })));
    const w = W_DOMAIN[0] + ((W_DOMAIN[1] - W_DOMAIN[0]) * best.column) / 59;
    const b = B_DOMAIN[0] + ((B_DOMAIN[1] - B_DOMAIN[0]) * best.row) / 39;
    expect(Math.abs(w - 0.95)).toBeLessThan(0.05); // the best slope on scaled data is the correlation, 0.95
    expect(Math.abs(b)).toBeLessThan(0.05);
    expect(W_DOMAIN[0]).toBeLessThan(0);
    expect(B_DOMAIN[0]).toBeLessThan(0);
  });
});

describe('the top of the loss graph', () => {
  const highest = (state: State) => Math.max(...computeRuns(state).flatMap(({ run }) => run.losses.filter(Number.isFinite)));

  test('with the first settings it sits just above the starting loss of 1', () => {
    // one walker climbs a hair above its starting loss (1.004), so the top is a little above 1.1
    expect(show(INITIAL).lossTop).toBeGreaterThanOrEqual(1.1);
    expect(show(INITIAL).lossTop).toBeLessThan(1.2);
  });

  test('a bigger learning rate makes the one-point walker jump above 1, and the graph grows to show it', () => {
    const state = after({ type: 'setLearningRate', learningRate: 0.3 });
    expect(highest(state)).toBeGreaterThan(1.1);
    expect(show(state).lossTop).toBeGreaterThanOrEqual(highest(state));
  });

  test('a run that blows up does not flatten the other curves: the graph never grows past 3', () => {
    const state = after({ type: 'setLearningRate', learningRate: 1.1 });
    expect(show(state).lossTop).toBeLessThanOrEqual(3);
  });

  test('the top does not move while the playback runs', () => {
    const state = after({ type: 'setLearningRate', learningRate: 0.3 });
    expect(show(reduce(state, { type: 'setStepIndex', i: 0 })).lossTop).toBe(show(state).lossTop);
  });
});
