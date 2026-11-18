import { describe, expect, test } from 'vitest';
import { SURFACES } from '../../src/ml/surfaces';
import {
  SERIES_OF,
  computeRuns,
  heightGrid,
  initialState,
  reachedLabel,
  reduce,
  view,
  type Action,
  type OptimizerConfig,
  type State,
} from '../../src/playgrounds/optimizerState';

const CONFIG: OptimizerConfig = {
  optimizers: ['gd', 'momentum', 'adam'],
  surfaces: ['valley', 'bowl', 'ravine'],
  controls: ['learningRate', 'momentum', 'steps'],
  defaults: { learningRate: 0.04, steps: 60, enabled: ['gd', 'momentum'] },
};
const INITIAL = initialState(CONFIG);
const BLOW_UP = 'The steps got too big and Gradient descent blew up. Try a smaller learning rate.';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRuns(state));

describe('first state of a lesson', () => {
  test('uses the lesson defaults on top of the standard settings', () => {
    expect(INITIAL.surface).toBe('valley'); // the first surface listed
    expect(INITIAL.start).toEqual(SURFACES.valley.start);
    expect(INITIAL.hyper.learningRate).toBe(0.04);
    expect(INITIAL.hyper.momentum).toBe(0.9);
    expect(INITIAL.steps).toBe(60);
    expect(INITIAL.enabled).toEqual(['gd', 'momentum']);
    expect(INITIAL.stepIndex).toBe(60);
  });

  test('without defaults, every optimizer of the lesson is switched on', () => {
    expect(initialState({ ...CONFIG, defaults: undefined }).enabled).toEqual(['gd', 'momentum', 'adam']);
  });

  test('one path per switched-on optimizer, each drawn up to the shown step', () => {
    const v = show(INITIAL);
    expect(v.paths.map((p) => p.id)).toEqual(['gd', 'momentum']);
    expect(v.paths.every((p) => p.points.length === 61)).toBe(true);
    expect(v.lastStep).toBe(60);
    expect(v.message).toBeNull();
  });

  test('an optimizer keeps the same colour in every lesson', () => {
    const v = show(INITIAL);
    expect(v.paths.map((p) => p.series)).toEqual([SERIES_OF.gd, SERIES_OF.momentum]);
    expect(new Set(Object.values(SERIES_OF)).size).toBe(6);
  });
});

describe('controls', () => {
  test('stepping back shortens every path', () => {
    const v = show(after({ type: 'setStepIndex', i: 5 }));
    expect(v.stepIndex).toBe(5);
    expect(v.paths.every((p) => p.points.length === 6)).toBe(true);
  });

  test('the step stays between 0 and the number of steps', () => {
    expect(show(after({ type: 'setStepIndex', i: -3 })).stepIndex).toBe(0);
    expect(show(after({ type: 'setStepIndex', i: 9999 })).stepIndex).toBe(60);
  });

  test('changing a setting shows the end of the new run', () => {
    const state = after({ type: 'setStepIndex', i: 5 }, { type: 'setHyper', key: 'learningRate', value: 0.02 });
    expect(state.hyper.learningRate).toBe(0.02);
    expect(state.stepIndex).toBe(60);
    expect(after({ type: 'setSteps', steps: 25 }).stepIndex).toBe(25);
  });

  test('picking another surface moves the start to that surface\'s start', () => {
    const state = after({ type: 'setStart', p: { x: 1, y: 1 } }, { type: 'setSurface', surface: 'bowl' });
    expect(state.surface).toBe('bowl');
    expect(state.start).toEqual(SURFACES.bowl.start);
  });

  test('a surface that is not part of the lesson is ignored', () => {
    expect(after({ type: 'setSurface', surface: 'bumpy' }).surface).toBe('valley');
  });

  test('the start can be moved, but never outside the graph (Review Focus 2)', () => {
    expect(after({ type: 'setStart', p: { x: 2, y: -1 } }).start).toEqual({ x: 2, y: -1 });
    const outside = after({ type: 'setStart', p: { x: 99, y: -99 } }).start;
    expect(outside).toEqual({ x: SURFACES.valley.xDomain[1], y: SURFACES.valley.yDomain[0] });
    const v = show(after({ type: 'setStart', p: { x: 99, y: -99 } }));
    expect(v.paths.every((p) => p.points.length >= 1 && p.points.every((q) => Number.isFinite(q.x) && Number.isFinite(q.y)))).toBe(true);
  });

  test('starting exactly on the lowest point gives a run that stays there (Review Focus 2)', () => {
    const v = show(after({ type: 'setStart', p: { x: 0, y: 0 } }));
    expect(v.message).toBeNull();
    expect(v.rows.every((row) => row.valueNow === 0)).toBe(true);
  });

  test('optimizers can be switched on and off, but the last one stays on', () => {
    expect(after({ type: 'toggleOptimizer', id: 'adam' }).enabled).toEqual(['gd', 'momentum', 'adam']);
    expect(after({ type: 'toggleOptimizer', id: 'gd' }).enabled).toEqual(['momentum']);
    expect(after({ type: 'toggleOptimizer', id: 'gd' }, { type: 'toggleOptimizer', id: 'momentum' }).enabled).toEqual(['momentum']);
  });

  test('an optimizer that is not part of the lesson cannot be switched on', () => {
    expect(after({ type: 'toggleOptimizer', id: 'rmsprop' }).enabled).toEqual(['gd', 'momentum']);
  });

  test('reset brings back the first state', () => {
    const changed = after({ type: 'setSurface', surface: 'ravine' }, { type: 'setSteps', steps: 7 }, { type: 'toggleOptimizer', id: 'adam' });
    expect(reduce(changed, { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('what the table shows', () => {
  test('one row per switched-on optimizer with its height now', () => {
    const v = show(INITIAL);
    expect(v.rows.map((row) => row.id)).toEqual(['gd', 'momentum']);
    for (const row of v.rows) expect(Number.isFinite(row.valueNow)).toBe(true);
  });

  test('says at which step each optimizer got almost to the bottom, or that it did not', () => {
    const slow = show(after({ type: 'setHyper', key: 'learningRate', value: 0.001 }));
    expect(slow.rows.find((row) => row.id === 'gd')!.reachedAt).toBeNull();

    const bowl = show(after({ type: 'setSurface', surface: 'bowl' }, { type: 'setHyper', key: 'learningRate', value: 0.3 }));
    const gd = bowl.rows.find((row) => row.id === 'gd')!;
    expect(gd.reachedAt).not.toBeNull();
    expect(gd.reachedAt!).toBeGreaterThan(0);
    expect(gd.reachedAt!).toBeLessThan(20);
  });

  test('"reached" looks at the whole run, not only the steps shown so far', () => {
    const bowl = after({ type: 'setSurface', surface: 'bowl' }, { type: 'setHyper', key: 'learningRate', value: 0.3 });
    const early = show(reduce(bowl, { type: 'setStepIndex', i: 1 }));
    expect(early.rows.find((row) => row.id === 'gd')!.reachedAt).toBe(show(bowl).rows.find((row) => row.id === 'gd')!.reachedAt);
  });
});

describe('steps that are too big (Review Focus 1)', () => {
  const wild = after(
    { type: 'setHyper', key: 'learningRate', value: 0.5 },
    { type: 'setHyper', key: 'momentum', value: 0.99 },
    { type: 'setSteps', steps: 500 },
  );

  test('the warning names every optimizer that blew up', () => {
    expect(show(after({ type: 'setHyper', key: 'learningRate', value: 0.2 }, { type: 'toggleOptimizer', id: 'momentum' })).message).toEqual({
      tone: 'warning',
      text: BLOW_UP,
    });
    expect(show(wild).message?.text).toBe(
      'The steps got too big and Gradient descent and Momentum blew up. Try a smaller learning rate.',
    );
  });

  test('nothing that is drawn or printed is NaN or infinite', () => {
    const v = show(wild);
    for (const path of v.paths) {
      expect(path.points.length).toBeGreaterThanOrEqual(1);
      expect(path.points.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
    }
    for (const path of v.paths3d) expect([...path.x, ...path.y, ...path.z].every(Number.isFinite)).toBe(true);
    expect(v.rows.every((row) => Number.isFinite(row.valueNow))).toBe(true);
    expect(v.stepIndex).toBeLessThanOrEqual(v.lastStep);
  });
});

describe('learning rate schedule graph', () => {
  test('has one point per step and starts at the chosen learning rate', () => {
    const v = show(after({ type: 'setSchedule', schedule: 'cosine' }));
    expect(v.rates).toHaveLength(60);
    expect(v.rates[0]).toEqual({ x: 0, y: 0.04 });
    expect(v.rates[59].y).toBeLessThan(0.001);
  });

  test('a constant schedule is a flat line', () => {
    expect(show(INITIAL).rates.every((p) => p.y === 0.04)).toBe(true);
  });
});

describe('height grid for the colour map', () => {
  test('row 0 is the bottom of the graph and column 0 the left', () => {
    const grid = heightGrid(SURFACES.valley, 5, 3);
    expect(grid).toHaveLength(3);
    expect(grid[0]).toHaveLength(5);
    expect(grid[0][0]).toBe(SURFACES.valley.f({ x: -5, y: -2.5 }));
    expect(grid[2][4]).toBe(SURFACES.valley.f({ x: 5, y: 2.5 }));
    expect(grid[1][2]).toBe(0); // the middle of the valley
  });
});

describe('the "almost at the bottom after" text', () => {
  test('is correct English for 0 steps, 1 step and many steps', () => {
    expect(reachedLabel(0, false)).toBe('at the start');
    expect(reachedLabel(1, false)).toBe('1 step');
    expect(reachedLabel(7, false)).toBe('7 steps');
    expect(reachedLabel(null, false)).toBe('not reached');
    expect(reachedLabel(3, true)).toBe('blew up');
  });
});
