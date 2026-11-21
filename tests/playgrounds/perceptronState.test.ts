import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { MAX_EPOCHS, perceptronOutput, runPerceptron } from '../../src/ml/perceptron';
import { INITIAL, computeRun, reduce, view, type Action, type State } from '../../src/playgrounds/perceptronState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state));
const BLOBS = CLASS_DATASETS.blobs.points;

describe('the perceptron playground', () => {
  test('starts on the two separate groups and shows the finished run: a line with no mistakes after three passes', () => {
    const v = show(INITIAL);
    expect(INITIAL.data.dataset).toBe('blobs');
    expect(v.points).toHaveLength(60);
    expect(v.step).toBe(v.lastStep);
    expect(v.lastStep).toBe(180); // 3 passes over 60 points
    expect(v.mistakeBars.map((bar) => bar.height)).toEqual([25, 4, 0]);
    expect(v.hasConverged).toBe(true);
    expect(v.stepText).toContain('no mistake');
    expect(v.message).toBeNull();
  });

  test('at the start the weights are 0, there is no line, and no point is looked at', () => {
    const v = show(after({ type: 'setStepIndex', i: 0 }));
    expect(v.w).toEqual([0, 0]);
    expect(v.b).toBe(0);
    expect(v.line).toBeNull();
    expect(v.current).toBeNull();
    expect(v.points.some((p) => p.ring)).toBe(false);
    expect(v.stepText).toContain('Start');
  });

  test('each step looks at one point: it carries a ring, and the neuron picture shows its numbers', () => {
    const state = after({ type: 'setStepIndex', i: 2 });
    const v = show(state);
    const run = runPerceptron(BLOBS, { learningRate: 1, epochs: MAX_EPOCHS });
    const step = run.steps[2];
    const before = run.steps[1];
    expect(v.points.map((p) => Boolean(p.ring))).toEqual(BLOBS.map((_, i) => i === step.point));
    const p = BLOBS[step.point];
    expect(v.current).toEqual({
      x1: p.x,
      x2: p.y,
      w1: before.w[0],
      w2: before.w[1],
      b: before.b,
      sum: before.w[0] * p.x + before.w[1] * p.y + before.b,
      output: perceptronOutput(before.w, before.b, p),
      answer: p.label,
      wasWrong: step.wasWrong,
    });
    expect(v.w).toEqual(step.w);
    expect(v.epoch).toBe(1);
  });

  test('a wrong point moves the line, a right point leaves it, and the text says which happened', () => {
    const run = runPerceptron(BLOBS, { learningRate: 1, epochs: MAX_EPOCHS });
    const wrongAt = run.steps.findIndex((step) => step.wasWrong);
    const rightAt = run.steps.findIndex((step, i) => i > wrongAt && !step.wasWrong);
    expect(show(after({ type: 'setStepIndex', i: wrongAt })).stepText).toContain('wrong');
    expect(show(after({ type: 'setStepIndex', i: rightAt })).stepText).toContain('right');
    expect(show(after({ type: 'setStepIndex', i: rightAt })).w).toEqual(show(after({ type: 'setStepIndex', i: rightAt - 1 })).w);
  });

  test('the line is where the weighted sum is 0, and the tint shows the two sides', () => {
    const v = show(INITIAL);
    const [a, b] = v.line!;
    for (const end of [a, b]) expect(v.w[0] * end.x + v.w[1] * end.y + v.b).toBeCloseTo(0, 9);
    const cells = v.regions.values.length;
    const middle = (index: number) => (10 * (index + 0.5)) / cells;
    for (const [row, column] of [[5, 5], [70, 70], [10, 60]]) {
      expect(v.regions.values[row][column]).toBe(perceptronOutput(v.w, v.b, { x: middle(column), y: middle(row) }));
    }
  });

  test('the bars show the mistakes of every finished pass, and the pass in progress is not faint', () => {
    const v = show(after({ type: 'setStepIndex', i: 70 })); // in the second pass
    expect(v.epoch).toBe(2);
    expect(v.mistakeBars.map((bar) => Boolean(bar.faint))).toEqual([true, false, true]);
    expect(v.mistakesSoFar).toBeLessThanOrEqual(4);
  });

  test('the four corners: after 30 passes there are still mistakes, and the page says why', () => {
    const v = show(after({ type: 'data', action: { type: 'setDataset', dataset: 'xor' } }));
    expect(v.hasConverged).toBe(false);
    expect(v.mistakeBars).toHaveLength(MAX_EPOCHS);
    expect(v.message?.text).toContain('no straight line');
    expect(v.lastStep).toBe(MAX_EPOCHS * 60);
  });

  test('another order of the points gives another run, but again a line without mistakes; the order number is counted up', () => {
    const other = after({ type: 'newOrder' });
    expect(other.orderSeed).toBe(1);
    const v = show(other);
    expect(v.hasConverged).toBe(true);
    expect(BLOBS.every((p) => perceptronOutput(v.w, v.b, p) === p.label)).toBe(true);
    expect(show(after({ type: 'newOrder' }, { type: 'setStepIndex', i: 1 })).points.findIndex((p) => p.ring)).not.toBe(0);
  });

  test('a change of the data or of the order shows the finished run again; Reset restores everything', () => {
    for (const action of [{ type: 'newOrder' }, { type: 'data', action: { type: 'addPoint', p: { x: 5, y: 5 } } }] as Action[]) {
      const v = show(after({ type: 'setStepIndex', i: 3 }, action));
      expect(v.step).toBe(v.lastStep);
    }
    expect(show(after({ type: 'setStepIndex', i: 99999 })).step).toBe(180);
    expect(reduce(after({ type: 'newOrder' }, { type: 'setStepIndex', i: 3 }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('one group only, or more than two groups: no run, and a message', () => {
    const one = { points: [{ x: 1, y: 1, label: 0 }, { x: 2, y: 3, label: 0 }], names: ['a', 'b', 'c'] as [string, string, string], classNames: ['only'] };
    expect(show(after({ type: 'data', action: { type: 'setCsv', csv: one } })).message?.text).toContain('two groups');
    const three = { points: CLASS_DATASETS.three.points, names: ['a', 'b', 'c'] as [string, string, string], classNames: ['x', 'y', 'z'] };
    const v = show(after({ type: 'data', action: { type: 'setCsv', csv: three } }));
    expect(v.message?.text).toContain('exactly two groups');
    expect(v.lastStep).toBe(0);
    expect(v.line).toBeNull();
  });
});
