import { describe, expect, test } from 'vitest';
import manyInputs from '../../src/data/datasets/many-inputs.json';
import { runTsne } from '../../src/ml/tsne';
import { INITIAL, PERPLEXITY_RANGE, computePca, computeRun, reduce, view, type Action, type State } from '../../src/playgrounds/tsneState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (state: State) => view(state, computeRun(state), computePca(state));

describe('the t-SNE playground', () => {
  test('starts on the hand-written digits with a perplexity of 30, showing the finished picture', () => {
    const v = show(INITIAL);
    expect(INITIAL).toMatchObject({ dataset: 'digits', perplexity: 30, seed: 1 });
    expect(v.points).toHaveLength(150);
    expect(v.iteration).toBe(500);
    expect(v.step).toBe(v.lastStep);
    expect(v.inputs).toBe(64);
    expect(v.groupNames).toEqual(['0', '1', '2', '3', '4', '5']);
  });

  test('every point has the colour and shape of its known group, in the t-SNE picture and in the PCA picture', () => {
    const v = show(INITIAL);
    const truth = manyInputs.digits.truth;
    const look = (p: { series?: number; shape?: string }) => `${p.series}-${p.shape}`;
    for (const points of [v.points, v.pcaPoints]) {
      expect(points).toHaveLength(150);
      expect(new Set(points.map(look)).size).toBe(6);
      points.forEach((p, i) => points.forEach((q, j) => i < j && j < i + 3 && expect(look(p) === look(q)).toBe(truth[i] === truth[j])));
    }
  });

  test('the picture keeps the neighbours better than the flat picture of PCA, and the view gives both numbers', () => {
    const v = show(INITIAL);
    expect(v.trust).toBeGreaterThan(0.98);
    expect(v.pcaTrust).toBeCloseTo(0.913, 2);
    expect(v.pcaShare).toBeCloseTo(0.415, 2);
    expect(v.trust).toBeGreaterThan(v.pcaTrust + 0.05);
  });

  test('the playback shows the frames of the run; the axes stay the same, so the growth of the picture can be seen', () => {
    const frames = runTsne(manyInputs.digits.rows, { perplexity: 30, seed: 1 });
    const start = show(after({ type: 'setStepIndex', i: 0 }));
    const middle = show(after({ type: 'setStepIndex', i: 5 }));
    const end = show(INITIAL);
    expect(start.iteration).toBe(0);
    expect(middle.iteration).toBe(50);
    expect(middle.points[7]).toMatchObject(frames[5].layout[7]);
    expect(start.domain).toEqual(end.domain);
    expect(end.points.every((p) => Math.abs(p.x) <= end.domain[1] && Math.abs(p.y) <= end.domain[1])).toBe(true);
    expect(start.stepText).toContain('random');
    expect(middle.stepText).toContain('pull');
    expect(end.stepText).toContain('Finished');
    expect(end.cost).toBeLessThan(start.cost);
  });

  test('the other data set has 8 inputs and three groups', () => {
    const v = show(after({ type: 'setDataset', dataset: 'groups8' }));
    expect(v.inputs).toBe(8);
    expect(v.groupNames).toEqual(['group A', 'group B', 'group C']);
    expect(v.pcaShare).toBeGreaterThan(0.9);
    expect(after({ type: 'setDataset', dataset: 'nonsense' as never }).dataset).toBe('digits');
  });

  test('the perplexity stays in its range; a new start changes the picture; changes show the finished picture again', () => {
    expect(after({ type: 'setPerplexity', perplexity: 0 }).perplexity).toBe(PERPLEXITY_RANGE[0]);
    expect(after({ type: 'setPerplexity', perplexity: 999 }).perplexity).toBe(PERPLEXITY_RANGE[1]);
    expect(after({ type: 'setPerplexity', perplexity: NaN }).perplexity).toBe(30);
    expect(after({ type: 'setPerplexity', perplexity: 7.4 }).perplexity).toBe(7);
    expect(after({ type: 'newStart' }).seed).toBe(2);
    expect(show(after({ type: 'newStart' })).points[0]).not.toEqual(show(INITIAL).points[0]);
    for (const action of [{ type: 'setPerplexity', perplexity: 5 }, { type: 'newStart' }, { type: 'setDataset', dataset: 'groups8' }] as Action[]) {
      const v = show(after({ type: 'setStepIndex', i: 2 }, action));
      expect(v.step).toBe(v.lastStep);
    }
    expect(reduce(after({ type: 'setPerplexity', perplexity: 5 }, { type: 'newStart' }, { type: 'setDataset', dataset: 'groups8' }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('at both ends of the perplexity, every number handed to the page is finite', () => {
    for (const perplexity of PERPLEXITY_RANGE) for (const i of [0, 1, 9999]) {
      const v = show(after({ type: 'setPerplexity', perplexity }, { type: 'setStepIndex', i }));
      const numbers = [...v.points.flatMap((p) => [p.x, p.y]), ...v.pcaPoints.flatMap((p) => [p.x, p.y]), v.cost, v.trust, v.pcaTrust, ...v.domain, ...v.pcaDomain];
      expect(numbers.every(Number.isFinite), `perplexity ${perplexity}, step ${i}`).toBe(true);
    }
  });
});
