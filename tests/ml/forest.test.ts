import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS, type Labelled } from '../../src/ml/classData';
import { bootstrapIndexes, buildForest, forestVotes, outOfBagAccuracy, outOfBagCurve, predictForest } from '../../src/ml/forest';
import { mulberry32 } from '../../src/ml/rng';
import { buildClassTree, predictTree } from '../../src/ml/tree';
import fixture from '../fixtures/trees.json';

const MOONS = CLASS_DATASETS.moons.points;
const FRESH = fixture.forests.fresh as Labelled[];
const accuracy = (points: Labelled[], predict: (p: Labelled) => number) => points.filter((p) => predict(p) === p.label).length / points.length;

describe('a bootstrap sample: draw as many points as there are, and put each one back before the next draw', () => {
  test('has as many draws as points, all of them real point numbers', () => {
    const sample = bootstrapIndexes(60, mulberry32(1));
    expect(sample).toHaveLength(60);
    expect(sample.every((index) => Number.isInteger(index) && index >= 0 && index < 60)).toBe(true);
  });

  test('some points are drawn more than once and some not at all: about 63% of the points appear', () => {
    const shares = [1, 2, 3, 4, 5, 6, 7, 8].map((seed) => new Set(bootstrapIndexes(1000, mulberry32(seed))).size / 1000);
    for (const share of shares) expect(Math.abs(share - 0.632)).toBeLessThan(0.04);
  });

  test('the same seed gives the same sample; no points give no draws', () => {
    expect(bootstrapIndexes(20, mulberry32(5))).toEqual(bootstrapIndexes(20, mulberry32(5)));
    expect(bootstrapIndexes(0, mulberry32(5))).toEqual([]);
  });
});

describe('a forest: many trees, each grown on its own bootstrap sample, voting together', () => {
  const forest = buildForest(MOONS, 2, { trees: 50, maxDepth: 8, featuresPerSplit: 1, seed: 1 });

  test('has the wanted number of trees, and remembers which points each tree saw', () => {
    expect(forest.trees).toHaveLength(50);
    expect(forest.samples).toHaveLength(50);
    expect(forest.samples.every((sample) => sample.length === MOONS.length)).toBe(true);
  });

  test('every tree gives one vote; the group with the most votes wins, and a tie goes to the lower group number', () => {
    const votes = forestVotes(forest, { x: 5, y: 5 });
    expect(votes.reduce((sum, v) => sum + v, 0)).toBe(50);
    expect(predictForest(forest, { x: 5, y: 5 })).toBe(votes[1] > votes[0] ? 1 : 0);
    const two = buildForest(MOONS, 2, { trees: 2, maxDepth: 8, featuresPerSplit: 1, seed: 1 });
    const tied = FRESH.find((p) => forestVotes(two, p).join() === '1,1');
    if (tied) expect(predictForest(two, tied)).toBe(0);
  });

  test('only the first trees can be asked, which gives the forest "so far"', () => {
    const votes = forestVotes(forest, { x: 5, y: 5 }, 10);
    expect(votes.reduce((sum, v) => sum + v, 0)).toBe(10);
    expect(forestVotes(forest, { x: 5, y: 5 }, 999).reduce((sum, v) => sum + v, 0)).toBe(50);
  });

  test('the trees differ from each other', () => {
    const answers = forest.trees.map((tree) => FRESH.slice(0, 60).map((p) => predictTree(tree, p)).join(''));
    expect(new Set(answers).size).toBeGreaterThan(25);
  });

  test('the same seed gives the same forest; another seed gives another forest', () => {
    const again = buildForest(MOONS, 2, { trees: 50, maxDepth: 8, featuresPerSplit: 1, seed: 1 });
    const other = buildForest(MOONS, 2, { trees: 50, maxDepth: 8, featuresPerSplit: 1, seed: 2 });
    expect(again.samples).toEqual(forest.samples);
    expect(other.samples).not.toEqual(forest.samples);
  });
});

describe('how good a forest is', () => {
  test('on 300 fresh points, a random forest of 100 trees is about as good as scikit-learn', () => {
    const forest = buildForest(MOONS, 2, { trees: 100, maxDepth: 8, featuresPerSplit: 1, seed: 1 });
    expect(Math.abs(accuracy(FRESH, (p) => predictForest(forest, p)) - fixture.forests.randomForest)).toBeLessThan(0.05);
    const bagging = buildForest(MOONS, 2, { trees: 100, maxDepth: 8, featuresPerSplit: 2, seed: 1 });
    expect(Math.abs(accuracy(FRESH, (p) => predictForest(bagging, p)) - fixture.forests.bagging)).toBeLessThan(0.05);
  });

  test('averaged over several seeds, 50 trees are at least as good on fresh points as 1 tree', () => {
    const seeds = [1, 2, 3, 4, 5, 6];
    const mean = (trees: number) =>
      seeds.reduce((sum, seed) => {
        const forest = buildForest(MOONS, 2, { trees, maxDepth: 8, featuresPerSplit: 1, seed });
        return sum + accuracy(FRESH, (p) => predictForest(forest, p));
      }, 0) / seeds.length;
    expect(mean(50)).toBeGreaterThanOrEqual(mean(1));
  });

  test('the out-of-bag score asks, for every point, only the trees that never saw it; it is near the score on fresh points', () => {
    const forest = buildForest(MOONS, 2, { trees: 100, maxDepth: 8, featuresPerSplit: 1, seed: 1 });
    const score = outOfBagAccuracy(forest, MOONS)!;
    expect(score).toBeGreaterThan(0.8);
    expect(score).toBeLessThanOrEqual(1);
    expect(Math.abs(score - fixture.forests.randomForestOutOfBag)).toBeLessThan(0.08);
  });

  test('with very few trees some points were seen by every tree; they are left out of the score', () => {
    const one = buildForest(MOONS, 2, { trees: 1, maxDepth: 8, featuresPerSplit: 1, seed: 1 });
    const score = outOfBagAccuracy(one, MOONS)!;
    expect(score >= 0 && score <= 1).toBe(true);
    const sawAll = { ...one, samples: [MOONS.map((_, index) => index)] };
    expect(outOfBagAccuracy(sawAll, MOONS)).toBeNull(); // no point was left out by any tree
  });
});

describe('edge cases', () => {
  test('odd settings are made safe: at least 1 tree, at most 100', () => {
    expect(buildForest(MOONS, 2, { trees: 0, maxDepth: 3, featuresPerSplit: 1, seed: 1 }).trees).toHaveLength(1);
    expect(buildForest(MOONS, 2, { trees: 5000, maxDepth: 3, featuresPerSplit: 1, seed: 1 }).trees).toHaveLength(100);
    expect(buildForest(MOONS, 2, { trees: NaN, maxDepth: 3, featuresPerSplit: 1, seed: 1 }).trees).toHaveLength(1);
  });

  test('no points: every tree is an empty leaf, the votes are all for group 0, and the out-of-bag score is missing', () => {
    const forest = buildForest([], 2, { trees: 3, maxDepth: 3, featuresPerSplit: 1, seed: 1 });
    expect(forest.trees).toHaveLength(3);
    expect(predictForest(forest, { x: 1, y: 1 })).toBe(0);
    expect(outOfBagAccuracy(forest, [])).toBeNull();
  });

  test('three groups work too', () => {
    const three = CLASS_DATASETS.three.points;
    const forest = buildForest(three, 3, { trees: 30, maxDepth: 6, featuresPerSplit: 1, seed: 3 });
    expect(forestVotes(forest, { x: 5, y: 8 })).toHaveLength(3);
    expect(accuracy(three, (p) => predictForest(forest, p))).toBeGreaterThan(0.9);
  });
});

describe('the out-of-bag score for every size of forest', () => {
  test('entry m - 1 is the score of the first m trees', () => {
    const forest = buildForest(MOONS, 2, { trees: 40, maxDepth: 8, featuresPerSplit: 1, seed: 4 });
    const curve = outOfBagCurve(forest, MOONS);
    expect(curve).toHaveLength(40);
    for (const m of [1, 2, 5, 17, 40]) expect(curve[m - 1]).toBe(outOfBagAccuracy(forest, MOONS, m));
  });
});

describe('a tree of the forest is a decision tree grown on its own bootstrap sample', () => {
  test('with both inputs allowed, tree 1 of the forest answers like a single tree built from the sample that the forest recorded', () => {
    const MOONS = CLASS_DATASETS.moons.points;
    const grown = buildForest(MOONS, 2, { trees: 3, maxDepth: 4, featuresPerSplit: 2, seed: 1 });
    grown.trees.forEach((member, t) => {
      const alone = buildClassTree(grown.samples[t].map((index) => MOONS[index]), 2, { maxDepth: 4 });
      for (const p of CLASS_DATASETS.overlap.points) expect(predictTree(member, p)).toBe(predictTree(alone, p));
    });
    expect(grown.samples[0]).toHaveLength(MOONS.length);
    for (const p of MOONS) expect(predictForest(grown, p, 1)).toBe(predictTree(grown.trees[0], p));
  });
});
