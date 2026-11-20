// Tests for the findings of the Milestone 4 code review. Each one failed before its fix.
import { describe, expect, test } from 'vitest';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { buildForest, predictForest } from '../../src/ml/forest';
import { buildClassTree, predictTree } from '../../src/ml/tree';
import * as adaboost from '../../src/playgrounds/adaboostState';
import * as forest from '../../src/playgrounds/forestState';
import * as tree from '../../src/playgrounds/treeState';

const within = (value: number, [low, high]: [number, number]) => value >= low && value <= high;

describe('curves stay inside their graph', () => {
  test('decision tree: with three groups the accuracy at depth 0 is far below 0.3, and the axis still holds it', () => {
    const state = tree.reduce(tree.INITIAL, { type: 'data', action: { type: 'setDataset', dataset: 'three' } });
    const curves = tree.computeModel(state).curves!;
    expect(curves.unseen[0].y).toBeLessThan(0.3);
    for (const p of [...curves.seen, ...curves.unseen]) expect(within(p.y, tree.ACCURACY_AXIS)).toBe(true);
    expect(tree.ACCURACY_AXIS[0]).toBe(0);
  });

  test('random forest: on the four corners with small trees the out-of-bag score falls below 0.5, and the axis still holds it', () => {
    const state = [
      { type: 'data', action: { type: 'setDataset', dataset: 'xor' } },
      { type: 'setMaxDepth', maxDepth: 2 },
    ].reduce((s, action) => forest.reduce(s, action as forest.Action), forest.INITIAL);
    const grown = forest.computeForest(state);
    const curve = forest.computeModel(state, grown).oobCurve;
    expect(Math.min(...curve.map((p) => p.y))).toBeLessThan(0.5);
    for (const p of curve) expect(within(p.y, forest.OOB_AXIS)).toBe(true);
    expect(forest.OOB_AXIS[0]).toBe(0);
  });
});

describe('AdaBoost on this page works with two groups only', () => {
  const threeGroups = {
    points: CLASS_DATASETS.three.points,
    names: ['a', 'b', 'kind'] as [string, string, string],
    classNames: ['cat', 'dog', 'bird'],
  };
  const state = adaboost.reduce(adaboost.INITIAL, { type: 'data', action: { type: 'setCsv', csv: threeGroups } });
  const shown = adaboost.view(state, adaboost.computeRun(state));

  test('a file with three groups is not quietly turned into two: there is no model, and the page says why', () => {
    expect(shown.message?.text).toBe('AdaBoost on this page works with exactly two groups. This data has 3 groups.');
    expect(shown.lastStep).toBe(0);
    expect(shown.regions).toBeNull();
    expect(shown.rows).toEqual([]);
    expect(shown.trainAccuracy).toBeNull();
  });

  test('the points are still drawn, so the learner sees their data', () => {
    expect(shown.points).toHaveLength(CLASS_DATASETS.three.points.length);
    expect(new Set(shown.points.map((p) => p.series)).size).toBe(3);
  });
});

describe('a tree without a question', () => {
  test('when two groups are equally big, the message does not call one of them "the biggest"', () => {
    const state = tree.reduce(tree.INITIAL, { type: 'setMaxDepth', maxDepth: 0 }); // the half moons: 30 and 30
    const text = tree.view(state).message!.text;
    expect(text).not.toContain('the biggest group');
    expect(text).toContain('equally big');
  });

  test('when one group is bigger, the message names the biggest group as before', () => {
    const more = { type: 'data', action: { type: 'addPoint', p: { x: 5, y: 5 } } } as const; // one more point for group A
    const state = [more, { type: 'setMaxDepth', maxDepth: 0 } as const].reduce((s, action) => tree.reduce(s, action), tree.INITIAL);
    expect(tree.view(state).message!.text).toContain('the biggest group');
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
