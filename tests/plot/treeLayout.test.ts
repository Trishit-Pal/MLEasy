import { describe, expect, test } from 'vitest';
import { BOX_HEIGHT, BOX_WIDTH, layoutTree } from '../../src/components/plot/treeLayout';
import { CLASS_DATASETS } from '../../src/ml/classData';
import { buildClassTree, leafCount, type TreeNode } from '../../src/ml/tree';

const MOONS = CLASS_DATASETS.moons.points;
const trees: [string, TreeNode][] = [0, 1, 2, 4, 8].map((depth) => [`depth ${depth}`, buildClassTree(MOONS, 2, { maxDepth: depth })]);

describe('where the boxes of a tree diagram are drawn', () => {
  test.each(trees)('%s: one box for every node, and no two boxes overlap', (_, tree) => {
    const layout = layoutTree(tree);
    const count = (node: TreeNode): number => (node.kind === 'leaf' ? 1 : 1 + count(node.left) + count(node.right));
    expect(layout.nodes).toHaveLength(count(tree));
    for (let a = 0; a < layout.nodes.length; a++) {
      for (let b = a + 1; b < layout.nodes.length; b++) {
        const apartSideways = Math.abs(layout.nodes[a].x - layout.nodes[b].x) >= BOX_WIDTH;
        const apartUpDown = Math.abs(layout.nodes[a].y - layout.nodes[b].y) >= BOX_HEIGHT;
        expect(apartSideways || apartUpDown).toBe(true);
      }
    }
  });

  test.each(trees)('%s: a child is below its parent, "yes" goes to the left and "no" to the right', (_, tree) => {
    const layout = layoutTree(tree);
    const place = new Map(layout.nodes.map((item) => [item.node.id, item]));
    for (const item of layout.nodes) {
      if (item.node.kind !== 'split') continue;
      const left = place.get(item.node.left.id)!;
      const right = place.get(item.node.right.id)!;
      expect(left.y).toBeGreaterThan(item.y);
      expect(right.y).toBe(left.y);
      expect(left.x).toBeLessThan(right.x);
      expect(item.x).toBeGreaterThan(left.x);
      expect(item.x).toBeLessThan(right.x);
    }
    expect(layout.edges.filter((edge) => edge.label === 'yes')).toHaveLength(layout.edges.length / 2);
  });

  test.each(trees)('%s: every box lies inside the drawing', (_, tree) => {
    const layout = layoutTree(tree);
    for (const item of layout.nodes) {
      expect(item.x).toBeGreaterThanOrEqual(0);
      expect(item.y).toBeGreaterThanOrEqual(0);
      expect(item.x + BOX_WIDTH).toBeLessThanOrEqual(layout.width);
      expect(item.y + BOX_HEIGHT).toBeLessThanOrEqual(layout.height);
    }
  });

  test('a single leaf is one box and no lines; the width grows with the number of leaves', () => {
    const one = layoutTree(trees[0][1]);
    expect(one.nodes).toHaveLength(1);
    expect(one.edges).toEqual([]);
    const deep = trees[4][1];
    expect(layoutTree(deep).width).toBeGreaterThanOrEqual(leafCount(deep) * BOX_WIDTH);
  });
});
