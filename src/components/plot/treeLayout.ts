// Where the boxes of a tree diagram go. No drawing here, so it is easy to test.
// Every leaf gets its own column from left to right; a question sits half-way above its two answers.

import type { TreeNode } from '../../ml/tree';

export const BOX_WIDTH = 132;
export const BOX_HEIGHT = 64;
const GAP_X = 14;
const GAP_Y = 40;

export type PlacedNode = {
  node: TreeNode;
  /** the left edge and the top edge of the box */
  x: number;
  y: number;
};
/** A line from a question to one of its answers. "yes" (input <= threshold) goes to the left. */
export type TreeEdge = { from: number; to: number; label: 'yes' | 'no' };
export type TreeLayout = { nodes: PlacedNode[]; edges: TreeEdge[]; width: number; height: number };

export function layoutTree(root: TreeNode): TreeLayout {
  const nodes: PlacedNode[] = [];
  const edges: TreeEdge[] = [];
  let nextColumn = 0;
  let deepest = 0;

  /** Places a subtree and returns the left edge of its top box. */
  function place(node: TreeNode): number {
    const y = node.depth * (BOX_HEIGHT + GAP_Y);
    deepest = Math.max(deepest, node.depth);
    let x: number;
    if (node.kind === 'leaf') {
      x = nextColumn * (BOX_WIDTH + GAP_X);
      nextColumn++;
    } else {
      const left = place(node.left);
      const right = place(node.right);
      x = (left + right) / 2;
      edges.push({ from: node.id, to: node.left.id, label: 'yes' }, { from: node.id, to: node.right.id, label: 'no' });
    }
    nodes.push({ node, x, y });
    return x;
  }

  place(root);
  return {
    nodes,
    edges,
    width: nextColumn * (BOX_WIDTH + GAP_X) - GAP_X,
    height: (deepest + 1) * BOX_HEIGHT + deepest * GAP_Y,
  };
}
