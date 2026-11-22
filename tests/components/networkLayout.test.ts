import { describe, expect, test } from 'vitest';
import { layoutNetwork, lineWidthOf } from '../../src/components/plot/networkLayout';

describe('the places of the neurons in the picture of a network', () => {
  const box = { width: 560, height: 260 };

  test('one circle for every input and every neuron, layer by layer from left to right', () => {
    const layout = layoutNetwork([2, 4, 3, 1], box);
    expect(layout.nodes).toHaveLength(10);
    expect(layout.nodes.filter((node) => node.layer === 1)).toHaveLength(4);
    const xOfLayer = [0, 1, 2, 3].map((layer) => layout.nodes.find((node) => node.layer === layer)!.x);
    expect(xOfLayer).toEqual([...xOfLayer].sort((a, b) => a - b));
    expect(new Set(xOfLayer).size).toBe(4);
    for (const layer of [0, 1, 2, 3]) expect(new Set(layout.nodes.filter((node) => node.layer === layer).map((node) => node.x)).size).toBe(1);
  });

  test('every circle lies inside the box, and no two circles touch, also for the biggest network of the playground', () => {
    for (const sizes of [[2, 1, 1], [2, 4, 1], [2, 8, 1], [2, 8, 8, 1]]) {
      const { nodes, radius } = layoutNetwork(sizes, box);
      for (const node of nodes) {
        expect(node.x - radius).toBeGreaterThanOrEqual(0);
        expect(node.x + radius).toBeLessThanOrEqual(box.width);
        expect(node.y - radius).toBeGreaterThanOrEqual(0);
        expect(node.y + radius).toBeLessThanOrEqual(box.height);
      }
      for (let a = 0; a < nodes.length; a++) {
        for (let b = a + 1; b < nodes.length; b++) expect(Math.hypot(nodes[a].x - nodes[b].x, nodes[a].y - nodes[b].y)).toBeGreaterThan(2 * radius);
      }
    }
  });

  test('each layer is centred from top to bottom, and its neurons are numbered from the top', () => {
    const { nodes } = layoutNetwork([2, 5, 1], box);
    for (const layer of [0, 1, 2]) {
      const ys = nodes.filter((node) => node.layer === layer).map((node) => node.y);
      expect((Math.min(...ys) + Math.max(...ys)) / 2).toBeCloseTo(box.height / 2, 6);
      expect(ys).toEqual([...ys].sort((a, b) => a - b));
    }
  });

  test('one line for every weight: from every circle of a layer to every circle of the next layer', () => {
    const { edges } = layoutNetwork([2, 4, 3, 1], box);
    expect(edges).toHaveLength(2 * 4 + 4 * 3 + 3 * 1);
    expect(edges.filter((edge) => edge.layer === 0)).toHaveLength(8);
    const first = edges.find((edge) => edge.layer === 1 && edge.from === 3 && edge.to === 2)!;
    expect(first.x1).toBeLessThan(first.x2);
  });

  test('an empty list, or a layer without neurons, gives an empty picture instead of an error', () => {
    expect(layoutNetwork([], box)).toEqual({ nodes: [], edges: [], radius: 0 });
    expect(layoutNetwork([2, 0, 1], box).nodes.every((node) => Number.isFinite(node.x) && Number.isFinite(node.y))).toBe(true);
  });
});

describe('the thickness of a line shows the size of its weight', () => {
  test('the biggest weight gets the thickest line, a weight of 0 the thinnest, and nothing is ever not a number', () => {
    expect(lineWidthOf(2, 2)).toBe(6);
    expect(lineWidthOf(-2, 2)).toBe(6);
    expect(lineWidthOf(0, 2)).toBe(0.75);
    expect(lineWidthOf(1, 2)).toBeGreaterThan(lineWidthOf(0.5, 2));
    expect(lineWidthOf(0, 0)).toBe(0.75);
    expect(lineWidthOf(NaN, 2)).toBe(0.75);
    expect(lineWidthOf(5, 2)).toBe(6); // never thicker than the thickest
  });
});
