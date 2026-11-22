// Where the circles and lines of a network picture go. Pure numbers, so that it can be tested without a browser.

export type NetworkNode = { layer: number; index: number; x: number; y: number };
/** The line of one weight: from circle `from` of layer `layer` to circle `to` of the next layer. */
export type NetworkEdge = { layer: number; from: number; to: number; x1: number; y1: number; x2: number; y2: number };
export type NetworkLayout = { nodes: NetworkNode[]; edges: NetworkEdge[]; radius: number };

const MAX_RADIUS = 16;
const SIDE_SPACE = 60; // room for the names of the inputs on the left and for the output on the right
const THINNEST = 0.75;
const THICKEST = 6;

/** `sizes` lists the circles of every layer, the inputs first: [2, 4, 1]. */
export function layoutNetwork(sizes: number[], box: { width: number; height: number }): NetworkLayout {
  if (sizes.length === 0) return { nodes: [], edges: [], radius: 0 };
  const most = Math.max(1, ...sizes);
  // the circles of the fullest layer must fit below each other with a gap of half a circle
  const radius = Math.min(MAX_RADIUS, box.height / (most * 3));
  const gap = Math.min(3.5 * radius, (box.height - 2 * radius - 2) / Math.max(1, most - 1)); // 1 px of air at the top and the bottom
  const xOf = (layer: number) => (sizes.length === 1 ? box.width / 2 : SIDE_SPACE + ((box.width - 2 * SIDE_SPACE) * layer) / (sizes.length - 1));

  const nodes: NetworkNode[] = [];
  sizes.forEach((count, layer) => {
    for (let index = 0; index < count; index++) nodes.push({ layer, index, x: xOf(layer), y: box.height / 2 + (index - (count - 1) / 2) * gap });
  });

  const edges: NetworkEdge[] = [];
  for (let layer = 0; layer + 1 < sizes.length; layer++) {
    const from = nodes.filter((node) => node.layer === layer);
    const to = nodes.filter((node) => node.layer === layer + 1);
    for (const a of from) for (const b of to) edges.push({ layer, from: a.index, to: b.index, x1: a.x, y1: a.y, x2: b.x, y2: b.y });
  }
  return { nodes, edges, radius };
}

/** The width of the line for one weight, when the biggest weight of the network (in size) is `biggest`. */
export function lineWidthOf(weight: number, biggest: number): number {
  if (!Number.isFinite(weight) || !(biggest > 0)) return THINNEST;
  return THINNEST + (THICKEST - THINNEST) * Math.min(1, Math.abs(weight) / biggest);
}
