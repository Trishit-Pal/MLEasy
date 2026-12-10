import { bandIndex, classColor, viridis } from './colors';
import type { PlotHeatmap } from './plotTypes';

const DEFAULT_BANDS = 14;
const CLASS_TINT_ALPHA = 70; // out of 255

/** Draws the colour map. Each cell of the grid becomes one pixel; the browser stretches it smoothly. */
export function paintHeatmap(canvas: HTMLCanvasElement, heatmap: PlotHeatmap, dark = false): void {
  const firstRow = heatmap.values[0];
  if (!firstRow || firstRow.length === 0) return;
  const rows = heatmap.values.length;
  const cols = firstRow.length;
  canvas.width = cols;
  canvas.height = rows;
  const context = canvas.getContext('2d');
  if (!context) return;

  const isClasses = heatmap.kind === 'classes';
  let min = Infinity;
  let max = -Infinity;
  if (!isClasses) {
    for (let r = 0; r < rows; r++) {
      const rowData = heatmap.values[r];
      if (!rowData) continue;
      for (let c = 0; c < cols; c++) {
        const v = rowData[c];
        if (v !== undefined && Number.isFinite(v)) {
          if (v < min) min = v;
          if (v > max) max = v;
        }
      }
    }
  }

  const bands = heatmap.bands ?? DEFAULT_BANDS;
  const scale = heatmap.scale ?? 'linear';
  const denom = Math.max(1, bands - 1);
  const image = context.createImageData(cols, rows);

  for (let row = 0; row < rows; row++) {
    const rowData = heatmap.values[row];
    if (!rowData) continue;
    for (let col = 0; col < cols; col++) {
      const value = rowData[col];
      if (value === undefined) continue;
      const [r, g, b] = isClasses
        ? classColor(value, dark)
        : viridis(bandIndex(value, min, max, bands, scale) / denom);
      const offset = ((rows - 1 - row) * cols + col) * 4; // row 0 is the bottom of the graph
      image.data[offset] = r;
      image.data[offset + 1] = g;
      image.data[offset + 2] = b;
      // a pale tint lets the page background show through; a cell without a class (-1) stays clear
      image.data[offset + 3] = !isClasses ? 255 : value >= 0 ? CLASS_TINT_ALPHA : 0;
    }
  }
  context.putImageData(image, 0, 0);
}
