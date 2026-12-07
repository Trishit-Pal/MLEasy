import { bandIndex, classColor, viridis } from './colors';
import type { PlotHeatmap } from './plotTypes';

const DEFAULT_BANDS = 14;
const CLASS_TINT_ALPHA = 70; // out of 255

/** Draws the colour map. Each cell of the grid becomes one pixel; the browser stretches it smoothly. */
export function paintHeatmap(canvas: HTMLCanvasElement, heatmap: PlotHeatmap): void {
  const firstRow = heatmap.values[0];
  if (!firstRow || firstRow.length === 0) return;
  const rows = heatmap.values.length;
  const cols = firstRow.length;
  canvas.width = cols;
  canvas.height = rows;
  const context = canvas.getContext('2d');
  if (!context) return;

  const finite = heatmap.values.flat().filter(Number.isFinite);
  const min = Math.min(...finite);
  const max = Math.max(...finite);
  const bands = heatmap.bands ?? DEFAULT_BANDS;
  const image = context.createImageData(cols, rows);
  const isClasses = heatmap.kind === 'classes';
  for (let row = 0; row < rows; row++) {
    const rowData = heatmap.values[row];
    if (!rowData) continue;
    for (let col = 0; col < cols; col++) {
      const value = rowData[col];
      if (value === undefined) continue;
      const band = bandIndex(value, min, max, bands, heatmap.scale ?? 'linear');
      const [r, g, b] = isClasses ? classColor(value) : viridis(band / Math.max(1, bands - 1));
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
