import { describe, expect, test } from 'vitest';
import { classColor, viridis } from '../../src/components/plot/colors';
import { paintHeatmap } from '../../src/components/plot/paintHeatmap';
import type { PlotHeatmap } from '../../src/components/plot/plotTypes';

/**
 * A tiny stand-in for a canvas. The colour map is written pixel by pixel (createImageData + putImageData),
 * so the fake records the pixels that were put, as [red, green, blue, alpha] per cell, top row first.
 */
function fakeCanvas() {
  const puts: { pixels: number[][]; x: number; y: number }[] = [];
  const context = {
    createImageData(width: number, height: number) {
      return { width, height, data: new Uint8ClampedArray(width * height * 4) };
    },
    putImageData(image: { data: Uint8ClampedArray }, x: number, y: number) {
      const pixels: number[][] = [];
      for (let i = 0; i < image.data.length; i += 4) pixels.push([...image.data.slice(i, i + 4)]);
      puts.push({ pixels, x, y });
    },
  };
  const canvas = { width: 300, height: 150, getContext: (kind: string) => (kind === '2d' ? context : null) };
  return { canvas: canvas as unknown as HTMLCanvasElement, puts };
}

const rgba = (rgb: [number, number, number], alpha: number) => [...rgb, alpha];

describe('paintHeatmap: one pixel per grid cell', () => {
  test('a 2 x 2 map of heights: the canvas gets one pixel per cell, row 0 at the bottom, dark (low) to yellow (high)', () => {
    const { canvas, puts } = fakeCanvas();
    const heatmap: PlotHeatmap = { values: [[0, 1], [2, 3]], bands: 4 };
    paintHeatmap(canvas, heatmap);
    expect([canvas.width, canvas.height]).toEqual([2, 2]);
    expect(puts).toHaveLength(1);
    expect([puts[0].x, puts[0].y]).toEqual([0, 0]);
    // bands 0..3 of 4; the top row of the picture is the last row of values
    expect(puts[0].pixels).toEqual([
      rgba(viridis(2 / 3), 255),
      rgba(viridis(1), 255),
      rgba(viridis(0), 255),
      rgba(viridis(1 / 3), 255),
    ]);
    expect(puts[0].pixels[2]).toEqual([68, 1, 84, 255]);
    expect(puts[0].pixels[1]).toEqual([253, 231, 37, 255]);
  });

  test('a 2 x 2 map of classes: a pale tint of each group colour in light and dark mode, and (-1) stays clear', () => {
    const { canvas, puts } = fakeCanvas();
    paintHeatmap(canvas, { values: [[0, 1], [-1, 2]], kind: 'classes' });
    expect(puts[0].pixels).toEqual([
      rgba(classColor(-1), 0),
      rgba(classColor(2), 70),
      rgba(classColor(0), 70),
      rgba(classColor(1), 70),
    ]);
    expect(puts[0].pixels[3]).toEqual([213, 94, 0, 70]);

    const dark = fakeCanvas();
    paintHeatmap(dark.canvas, { values: [[0, 1], [-1, 2]], kind: 'classes' }, true);
    expect(dark.puts[0].pixels).toEqual([
      rgba(classColor(-1, true), 0),
      rgba(classColor(2, true), 70),
      rgba(classColor(0, true), 70),
      rgba(classColor(1, true), 70),
    ]);
    expect(dark.puts[0].pixels[3]).toEqual([255, 154, 77, 70]);
  });

  test('handles a 300 x 300 (90,000-cell) continuous grid without overflowing the JS call stack', () => {
    const { canvas, puts } = fakeCanvas();
    const values = Array.from({ length: 300 }, (_, r) => Array.from({ length: 300 }, (__, c) => r * 300 + c));
    paintHeatmap(canvas, { values });
    expect([canvas.width, canvas.height]).toEqual([300, 300]);
    expect(puts).toHaveLength(1);
    expect(puts[0].pixels).toHaveLength(90_000);
  });

  test('a log scale gives more bands to small values than the linear scale', () => {
    const values = [[0, 1], [10, 100]];
    const linear = fakeCanvas();
    paintHeatmap(linear.canvas, { values, bands: 4 });
    const log = fakeCanvas();
    paintHeatmap(log.canvas, { values, bands: 4, scale: 'log' });
    // linear: 10 is still in the lowest band; log: 10 is in band 2 of 0..3
    expect(linear.puts[0].pixels[0]).toEqual(rgba(viridis(0), 255));
    expect(log.puts[0].pixels[0]).toEqual(rgba(viridis(2 / 3), 255));
    expect(log.puts[0].pixels[1]).toEqual(rgba(viridis(1), 255));
    expect(log.puts[0].pixels.slice(2)).toEqual([rgba(viridis(0), 255), rgba(viridis(0), 255)]);
  });

  test('values that are not numbers do not spoil the range, and an empty map paints nothing', () => {
    const { canvas, puts } = fakeCanvas();
    paintHeatmap(canvas, { values: [[NaN, 0], [Infinity, 13]] });
    // the default of 14 bands: 13 is band 13 (the top) and Infinity counts as the top; 0 and NaN fall into band 0
    expect(puts[0].pixels.map((p) => p.slice(0, 3))).toEqual([viridis(1), viridis(1), viridis(0), viridis(0)]);

    const empty = fakeCanvas();
    paintHeatmap(empty.canvas, { values: [] });
    expect(empty.puts).toHaveLength(0);
    expect([empty.canvas.width, empty.canvas.height]).toEqual([300, 150]);
  });
});
