import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, test } from 'vitest';
import { Plot2D } from '../../src/components/plot/Plot2D';
import type { Plot2DProps } from '../../src/components/plot/plotTypes';

// One graph with two movable points, drawn on the server as the page does before its scripts run.
const graph = (extra: Partial<Plot2DProps>) =>
  renderToStaticMarkup(
    createElement(Plot2D, {
      xDomain: [0, 10],
      yDomain: [0, 10],
      xLabel: 'minutes',
      yLabel: 'height',
      ariaLabel: 'test graph',
      points: [
        { x: 2, y: 4 },
        { x: 6, y: 4 },
      ],
      onMovePoint: () => {},
      ...extra,
    }),
  );
// The numbers up the side are the tick texts anchored at their end; the numbers along the bottom are centred.
const yTickCount = (html: string) => (html.match(/class="plot-tick"[^>]*text-anchor="end"/g) ?? []).length;

describe('Plot2D: showYTicks', () => {
  test('by default a graph has numbers up the side, and a point is named by both of its values', () => {
    const html = graph({});
    expect(yTickCount(html)).toBeGreaterThan(0);
    expect(html).toContain('aria-label="Point 1 of 2: minutes 2.00, height 4.00"');
  });

  test('showYTicks={false} leaves out the numbers and the grid up the side, and names a point by its left-right value only', () => {
    const shown = graph({});
    const hidden = graph({ showYTicks: false });
    expect(yTickCount(hidden)).toBe(0);
    const gridLines = (html: string) => (html.match(/class="plot-grid"/g) ?? []).length;
    expect(gridLines(hidden)).toBeLessThan(gridLines(shown));
    expect(hidden).toContain('aria-label="Point 1 of 2: minutes 2.00"');
    expect(hidden).not.toContain('height 4.00');
  });

  test('showYTicks={false} with an empty yLabel reclaims the left gutter (K4)', () => {
    const withLabel = graph({ showYTicks: false, yLabel: 'height' });
    const numberLine = graph({ showYTicks: false, yLabel: '' });
    expect(withLabel).toContain('<rect class="plot-frame" x="54"');
    expect(numberLine).toContain('<rect class="plot-frame" x="14"');
  });
});
