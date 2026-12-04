import { describe, expect, it } from 'vitest';
import { canExportPlayground, pngFilenameFor } from '../../src/components/plot/exportPlotPng';

describe('exportPlotPng helpers', () => {
  it('sanitizes playground titles into clean .png filenames', () => {
    expect(pngFilenameFor('Averages turn bell-shaped as samples grow')).toBe('averages-turn-bell-shaped-as-samples-grow.png');
    expect(pngFilenameFor('   ')).toBe('mleasy-graph.png');
  });

  it('detects whether a playground root holds an exportable plot element', () => {
    expect(canExportPlayground(null)).toBe(false);
    const withPlot = { querySelector: (sel: string) => (sel.includes('.plot2d-box svg') ? {} : null) } as unknown as HTMLElement;
    const tableOnly = { querySelector: () => null } as unknown as HTMLElement;
    expect(canExportPlayground(withPlot)).toBe(true);
    expect(canExportPlayground(tableOnly)).toBe(false);
  });
});
