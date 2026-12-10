import { describe, expect, it } from 'vitest';
import { canExportPlayground, pngFilenameFor, registerSurfaceExporter } from '../../src/components/plot/exportPlotPng';

describe('exportPlotPng helpers', () => {
  it('sanitizes playground titles into clean .png filenames', () => {
    expect(pngFilenameFor('Averages turn bell-shaped as samples grow')).toBe('averages-turn-bell-shaped-as-samples-grow.png');
    expect(pngFilenameFor('   ')).toBe('mleasy-graph.png');
  });

  it('detects whether a playground root holds an exportable plot or region-thumb element', () => {
    expect(canExportPlayground(null)).toBe(false);
    const withPlot = { querySelector: (sel: string) => (sel.includes('.plot2d-box svg') ? {} : null) } as unknown as HTMLElement;
    const withThumb = { querySelector: (sel: string) => (sel.includes('.region-thumb canvas') ? {} : null) } as unknown as HTMLElement;
    const tableOnly = { querySelector: () => null } as unknown as HTMLElement;
    expect(canExportPlayground(withPlot)).toBe(true);
    expect(canExportPlayground(withThumb)).toBe(true);
    expect(canExportPlayground(tableOnly)).toBe(false);
  });

  it('registers and unregisters a live 3D surface exporter cleanly', async () => {
    const fakeEl = {} as HTMLElement;
    const unregister = registerSurfaceExporter(fakeEl, async (w, h) => `data:image/png;base64,${w}x${h}`);
    expect(typeof unregister).toBe('function');
    unregister();
  });
});
