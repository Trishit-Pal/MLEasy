const SVG_STYLE_PROPS = [
  'fill',
  'fill-opacity',
  'stroke',
  'stroke-opacity',
  'stroke-width',
  'stroke-dasharray',
  'stroke-linecap',
  'stroke-linejoin',
  'font-family',
  'font-size',
  'font-weight',
  'font-variant-numeric',
  'paint-order',
  'text-anchor',
  'dominant-baseline',
  'opacity',
] as const;

export type SurfaceImageExporter = (width: number, height: number) => Promise<string>;

const surfaceExporters = new WeakMap<HTMLElement, SurfaceImageExporter>();

/** Registers a live 3D plot exporter (`Plotly.toImage`) so WebGL buffers with `preserveDrawingBuffer: false` export cleanly. */
export function registerSurfaceExporter(element: HTMLElement, exporter: SurfaceImageExporter): () => void {
  surfaceExporters.set(element, exporter);
  return () => {
    if (surfaceExporters.get(element) === exporter) {
      surfaceExporters.delete(element);
    }
  };
}

export function pngFilenameFor(title: string): string {
  const slug = title
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return `${slug || 'mleasy-graph'}.png`;
}

/** True when a playground holds at least one 2D SVG diagram/plot, region thumbnail or 3D surface that can be saved as an image. */
export function canExportPlayground(root: HTMLElement | null): boolean {
  if (!root) return false;
  return Boolean(
    root.querySelector(
      '.plot2d-box svg, .tree-diagram svg, svg.neuron-diagram, svg.network-diagram, svg.backprop-diagram, .surface3d, .region-thumb canvas',
    ),
  );
}

/** Clones an SVG element and copies resolved computed styles inline so it renders standalone outside the document. */
export function serializeStyledSvg(svg: SVGSVGElement): { xml: string; width: number; height: number } {
  const rect = svg.getBoundingClientRect();
  const width = Math.max(1, Math.round(rect.width || Number(svg.getAttribute('width')) || 640));
  const height = Math.max(1, Math.round(rect.height || Number(svg.getAttribute('height')) || 400));

  const clone = svg.cloneNode(true) as SVGSVGElement;
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('width', String(width));
  clone.setAttribute('height', String(height));
  if (!clone.getAttribute('viewBox')) {
    clone.setAttribute('viewBox', `0 0 ${width} ${height}`);
  }

  const originals = [svg, ...svg.querySelectorAll('*')];
  const clones = [clone, ...clone.querySelectorAll('*')];

  for (let i = 0; i < originals.length; i++) {
    const src = originals[i]!;
    const dst = clones[i] as SVGElement | HTMLElement | undefined;
    if (!dst || typeof window.getComputedStyle !== 'function') continue;
    const computed = window.getComputedStyle(src);
    const parts: string[] = [];
    for (const prop of SVG_STYLE_PROPS) {
      const val = computed.getPropertyValue(prop);
      if (val) parts.push(`${prop}:${val}`);
    }
    if (parts.length > 0) {
      const existing = dst.getAttribute('style');
      dst.setAttribute('style', existing ? `${parts.join(';')};${existing}` : parts.join(';'));
    }
  }

  const xml = new XMLSerializer().serializeToString(clone);
  return { xml, width, height };
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not decode graph image'));
    img.src = src;
  });
}

type PanelRender = {
  heading?: string;
  width: number;
  height: number;
  draw(ctx: CanvasRenderingContext2D, x: number, y: number): void;
  legends: string[];
};

async function collectPanels(root: HTMLElement): Promise<PanelRender[]> {
  const candidates = [
    ...root.querySelectorAll<HTMLElement>(
      '.plot2d, .tree-diagram, .surface3d, .region-thumbs, svg.neuron-diagram, svg.network-diagram, svg.backprop-diagram',
    ),
  ];
  const panels: PanelRender[] = [];

  for (const el of candidates) {
    if (el.closest('[hidden]')) continue;
    const panelHeading = el.closest('.playground-panel')?.querySelector('h4')?.textContent?.trim();

    if (el.classList.contains('plot2d')) {
      const svg = el.querySelector<SVGSVGElement>('.plot2d-box svg');
      if (!svg) continue;
      const heat = el.querySelector<HTMLCanvasElement>('canvas.plot-heat');
      const svgBox = svg.getBoundingClientRect();
      const heatBox = heat?.getBoundingClientRect();
      const { xml, width, height } = serializeStyledSvg(svg);
      const img = await loadImage(`data:image/svg+xml;charset=utf-8,${encodeURIComponent(xml)}`);
      const legends = [...el.querySelectorAll('.plot-legend li')].map((li) => li.textContent?.trim() ?? '').filter(Boolean);

      panels.push({
        heading: panelHeading,
        width,
        height,
        legends,
        draw(ctx, x, y) {
          if (heat && heatBox && svgBox.width > 0 && svgBox.height > 0) {
            const hx = x + (heatBox.left - svgBox.left);
            const hy = y + (heatBox.top - svgBox.top);
            ctx.drawImage(heat, hx, hy, heatBox.width, heatBox.height);
          }
          ctx.drawImage(img, x, y, width, height);
        },
      });
      continue;
    }

    if (el.classList.contains('surface3d')) {
      const rect = el.getBoundingClientRect();
      const width = Math.max(1, Math.round(rect.width || 640));
      const height = Math.max(1, Math.round(rect.height || 440));
      const plotEl = el.querySelector<HTMLElement>('.surface3d-plot:not([hidden])');
      const glCanvas = plotEl?.querySelector<HTMLCanvasElement>('canvas') ?? null;
      const stillImg = el.querySelector<HTMLImageElement>('.surface3d-still img');

      const exporter = plotEl ? surfaceExporters.get(plotEl) : undefined;
      if (exporter) {
        try {
          const dataUrl = await exporter(width, height);
          const img = await loadImage(dataUrl);
          panels.push({
            heading: panelHeading,
            width,
            height,
            legends: [],
            draw(ctx, x, y) {
              ctx.drawImage(img, x, y, width, height);
            },
          });
          continue;
        } catch {
          // Fall back to direct canvas/still capture if Plotly export fails.
        }
      }

      if (glCanvas && glCanvas.width > 0 && glCanvas.height > 0) {
        panels.push({
          heading: panelHeading,
          width,
          height,
          legends: [],
          draw(ctx, x, y) {
            ctx.drawImage(glCanvas, x, y, width, height);
          },
        });
      } else if (stillImg && stillImg.complete && stillImg.naturalWidth > 0) {
        panels.push({
          heading: panelHeading,
          width,
          height,
          legends: [],
          draw(ctx, x, y) {
            ctx.drawImage(stillImg, x, y, width, height);
          },
        });
      }
      continue;
    }

    if (el.classList.contains('region-thumbs')) {
      const thumbs = [...el.querySelectorAll<HTMLElement>('.region-thumb')];
      const items = thumbs
        .map((thumb) => ({
          canvas: thumb.querySelector<HTMLCanvasElement>('canvas'),
          caption: thumb.querySelector('figcaption')?.textContent?.trim() ?? '',
        }))
        .filter((item): item is { canvas: HTMLCanvasElement; caption: string } => Boolean(item.canvas && item.canvas.width > 0));
      if (items.length > 0) {
        const thumbSize = 84;
        const cellGap = 12;
        const perRow = Math.max(1, Math.min(items.length, 5));
        const rows = Math.ceil(items.length / perRow);
        const width = perRow * thumbSize + (perRow - 1) * cellGap;
        const height = rows * (thumbSize + 18) + (rows - 1) * 8;
        panels.push({
          heading: panelHeading,
          width,
          height,
          legends: items.map((i) => i.caption).filter(Boolean),
          draw(ctx, x, y) {
            items.forEach((item, idx) => {
              const col = idx % perRow;
              const row = Math.floor(idx / perRow);
              const tx = x + col * (thumbSize + cellGap);
              const ty = y + row * (thumbSize + 26);
              ctx.drawImage(item.canvas, tx, ty, thumbSize, thumbSize);
            });
          },
        });
      }
      continue;
    }

    const svg = el instanceof SVGSVGElement ? el : el.querySelector<SVGSVGElement>('svg');
    if (svg) {
      const { xml, width, height } = serializeStyledSvg(svg);
      const img = await loadImage(`data:image/svg+xml;charset=utf-8,${encodeURIComponent(xml)}`);
      panels.push({
        heading: panelHeading,
        width,
        height,
        legends: [],
        draw(ctx, x, y) {
          ctx.drawImage(img, x, y, width, height);
        },
      });
    }
  }

  return panels;
}

/** Renders the plots inside `root` onto a 2x high-DPI PNG with active theme colours and triggers a download. */
export async function exportPlaygroundPng(root: HTMLElement, title: string): Promise<boolean> {
  const panels = await collectPanels(root);
  if (panels.length === 0) return false;

  const rootStyles = window.getComputedStyle(document.documentElement);
  const bg = rootStyles.getPropertyValue('--bg').trim() || '#ffffff';
  const text = rootStyles.getPropertyValue('--text').trim() || '#14181f';
  const muted = rootStyles.getPropertyValue('--muted').trim() || '#47505e';
  const font = rootStyles.getPropertyValue('--font').trim() || 'system-ui, sans-serif';

  const pad = 20;
  const titleHeight = 30;
  const gap = 18;
  const contentWidth = Math.max(480, ...panels.map((p) => p.width));
  let totalHeight = pad + titleHeight;

  for (const panel of panels) {
    if (panel.heading) totalHeight += 22;
    totalHeight += panel.height;
    if (panel.legends.length > 0) totalHeight += 22;
    totalHeight += gap;
  }
  totalHeight += pad - gap;

  const scale = 2;
  const canvas = document.createElement('canvas');
  canvas.width = (contentWidth + pad * 2) * scale;
  canvas.height = Math.max(120, totalHeight) * scale;
  const ctx = canvas.getContext('2d');
  if (!ctx) return false;

  ctx.scale(scale, scale);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, contentWidth + pad * 2, totalHeight);

  ctx.fillStyle = text;
  ctx.font = `700 16px ${font}`;
  ctx.textBaseline = 'top';
  ctx.fillText(title, pad, pad, contentWidth);

  let cursorY = pad + titleHeight;
  for (const panel of panels) {
    if (panel.heading) {
      ctx.fillStyle = text;
      ctx.font = `600 14px ${font}`;
      ctx.fillText(panel.heading, pad, cursorY, contentWidth);
      cursorY += 22;
    }
    const offsetX = pad + Math.max(0, Math.round((contentWidth - panel.width) / 2));
    panel.draw(ctx, offsetX, cursorY);
    cursorY += panel.height;

    if (panel.legends.length > 0) {
      ctx.fillStyle = muted;
      ctx.font = `400 12px ${font}`;
      ctx.fillText(panel.legends.join('   ·   '), pad, cursorY + 5, contentWidth);
      cursorY += 22;
    }
    cursorY += gap;
  }

  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
  if (!blob) return false;

  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = pngFilenameFor(title);
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  return true;
}
