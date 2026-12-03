// The drawing layers of a 2D graph that sit inside the clipped plot area, in the order they are drawn.
import type { Point } from '../../ml/linearRegression';
import { clamp, clipLineToBox, type Domain } from './geometry';
import { POINT_RADIUS } from './PlotMark';
import type { PlotArrow, PlotBar, PlotLine, PlotPath, PlotPoint, Scale } from './plotTypes';

const ARROW_HEAD_PX = 11;

type Scales = { xScale: Scale; yScale: Scale };

/** Bars stand on the line y = 0 and are drawn first, so lines and points stay visible on top. */
export function BarsLayer({ bars, xScale, yScale }: Scales & { bars: PlotBar[] }) {
  return bars.map((bar, i) => {
    const left = xScale(bar.x - bar.width / 2);
    const right = xScale(bar.x + bar.width / 2);
    const top = yScale(Math.max(0, bar.height));
    const bottom = yScale(Math.min(0, bar.height));
    if (![left, right, top, bottom].every(Number.isFinite)) return null;
    return (
      <rect
        key={`bar${i}`}
        className={`plot-bar series-${bar.series}${bar.faint ? ' is-faint' : ''}`}
        x={left}
        y={top}
        width={Math.max(0, right - left)}
        height={Math.max(0, bottom - top)}
      />
    );
  });
}

/** Errors: the up-down gap between each point and the line. */
export function ErrorsLayer({ line, points, yDomain, xScale, yScale }: Scales & { line?: PlotLine; points: PlotPoint[]; yDomain: Domain }) {
  if (!line) return null;
  return points.map((p, i) => {
    const predicted = line.w * p.x + line.b;
    if (!Number.isFinite(predicted)) return null;
    return <line key={`e${i}`} className="plot-error" x1={xScale(p.x)} x2={xScale(p.x)} y1={yScale(p.y)} y2={yScale(clamp(predicted, yDomain))} />;
  });
}

/** Straight lines, cut off at the edges of the graph. */
export function LinesLayer({ lines, xDomain, yDomain, xScale, yScale }: Scales & { lines: PlotLine[]; xDomain: Domain; yDomain: Domain }) {
  return lines.map((line) => {
    const segment = clipLineToBox(line, xDomain, yDomain);
    if (!segment) return null;
    return (
      <line
        key={line.id}
        className={`plot-line plot-line--${line.style}`}
        x1={xScale(segment[0].x)}
        y1={yScale(segment[0].y)}
        x2={xScale(segment[1].x)}
        y2={yScale(segment[1].y)}
      />
    );
  });
}

const px = (value: number) => Math.round(value * 100) / 100;

/** Paths: a pale outline first (on a colour map), so the path can be read on top of the colours. */
export function PathsLayer({ paths, withHalo, xScale, yScale }: Scales & { paths: PlotPath[]; withHalo: boolean }) {
  return paths.map((path) => {
    const shown: Point[] = [];
    const pairs: string[] = [];
    for (const p of path.points) {
      if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) break;
      const sx = xScale(p.x);
      const sy = yScale(p.y);
      if (!Number.isFinite(sx) || !Number.isFinite(sy)) break;
      shown.push(p);
      pairs.push(`${px(sx)},${px(sy)}`);
    }
    if (shown.length === 0) return null;
    const pixels = pairs.join(' ');
    const head = path.headIndex !== undefined ? shown[Math.min(path.headIndex, shown.length - 1)] : undefined;
    return (
      <g key={path.id} className={`plot-path series-${path.series}${path.thin ? ' is-thin' : ''}`}>
        {withHalo && <polyline className="plot-path-halo" points={pixels} />}
        <polyline className="plot-path-line" points={pixels} />
        {head && <circle className="plot-path-head" cx={px(xScale(head.x))} cy={px(yScale(head.y))} r={POINT_RADIUS + 1} />}
      </g>
    );
  });
}

/** Arrows with a filled head and an optional label past the tip. */
export function ArrowsLayer({ arrows, xScale, yScale }: Scales & { arrows: PlotArrow[] }) {
  return arrows.map((arrow) => {
    const x1 = xScale(arrow.from.x);
    const y1 = yScale(arrow.from.y);
    const x2 = xScale(arrow.to.x);
    const y2 = yScale(arrow.to.y);
    const length = Math.hypot(x2 - x1, y2 - y1);
    if (!Number.isFinite(length) || length < 1) return null;
    const ux = (x2 - x1) / length;
    const uy = (y2 - y1) / length;
    const head = Math.min(ARROW_HEAD_PX, length);
    const baseX = x2 - ux * head;
    const baseY = y2 - uy * head;
    const wing = head * 0.45;
    return (
      <g key={arrow.id} className={`plot-arrow series-${arrow.series}`}>
        <line x1={x1} y1={y1} x2={baseX} y2={baseY} />
        <polygon points={`${x2},${y2} ${baseX - uy * wing},${baseY + ux * wing} ${baseX + uy * wing},${baseY - ux * wing}`} />
        {arrow.label && (
          <text className="plot-arrow-label" x={x2 + ux * 10} y={y2 + uy * 10} textAnchor="middle" dominantBaseline="middle">
            {arrow.label}
          </text>
        )}
      </g>
    );
  });
}
