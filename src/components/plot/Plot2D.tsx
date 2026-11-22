import { scaleLinear } from 'd3-scale';
import { useEffect, useId, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';
import type { Point } from '../../ml/linearRegression';
import { bandIndex, classColor, viridis } from './colors';
import { clamp, clipLineToBox, nearestPointIndex, type Domain } from './geometry';

export type PointShape = 'circle' | 'diamond' | 'square' | 'triangle' | 'triangle-down' | 'star' | 'cross';
export type PlotPoint = {
  x: number;
  y: number;
  /** 'added' = a point the learner clicked in (drawn as an orange diamond) */
  kind?: 'data' | 'added';
  /** colour number 0-5; without it the point has the normal dot colour */
  series?: number;
  shape?: PointShape;
  /** draws a ring around the point, to mark it out from the others (for example a support vector) */
  ring?: boolean;
};
/** A straight line y = w*x + b across the whole graph. */
export type PlotLine = { id: string; w: number; b: number; style: 'model' | 'best' | 'ghost'; label: string };
/** A path through a list of points: a curve, or the steps an optimizer took. */
export type PlotPath = {
  id: string;
  points: Point[];
  series: number;
  label: string;
  /** draw a dot at this position of the path (the current step) */
  headIndex?: number;
  thin?: boolean;
};
export type PlotArrow = { id: string; from: Point; to: Point; series: number; label?: string };
/** An upright bar that stands on the line y = 0: centred on x, `width` wide and `height` tall (in graph units). */
export type PlotBar = { x: number; width: number; height: number; series: number; faint?: boolean };
/**
 * A grid of values shown as colour. values[row][column]; row 0 is the bottom of the graph.
 * kind 'heights' (the default): the values are heights, drawn dark (low) to yellow (high).
 * kind 'classes': the values are group numbers, and each cell gets a pale tint of its group's colour.
 */
export type PlotHeatmap = { values: number[][]; scale?: 'linear' | 'log'; bands?: number; kind?: 'heights' | 'classes' };

type Props = {
  xDomain: Domain;
  yDomain: Domain;
  xLabel: string;
  yLabel: string;
  ariaLabel: string;
  points?: PlotPoint[];
  lines?: PlotLine[];
  paths?: PlotPath[];
  arrows?: PlotArrow[];
  bars?: PlotBar[];
  heatmap?: PlotHeatmap;
  /** id of the line whose errors (vertical gaps to each point) are drawn */
  showErrorsFor?: string;
  /** one unit left-right is drawn as long as one unit up-down (needed for vectors and angles) */
  lockAspect?: boolean;
  /** which points can be dragged; by default all of them (when onMovePoint is given) */
  movable?: number[];
  /** replaces the default "click to add / drag to move" text under the graph */
  hint?: string;
  onAddPoint?(p: Point): void;
  onMovePoint?(index: number, p: Point): void;
};

const DEFAULT_SIZE = { width: 640, height: 400 };
const CLICK_SLOP_PX = 4; // a press that moves less than this is a click, not a drag
const KEY_STEP = 0.01; // arrow keys move a point by 1% of the axis range
const TICK_COUNT = 6;
const POINT_RADIUS = 5.5;
const HIT_RADIUS = 16; // invisible, bigger target so a finger can grab a point
const DEFAULT_BANDS = 14;
const ARROW_HEAD_PX = 11;
const CLASS_TINT_ALPHA = 70; // out of 255
const RING_RADIUS = 11;

/** Follows the real pixel size of the box, so text in the graph stays readable at any width. */
function useBoxSize(ref: React.RefObject<HTMLDivElement | null>) {
  const [size, setSize] = useState(DEFAULT_SIZE);
  useEffect(() => {
    const box = ref.current;
    if (!box || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      if (width > 0 && height > 0) setSize({ width, height });
    });
    observer.observe(box);
    return () => observer.disconnect();
  }, [ref]);
  return size;
}

function Mark({ shape, cx, cy }: { shape: PointShape; cx: number; cy: number }) {
  const r = POINT_RADIUS;
  switch (shape) {
    case 'diamond':
      return <rect className="plot-mark" x={cx - r} y={cy - r} width={r * 2} height={r * 2} transform={`rotate(45 ${cx} ${cy})`} />;
    case 'square':
      return <rect className="plot-mark" x={cx - r} y={cy - r} width={r * 2} height={r * 2} />;
    case 'triangle':
      return <polygon className="plot-mark" points={`${cx},${cy - r * 1.25} ${cx - r * 1.15},${cy + r * 0.85} ${cx + r * 1.15},${cy + r * 0.85}`} />;
    case 'triangle-down':
      return <polygon className="plot-mark" points={`${cx},${cy + r * 1.25} ${cx - r * 1.15},${cy - r * 0.85} ${cx + r * 1.15},${cy - r * 0.85}`} />;
    case 'star': {
      // five long points and five short ones, starting at the top
      const corners = Array.from({ length: 10 }, (_, i) => {
        const reach = i % 2 === 0 ? r * 1.5 : r * 0.62;
        const angle = (Math.PI * i) / 5 - Math.PI / 2;
        return `${(cx + reach * Math.cos(angle)).toFixed(2)},${(cy + reach * Math.sin(angle)).toFixed(2)}`;
      });
      return <polygon className="plot-mark" points={corners.join(' ')} />;
    }
    case 'cross':
      return (
        <path
          className="plot-mark plot-mark--cross"
          d={`M${cx - r},${cy - r} L${cx + r},${cy + r} M${cx - r},${cy + r} L${cx + r},${cy - r}`}
        />
      );
    default:
      return <circle className="plot-mark" cx={cx} cy={cy} r={r} />;
  }
}

function LegendItem({ children, swatch }: { children: ReactNode; swatch: ReactNode }) {
  return (
    <li>
      <svg width="34" height="12" aria-hidden="true">
        {swatch}
      </svg>
      {children}
    </li>
  );
}

export function Plot2D(props: Props) {
  const { xDomain, xLabel, yLabel, ariaLabel, points = [], lines = [], paths = [], arrows = [], bars = [], heatmap } = props;
  const { showErrorsFor, lockAspect, movable, hint, onAddPoint, onMovePoint } = props;
  const clipId = useId();
  const boxRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const { width, height } = useBoxSize(boxRef);
  const [selected, setSelected] = useState(0);
  const drag = useRef<{ index: number } | null>(null);
  const press = useRef<{ x: number; y: number } | null>(null);
  const focusAfterRender = useRef(false);

  const margin = { top: 12, right: 14, bottom: 44, left: width < 420 ? 42 : 54 };
  const plotWidth = Math.max(1, width - margin.left - margin.right);
  const plotHeight = Math.max(1, height - margin.top - margin.bottom);

  // With a locked aspect, the up-down range is widened or narrowed around its middle
  // until one unit is the same number of pixels in both directions.
  let yDomain = props.yDomain;
  if (lockAspect) {
    const middle = (yDomain[0] + yDomain[1]) / 2;
    const half = ((xDomain[1] - xDomain[0]) * plotHeight) / plotWidth / 2;
    yDomain = [middle - half, middle + half];
  }

  const xScale = scaleLinear().domain(xDomain).range([margin.left, margin.left + plotWidth]);
  const yScale = scaleLinear().domain(yDomain).range([margin.top + plotHeight, margin.top]);
  const xFormat = xScale.tickFormat(TICK_COUNT);
  const yFormat = yScale.tickFormat(TICK_COUNT);

  const movableIndexes = onMovePoint ? (movable ?? points.map((_, i) => i)) : [];
  const canMove = (index: number) => movableIndexes.includes(index);
  const focusIndex = movableIndexes.includes(selected) ? selected : movableIndexes[0];

  useEffect(() => {
    if (!focusAfterRender.current) return;
    focusAfterRender.current = false;
    svgRef.current?.querySelector<SVGGElement>(`[data-index="${focusIndex}"]`)?.focus();
  });

  // Draw the colour map. Each cell of the grid becomes one pixel; the browser stretches it smoothly.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !heatmap || heatmap.values.length === 0) return;
    const rows = heatmap.values.length;
    const cols = heatmap.values[0].length;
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
      for (let col = 0; col < cols; col++) {
        const value = heatmap.values[row][col];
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
  }, [heatmap]);

  function toData(event: PointerEvent): Point {
    const rect = svgRef.current!.getBoundingClientRect();
    return {
      x: clamp(xScale.invert(event.clientX - rect.left), xDomain),
      y: clamp(yScale.invert(event.clientY - rect.top), yDomain),
    };
  }

  function isInsidePlotArea(event: PointerEvent): boolean {
    const rect = svgRef.current!.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const py = event.clientY - rect.top;
    return px >= margin.left && px <= margin.left + plotWidth && py >= margin.top && py <= margin.top + plotHeight;
  }

  function onPointerDown(event: PointerEvent<SVGSVGElement>) {
    if (event.button !== 0) return; // only the main mouse button (a finger or pen also counts as the main button)
    const rect = svgRef.current!.getBoundingClientRect();
    const pressed = { x: event.clientX - rect.left, y: event.clientY - rect.top };
    const onScreen = movableIndexes.map((i) => ({ x: xScale(points[i].x), y: yScale(points[i].y) }));
    const nearest = nearestPointIndex(onScreen, pressed, HIT_RADIUS);
    if (nearest !== null) {
      const index = movableIndexes[nearest];
      drag.current = { index };
      setSelected(index);
      event.currentTarget.setPointerCapture(event.pointerId);
      event.preventDefault();
    } else {
      press.current = { x: event.clientX, y: event.clientY };
    }
  }

  function onPointerMove(event: PointerEvent<SVGSVGElement>) {
    if (drag.current) onMovePoint?.(drag.current.index, toData(event));
  }

  function onPointerUp(event: PointerEvent<SVGSVGElement>) {
    if (drag.current) {
      drag.current = null;
      return;
    }
    const start = press.current;
    press.current = null;
    if (!start || !onAddPoint) return;
    const moved = Math.hypot(event.clientX - start.x, event.clientY - start.y);
    if (moved < CLICK_SLOP_PX && isInsidePlotArea(event)) onAddPoint(toData(event));
  }

  function onPointerCancel() {
    drag.current = null;
    press.current = null;
  }

  function onPointKeyDown(event: KeyboardEvent, index: number) {
    if (event.ctrlKey || event.metaKey || event.altKey) return; // leave browser shortcuts such as Ctrl+P alone
    const point = points[index];
    const dx = (xDomain[1] - xDomain[0]) * KEY_STEP;
    const dy = (yDomain[1] - yDomain[0]) * KEY_STEP;
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [-dx, 0],
      ArrowRight: [dx, 0],
      ArrowUp: [0, dy],
      ArrowDown: [0, -dy],
    };
    const key = event.key.toLowerCase();
    if (moves[event.key]) {
      const [mx, my] = moves[event.key];
      onMovePoint?.(index, { x: clamp(point.x + mx, xDomain), y: clamp(point.y + my, yDomain) });
    } else if ((key === 'n' || key === 'p') && movableIndexes.length > 1) {
      const position = movableIndexes.indexOf(index);
      const step = key === 'n' ? 1 : -1;
      setSelected(movableIndexes[(position + step + movableIndexes.length) % movableIndexes.length]);
      focusAfterRender.current = true;
    } else return;
    event.preventDefault();
  }

  const errorLine = lines.find((line) => line.id === showErrorsFor);
  const hasAdded = points.some((p) => p.kind === 'added');
  const defaultHint = [
    onAddPoint ? 'Click on the graph to add a point.' : '',
    movableIndexes.length > 0 ? 'Drag a point to move it. With a keyboard: press N or P to pick a point, then the arrow keys to move it.' : '',
  ]
    .filter(Boolean)
    .join(' ');
  const shownHint = hint ?? defaultHint;

  const toPixels = (p: Point) => `${xScale(p.x)},${yScale(p.y)}`;
  /** The part of a path before the first point that is not a real number. */
  const drawable = (path: PlotPath) => {
    const stop = path.points.findIndex((p) => !Number.isFinite(p.x) || !Number.isFinite(p.y));
    return stop === -1 ? path.points : path.points.slice(0, stop);
  };

  return (
    <div className="plot2d">
      <div className="plot2d-box" ref={boxRef}>
        {heatmap && (
          <canvas
            ref={canvasRef}
            className="plot-heat"
            aria-hidden="true"
            // sized from the box, not in fixed pixels, so it is right even before the box has been measured
            style={{
              left: margin.left,
              top: margin.top,
              width: `calc(100% - ${margin.left + margin.right}px)`,
              height: `calc(100% - ${margin.top + margin.bottom}px)`,
            }}
          />
        )}
        <svg
          ref={svgRef}
          width={width}
          height={height}
          viewBox={`0 0 ${width} ${height}`}
          role="group"
          aria-label={ariaLabel}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerCancel}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={margin.left} y={margin.top} width={plotWidth} height={plotHeight} />
            </clipPath>
          </defs>

          {/* grid and tick labels */}
          {xScale.ticks(TICK_COUNT).map((tick) => (
            <g key={`x${tick}`}>
              {!heatmap && <line className="plot-grid" x1={xScale(tick)} x2={xScale(tick)} y1={margin.top} y2={margin.top + plotHeight} />}
              <text className="plot-tick" x={xScale(tick)} y={margin.top + plotHeight + 16} textAnchor="middle">
                {xFormat(tick)}
              </text>
            </g>
          ))}
          {yScale.ticks(TICK_COUNT).map((tick) => (
            <g key={`y${tick}`}>
              {!heatmap && <line className="plot-grid" x1={margin.left} x2={margin.left + plotWidth} y1={yScale(tick)} y2={yScale(tick)} />}
              <text className="plot-tick" x={margin.left - 7} y={yScale(tick)} textAnchor="end" dominantBaseline="middle">
                {yFormat(tick)}
              </text>
            </g>
          ))}
          <rect className="plot-frame" x={margin.left} y={margin.top} width={plotWidth} height={plotHeight} />
          <text className="plot-axis-label" x={margin.left + plotWidth / 2} y={height - 6} textAnchor="middle">
            {xLabel}
          </text>
          <text className="plot-axis-label" transform={`translate(13 ${margin.top + plotHeight / 2}) rotate(-90)`} textAnchor="middle">
            {yLabel}
          </text>

          <g clipPath={`url(#${clipId})`}>
            {/* bars stand on the line y = 0 and are drawn first, so lines and points stay visible on top */}
            {bars.map((bar, i) => {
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
            })}

            {/* errors: the up-down gap between each point and the line */}
            {errorLine &&
              points.map((p, i) => {
                const predicted = errorLine.w * p.x + errorLine.b;
                if (!Number.isFinite(predicted)) return null;
                return <line key={`e${i}`} className="plot-error" x1={xScale(p.x)} x2={xScale(p.x)} y1={yScale(p.y)} y2={yScale(clamp(predicted, yDomain))} />;
              })}

            {/* straight lines */}
            {lines.map((line) => {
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
            })}

            {/* paths: a pale outline first, so the path can be read on top of a colour map */}
            {paths.map((path) => {
              const shown = drawable(path);
              if (shown.length === 0) return null;
              const pixels = shown.map(toPixels).join(' ');
              const head = path.headIndex !== undefined ? shown[Math.min(path.headIndex, shown.length - 1)] : undefined;
              return (
                <g key={path.id} className={`plot-path series-${path.series}${path.thin ? ' is-thin' : ''}`}>
                  {heatmap && <polyline className="plot-path-halo" points={pixels} />}
                  <polyline className="plot-path-line" points={pixels} />
                  {head && <circle className="plot-path-head" cx={xScale(head.x)} cy={yScale(head.y)} r={POINT_RADIUS + 1} />}
                </g>
              );
            })}

            {/* arrows */}
            {arrows.map((arrow) => {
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
            })}
          </g>

          {/* points */}
          {points.map((p, i) => {
            const cx = xScale(p.x);
            const cy = yScale(p.y);
            if (!Number.isFinite(cx) || !Number.isFinite(cy)) return null;
            const movableHere = canMove(i);
            const shape = p.shape ?? (p.kind === 'added' ? 'diamond' : 'circle');
            const classes = [
              'plot-point',
              `plot-point--${p.kind ?? 'data'}`,
              p.series !== undefined ? `series-${p.series}` : '',
              movableHere ? 'is-movable' : '',
            ];
            return (
              <g
                key={i}
                data-index={i}
                className={classes.filter(Boolean).join(' ')}
                tabIndex={movableHere && i === focusIndex ? 0 : -1}
                role={movableHere ? 'button' : undefined}
                aria-label={movableHere ? `Point ${i + 1} of ${points.length}: ${xLabel} ${p.x.toFixed(2)}, ${yLabel} ${p.y.toFixed(2)}` : undefined}
                onKeyDown={movableHere ? (event) => onPointKeyDown(event, i) : undefined}
              >
                {movableHere && <circle className="plot-hit" cx={cx} cy={cy} r={HIT_RADIUS} />}
                {p.ring && <circle className="plot-ring" cx={cx} cy={cy} r={RING_RADIUS} />}
                <Mark shape={shape} cx={cx} cy={cy} />
              </g>
            );
          })}
        </svg>
      </div>

      <ul className="plot-legend">
        {lines.map((line) => (
          <LegendItem key={line.id} swatch={<line className={`plot-line plot-line--${line.style}`} x1="1" y1="6" x2="33" y2="6" />}>
            {line.label}
          </LegendItem>
        ))}
        {paths
          .filter((path) => path.label)
          .map((path) => (
            <LegendItem
              key={path.id}
              swatch={
                <g className={`plot-path series-${path.series}`}>
                  <line className="plot-path-line" x1="1" y1="6" x2="33" y2="6" />
                </g>
              }
            >
              {path.label}
            </LegendItem>
          ))}
        {hasAdded && (
          <LegendItem swatch={<rect className="plot-legend-added" x="13" y="2" width="8" height="8" transform="rotate(45 17 6)" />}>
            Points you added
          </LegendItem>
        )}
      </ul>
      {shownHint && <p className="plot-hint">{shownHint}</p>}
    </div>
  );
}
