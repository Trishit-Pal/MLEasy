import { scaleLinear } from 'd3-scale';
import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import type { Point } from '../../ml/linearRegression';
import { clamp, clipLineToBox, nearestPointIndex, type Domain } from './geometry';

export type PlotPoint = { x: number; y: number; kind?: 'data' | 'added' };
export type PlotLine = { id: string; w: number; b: number; style: 'model' | 'best' | 'ghost'; label: string };

type Props = {
  xDomain: Domain;
  yDomain: Domain;
  xLabel: string;
  yLabel: string;
  ariaLabel: string;
  points: PlotPoint[];
  lines: PlotLine[];
  /** id of the line whose errors (vertical gaps to each point) are drawn */
  showErrorsFor?: string;
  onAddPoint?(p: Point): void;
  onMovePoint?(index: number, p: Point): void;
};

const DEFAULT_SIZE = { width: 640, height: 400 };
const CLICK_SLOP_PX = 4; // a press that moves less than this is a click, not a drag
const KEY_STEP = 0.01; // arrow keys move a point by 1% of the axis range
const TICK_COUNT = 6;
const POINT_RADIUS = 5.5;
const HIT_RADIUS = 16; // invisible, bigger target so a finger can grab a point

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

export function Plot2D({ xDomain, yDomain, xLabel, yLabel, ariaLabel, points, lines, showErrorsFor, onAddPoint, onMovePoint }: Props) {
  const boxRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const { width, height } = useBoxSize(boxRef);
  const [selected, setSelected] = useState(0);
  const drag = useRef<{ index: number } | null>(null);
  const press = useRef<{ x: number; y: number } | null>(null);
  const focusAfterRender = useRef(false);

  const margin = { top: 12, right: 14, bottom: 44, left: width < 420 ? 42 : 54 };
  const xScale = scaleLinear().domain(xDomain).range([margin.left, width - margin.right]);
  const yScale = scaleLinear().domain(yDomain).range([height - margin.bottom, margin.top]);
  const xFormat = xScale.tickFormat(TICK_COUNT);
  const yFormat = yScale.tickFormat(TICK_COUNT);
  const canMove = onMovePoint !== undefined;
  const selectedIndex = Math.min(selected, Math.max(0, points.length - 1));

  useEffect(() => {
    if (!focusAfterRender.current) return;
    focusAfterRender.current = false;
    svgRef.current?.querySelector<SVGGElement>(`[data-index="${selectedIndex}"]`)?.focus();
  });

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
    return px >= margin.left && px <= width - margin.right && py >= margin.top && py <= height - margin.bottom;
  }

  function onPointerDown(event: PointerEvent<SVGSVGElement>) {
    const rect = svgRef.current!.getBoundingClientRect();
    const pressed = { x: event.clientX - rect.left, y: event.clientY - rect.top };
    const onScreen = points.map((p) => ({ x: xScale(p.x), y: yScale(p.y) }));
    const index = canMove ? nearestPointIndex(onScreen, pressed, HIT_RADIUS) : null;
    if (index !== null) {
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
    if (moves[event.key] && canMove) {
      const [mx, my] = moves[event.key];
      onMovePoint?.(index, { x: clamp(point.x + mx, xDomain), y: clamp(point.y + my, yDomain) });
    } else if (key === 'n' || key === 'p') {
      const step = key === 'n' ? 1 : -1;
      setSelected((index + step + points.length) % points.length);
      focusAfterRender.current = true;
    } else return;
    event.preventDefault();
  }

  const errorLine = lines.find((line) => line.id === showErrorsFor);
  const hasAdded = points.some((p) => p.kind === 'added');

  return (
    <div className="plot2d">
      <div className="plot2d-box" ref={boxRef}>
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
          {/* grid and tick labels */}
          {xScale.ticks(TICK_COUNT).map((tick) => (
            <g key={`x${tick}`}>
              <line className="plot-grid" x1={xScale(tick)} x2={xScale(tick)} y1={margin.top} y2={height - margin.bottom} />
              <text className="plot-tick" x={xScale(tick)} y={height - margin.bottom + 16} textAnchor="middle">
                {xFormat(tick)}
              </text>
            </g>
          ))}
          {yScale.ticks(TICK_COUNT).map((tick) => (
            <g key={`y${tick}`}>
              <line className="plot-grid" x1={margin.left} x2={width - margin.right} y1={yScale(tick)} y2={yScale(tick)} />
              <text className="plot-tick" x={margin.left - 7} y={yScale(tick)} textAnchor="end" dominantBaseline="middle">
                {yFormat(tick)}
              </text>
            </g>
          ))}
          <rect
            className="plot-frame"
            x={margin.left}
            y={margin.top}
            width={Math.max(0, width - margin.left - margin.right)}
            height={Math.max(0, height - margin.top - margin.bottom)}
          />
          <text className="plot-axis-label" x={(margin.left + width - margin.right) / 2} y={height - 6} textAnchor="middle">
            {xLabel}
          </text>
          <text
            className="plot-axis-label"
            transform={`translate(13 ${(margin.top + height - margin.bottom) / 2}) rotate(-90)`}
            textAnchor="middle"
          >
            {yLabel}
          </text>

          {/* errors: the up-down gap between each point and the line */}
          {errorLine &&
            points.map((p, i) => {
              const predicted = errorLine.w * p.x + errorLine.b;
              if (!Number.isFinite(predicted)) return null;
              return (
                <line
                  key={`e${i}`}
                  className="plot-error"
                  x1={xScale(p.x)}
                  x2={xScale(p.x)}
                  y1={yScale(p.y)}
                  y2={yScale(clamp(predicted, yDomain))}
                />
              );
            })}

          {/* lines */}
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

          {/* points */}
          {points.map((p, i) => {
            const cx = xScale(p.x);
            const cy = yScale(p.y);
            return (
              <g
                key={i}
                data-index={i}
                className={`plot-point plot-point--${p.kind ?? 'data'}${canMove ? ' is-movable' : ''}`}
                tabIndex={canMove && i === selectedIndex ? 0 : -1}
                role={canMove ? 'button' : undefined}
                aria-label={
                  canMove ? `Point ${i + 1} of ${points.length}: ${xLabel} ${p.x.toFixed(2)}, ${yLabel} ${p.y.toFixed(2)}` : undefined
                }
                onKeyDown={canMove ? (event) => onPointKeyDown(event, i) : undefined}
              >
                <circle className="plot-hit" cx={cx} cy={cy} r={HIT_RADIUS} />
                {p.kind === 'added' ? (
                  <rect
                    className="plot-mark"
                    x={cx - POINT_RADIUS}
                    y={cy - POINT_RADIUS}
                    width={POINT_RADIUS * 2}
                    height={POINT_RADIUS * 2}
                    transform={`rotate(45 ${cx} ${cy})`}
                  />
                ) : (
                  <circle className="plot-mark" cx={cx} cy={cy} r={POINT_RADIUS} />
                )}
              </g>
            );
          })}
        </svg>
      </div>

      <ul className="plot-legend">
        {lines.map((line) => (
          <li key={line.id}>
            <svg width="34" height="10" aria-hidden="true">
              <line className={`plot-line plot-line--${line.style}`} x1="1" y1="5" x2="33" y2="5" />
            </svg>
            {line.label}
          </li>
        ))}
        {hasAdded && (
          <li>
            <svg width="14" height="14" aria-hidden="true">
              <rect className="plot-legend-added" x="3" y="3" width="8" height="8" transform="rotate(45 7 7)" />
            </svg>
            Points you added
          </li>
        )}
      </ul>
      {(canMove || onAddPoint) && (
        <p className="plot-hint">
          {onAddPoint && 'Click on the graph to add a point. '}
          {canMove && 'Drag a point to move it. With a keyboard: press N or P to pick a point, then the arrow keys to move it.'}
        </p>
      )}
    </div>
  );
}
