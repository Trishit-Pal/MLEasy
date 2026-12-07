import type { ScaleLinear } from 'd3-scale';
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent, type RefObject } from 'react';
import type { Point } from '../../ml/linearRegression';
import { clamp, nearestPointIndex, type Domain } from './geometry';
import type { PlotPoint } from './plotTypes';

const CLICK_SLOP_PX = 4; // a press that moves less than this is a click, not a drag
const KEY_STEP = 0.01; // arrow keys move a point by 1% of the axis range
export const HIT_RADIUS = 16; // invisible, bigger target so a finger can grab a point

type Options = {
  svgRef: RefObject<SVGSVGElement | null>;
  points: PlotPoint[];
  xDomain: Domain;
  yDomain: Domain;
  xScale: ScaleLinear<number, number>;
  yScale: ScaleLinear<number, number>;
  /** the drawing area inside the margins, in pixels */
  area: { left: number; top: number; width: number; height: number };
  movable?: number[];
  onAddPoint?(p: Point): void;
  onMovePoint?(index: number, p: Point): void;
};

/** Click to add a point, drag a point, or pick a point with N / P and move it with the arrow keys. */
export function usePlotInteraction({ svgRef, points, xDomain, yDomain, xScale, yScale, area, movable, onAddPoint, onMovePoint }: Options) {
  const [selected, setSelected] = useState(0);
  const drag = useRef<{ index: number } | null>(null);
  const press = useRef<{ x: number; y: number } | null>(null);
  const focusAfterRender = useRef(false);

  const hasMoveHandler = Boolean(onMovePoint);
  const movableIndexes = useMemo(
    () => (hasMoveHandler ? (movable ?? points.map((_, i) => i)) : []),
    [hasMoveHandler, movable, points.length],
  );
  const movableSet = useMemo(() => new Set(movableIndexes), [movableIndexes]);
  const canMove = (index: number) => movableSet.has(index);
  const focusIndex = movableSet.has(selected) ? selected : movableIndexes[0];

  useEffect(() => {
    if (!focusAfterRender.current) return;
    focusAfterRender.current = false;
    svgRef.current?.querySelector<SVGGElement>(`[data-index="${focusIndex}"]`)?.focus();
  });

  // the touch listener below is added once, so it reads the hit test of the latest render through this ref
  const pointAtRef = useRef(pointAt);
  useEffect(() => {
    pointAtRef.current = pointAt;
  });

  // A finger that lands on a movable point must drag the point, not scroll the page. `touch-action: none` would say
  // that, but Chromium ignores it on SVG child elements: it starts a page pan and cancels the drag after the first move.
  // Cancelling the touchstart stops the pan. It needs a native listener: React's onTouchStart is passive.
  // A finger that lands anywhere else is left alone, so it still scrolls the page.
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const onTouchStart = (event: TouchEvent) => {
      const touch = event.changedTouches[0];
      if (!touch) return;
      const rect = svg.getBoundingClientRect();
      if (event.cancelable && pointAtRef.current({ x: touch.clientX - rect.left, y: touch.clientY - rect.top }) !== null) event.preventDefault();
    };
    svg.addEventListener('touchstart', onTouchStart, { passive: false });
    return () => svg.removeEventListener('touchstart', onTouchStart);
  }, [svgRef]);

  /** Where the pointer is, relative to the top left corner of the graph. */
  function onGraph(event: PointerEvent): { x: number; y: number } {
    const rect = svgRef.current!.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  }

  function toData(event: PointerEvent): Point {
    const at = onGraph(event);
    return { x: clamp(xScale.invert(at.x), xDomain), y: clamp(yScale.invert(at.y), yDomain) };
  }

  function isInsidePlotArea(event: PointerEvent): boolean {
    const { x: px, y: py } = onGraph(event);
    return px >= area.left && px <= area.left + area.width && py >= area.top && py <= area.top + area.height;
  }

  /** The movable point within reach of a press at `at` (pixels from the top left corner of the graph), or null. */
  function pointAt(at: { x: number; y: number }): number | null {
    const validIndexes = movableIndexes.filter((i) => i >= 0 && i < points.length);
    const onScreen = validIndexes.flatMap((i) => {
      const pt = points[i];
      return pt ? [{ x: xScale(pt.x), y: yScale(pt.y) }] : [];
    });
    const nearest = nearestPointIndex(onScreen, at, HIT_RADIUS);
    return nearest === null ? null : (validIndexes[nearest] ?? null);
  }

  function onPointerDown(event: PointerEvent<SVGSVGElement>) {
    if (event.button !== 0) return; // only the main mouse button (a finger or pen also counts as the main button)
    const index = pointAt(onGraph(event));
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
    if (event.ctrlKey || event.metaKey || event.altKey) return; // leave browser shortcuts such as Ctrl+P alone
    const point = points[index];
    if (!point) return;
    const dx = (xDomain[1] - xDomain[0]) * KEY_STEP;
    const dy = (yDomain[1] - yDomain[0]) * KEY_STEP;
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [-dx, 0],
      ArrowRight: [dx, 0],
      ArrowUp: [0, dy],
      ArrowDown: [0, -dy],
    };
    const key = event.key.toLowerCase();
    const delta = moves[event.key];
    if (delta) {
      const [mx, my] = delta;
      onMovePoint?.(index, { x: clamp(point.x + mx, xDomain), y: clamp(point.y + my, yDomain) });
    } else if ((key === 'n' || key === 'p') && movableIndexes.length > 1) {
      const position = movableIndexes.indexOf(index);
      const step = key === 'n' ? 1 : -1;
      const nextSelected = movableIndexes[(position + step + movableIndexes.length) % movableIndexes.length];
      if (nextSelected !== undefined) {
        setSelected(nextSelected);
        focusAfterRender.current = true;
      }
    } else return;
    event.preventDefault();
  }

  return {
    movableIndexes,
    canMove,
    focusIndex,
    svgHandlers: { onPointerDown, onPointerMove, onPointerUp, onPointerCancel },
    onPointKeyDown,
  };
}
