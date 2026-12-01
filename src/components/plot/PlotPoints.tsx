import type { KeyboardEvent } from 'react';
import { Mark } from './PlotMark';
import type { PlotPoint, Scale } from './plotTypes';
import { HIT_RADIUS } from './usePlotInteraction';

const RING_RADIUS = 11;

type Props = {
  points: PlotPoint[];
  xScale: Scale;
  yScale: Scale;
  xLabel: string;
  yLabel: string;
  canMove(index: number): boolean;
  /** the movable point that the Tab key reaches */
  focusIndex: number | undefined;
  onPointKeyDown(event: KeyboardEvent, index: number): void;
  /** false where the height of a point means nothing: its name then gives only the left-right value */
  showYTicks: boolean;
};

/** The points of a 2D graph. A movable point is a button with a bigger, invisible target around it. */
export function PlotPoints({ points, xScale, yScale, xLabel, yLabel, canMove, focusIndex, onPointKeyDown, showYTicks }: Props) {
  return points.map((p, i) => {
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
        aria-label={movableHere ? `Point ${i + 1} of ${points.length}: ${xLabel} ${p.x.toFixed(2)}${showYTicks ? `, ${yLabel} ${p.y.toFixed(2)}` : ''}` : undefined}
        onKeyDown={movableHere ? (event) => onPointKeyDown(event, i) : undefined}
      >
        {movableHere && <circle className="plot-hit" cx={cx} cy={cy} r={HIT_RADIUS} />}
        {p.ring && <circle className="plot-ring" cx={cx} cy={cy} r={RING_RADIUS} />}
        <Mark shape={shape} cx={cx} cy={cy} />
      </g>
    );
  });
}
