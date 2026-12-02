import { useMemo, useReducer } from 'react';
import { shortOrNotDefined as shown } from '../components/plot/format';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { HOURS_DOMAIN, INITIAL, SCORE_DOMAIN, SHAPES, reduce, view, type ShapeId } from './correlationState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

/** Two lists together: move the points and watch the covariance and the correlation. */
function CorrelationPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const v = useMemo(() => view(state), [state]);

  return (
    <PlaygroundFrame title="Two lists together" onReset={() => dispatch({ type: 'reset' })} message={v.message}>
      <Plot2D
        xDomain={HOURS_DOMAIN}
        yDomain={SCORE_DOMAIN}
        xLabel="hours studied"
        yLabel="exam score"
        ariaLabel="Students as points: hours studied and exam score, with a line at the mean of each list"
        points={v.points}
        paths={v.paths}
        hint="Drag a point to move it. With a keyboard: press N or P to pick a point, then the arrow keys to move it. A point above and to the right of both mean lines (or below and to the left) pushes the covariance up."
        onMovePoint={(index, p) => dispatch({ type: 'movePoint', index, p })}
      />

      <div className="metric-tiles" role="status" aria-label="How the two lists move together">
        <MetricTile name="Covariance" value={shown(v.covariance)} meaning="above 0: they rise together; below 0: one falls as the other rises" />
        <MetricTile name="Correlation r" value={shown(v.correlation)} meaning="from −1 to 1: how close the points are to a straight line" />
      </div>

      <div className="playground-row">
        <span>Ready-made shapes:</span>
        {(Object.keys(SHAPES) as ShapeId[]).map((shape) => (
          <button key={shape} type="button" onClick={() => dispatch({ type: 'useShape', shape })}>
            {SHAPES[shape].label}
          </button>
        ))}
      </div>
    </PlaygroundFrame>
  );
}

export const CorrelationPlayground = withPlaygroundBoundary(CorrelationPlaygroundView);
