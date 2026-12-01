import { useMemo, useReducer } from 'react';
import { plural, short } from '../components/plot/format';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { INITIAL, MAX_POINTS, MIN_POINTS, X_DOMAIN, Y_DOMAIN, reduce, view } from './describeState';

const NOT_DEFINED = 'not defined';
const shown = (value: number | null): string => (value === null ? NOT_DEFINED : short(value));

/** One list of numbers on a line: drag, add and remove points and watch the middle, the spread and the box plot. */
export function DescribePlayground() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const v = useMemo(() => view(state), [state]);
  const count = state.values.length;

  return (
    <PlaygroundFrame title="One list of numbers" onReset={() => dispatch({ type: 'reset' })} message={v.message}>
      <div className="plot-medium">
        <Plot2D
          xDomain={X_DOMAIN}
          yDomain={Y_DOMAIN}
          xLabel="minutes to get to school"
          yLabel=""
          showYTicks={false}
          ariaLabel="Travel times as points on a line, with a box plot under them, the two fences, the mean and the median. Points outside the fences have a ring."
          points={v.points}
          paths={v.paths}
          hint="Drag a point left or right. Click on the graph to add a point. Equal values stack upwards. With a keyboard: press N or P to pick a point, then the left and right arrow keys to move it."
          onAddPoint={(p) => dispatch({ type: 'addPoint', x: p.x })}
          onMovePoint={(index, p) => dispatch({ type: 'movePoint', index, x: p.x })}
        />
      </div>

      <p className="playground-readout" role="status">
        {plural(count, 'point', 'points')} · {plural(v.outlierCount, 'point', 'points')} outside the fences (ringed)
        {v.fences && (
          <>
            {' '}
            · fences at {short(v.fences.low)} and {short(v.fences.high)}
          </>
        )}
      </p>

      <div className="metric-tiles" role="status" aria-label="Numbers that describe the points">
        <MetricTile name="Mean x̄" value={shown(v.mean)} meaning="the balance point: the sum divided by how many" />
        <MetricTile name="Median" value={shown(v.median)} meaning="the middle point of the sorted list" />
        <MetricTile name="Range" value={shown(v.range)} meaning="the largest minus the smallest" />
        <MetricTile name="IQR" value={shown(v.iqr)} meaning="the width of the box: the middle half of the points" />
        <MetricTile name="Sample spread s" value={shown(v.sampleSpread)} meaning="the typical distance from the mean (divides by n − 1)" />
        <MetricTile name="Skewness" value={shown(v.skewness)} meaning="0 is balanced; above 0, a long tail to the right" />
      </div>

      <div className="playground-row">
        <button type="button" onClick={() => dispatch({ type: 'addFarAway' })} disabled={count >= MAX_POINTS}>
          Add one far-away point
        </button>
        <button type="button" onClick={() => dispatch({ type: 'removeLast' })} disabled={count <= MIN_POINTS}>
          Remove the last point
        </button>
      </div>
    </PlaygroundFrame>
  );
}
