import { useMemo, useReducer } from 'react';
import { orDash, short } from '../components/plot/format';
import { paddedDomain, type Domain } from '../components/plot/geometry';
import { Plot2D, type PlotLine } from '../components/plot/Plot2D';
import { MetricTile } from '../components/plot/MetricTile';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { HOURS_SCORE } from '../ml/datasets';
import { INITIAL, reduce, view } from './regressionMetricsState';

/** A metric with three digits, or a dash when it has no value. */
export const shown = (value: number | null) => orDash(value, short);

const X_DOMAIN = paddedDomain(HOURS_SCORE.map((p) => p.x));
const Y_DOMAIN: Domain = [0, 115]; // room above the data, so a point can be dragged far away

/** Move a line and the points, and watch four ways of measuring the errors. */
export function RegressionMetricsPlayground() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const metrics = useMemo(() => view(state), [state]);
  const lines: PlotLine[] = [{ id: 'model', w: state.w, b: state.b, style: 'model', label: 'The line being measured' }];

  return (
    <PlaygroundFrame title="Measure a line" onReset={() => dispatch({ type: 'reset' })}>
      <Plot2D
        xDomain={X_DOMAIN}
        yDomain={Y_DOMAIN}
        xLabel="Hours studied"
        yLabel="Exam score"
        ariaLabel="The students, the line being measured, and the error of each student"
        points={state.points}
        lines={lines}
        showErrorsFor="model"
        hint="The orange gaps are the errors. Drag a point to move it. With a keyboard: press N or P to pick a point, then the arrow keys to move it."
        onMovePoint={(index, p) => dispatch({ type: 'movePoint', index, p })}
      />

      <div className="metric-tiles" role="status">
        <MetricTile name="MAE" value={shown(metrics.mae)} meaning="average size of the errors, in points of score" />
        <MetricTile name="MSE" value={shown(metrics.mse)} meaning="average of the squared errors" />
        <MetricTile name="RMSE" value={shown(metrics.rmse)} meaning="square root of MSE, in points of score" />
        <MetricTile name="R squared" value={shown(metrics.r2)} meaning="1 is perfect, 0 is no better than always guessing the average" />
      </div>

      <div className="playground-controls">
        <Slider
          id="slope-slider"
          label="Slope w"
          value={state.w}
          min={-5}
          max={16}
          step={0.1}
          defaultValue={INITIAL.w}
          format={(value) => value.toFixed(1)}
          onChange={(w) => dispatch({ type: 'setW', w })}
        />
        <Slider
          id="intercept-slider"
          label="Intercept b"
          value={state.b}
          min={-10}
          max={50}
          step={0.5}
          defaultValue={INITIAL.b}
          format={(value) => value.toFixed(1)}
          onChange={(b) => dispatch({ type: 'setB', b })}
        />
      </div>
      <div className="playground-row">
        <button type="button" onClick={() => dispatch({ type: 'useBest' })}>
          Use the best line
        </button>
      </div>
    </PlaygroundFrame>
  );
}
