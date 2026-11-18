import { useMemo, useReducer, useState } from 'react';
import { short } from '../components/plot/format';
import { paddedDomain, type Domain } from '../components/plot/geometry';
import { Plot2D, type PlotLine, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { HOURS_SCORE } from '../ml/datasets';
import { EXAMPLES, REGRESSION_INITIAL, classificationView, reduceRegression, regressionView } from './metricsState';

const NO_VALUE = '—';
const shown = (value: number | null) => (value === null ? NO_VALUE : short(value));

function Tile({ name, value, meaning }: { name: string; value: string; meaning: string }) {
  return (
    <div className="metric-tile">
      <span className="metric-name">{name}</span>
      <span className="metric-value">{value}</span>
      <span className="metric-meaning">{meaning}</span>
    </div>
  );
}

// ---------- Predicting a number ----------

const X_DOMAIN = paddedDomain(HOURS_SCORE.map((p) => p.x));
const Y_DOMAIN: Domain = [0, 115]; // room above the data, so a point can be dragged far away

/** Move a line and the points, and watch four ways of measuring the errors. */
export function RegressionMetricsPlayground() {
  const [state, dispatch] = useReducer(reduceRegression, REGRESSION_INITIAL);
  const metrics = useMemo(() => regressionView(state), [state]);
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
        <Tile name="MAE" value={shown(metrics.mae)} meaning="average size of the errors, in points of score" />
        <Tile name="MSE" value={shown(metrics.mse)} meaning="average of the squared errors" />
        <Tile name="RMSE" value={shown(metrics.rmse)} meaning="square root of MSE, in points of score" />
        <Tile name="R squared" value={shown(metrics.r2)} meaning="1 is perfect, 0 is no better than always guessing the average" />
      </div>

      <div className="playground-controls">
        <Slider
          id="slope-slider"
          label="Slope w"
          value={state.w}
          min={-5}
          max={16}
          step={0.1}
          defaultValue={REGRESSION_INITIAL.w}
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
          defaultValue={REGRESSION_INITIAL.b}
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

// ---------- Saying yes or no ----------

const SCORE_DOMAIN: Domain = [0, 1];
const CLASS_DOMAIN: Domain = [-0.7, 1.7];
const DIAGONAL: PlotPath = { id: 'chance', points: [{ x: 0, y: 0 }, { x: 1, y: 1 }], series: 5, label: 'Guessing at random', thin: true };
const DEFAULT_THRESHOLD = 0.5;

/** The examples as dots: real "yes" in the top row, real "no" in the bottom row, spread a little so they do not overlap. */
const EXAMPLE_POINTS: PlotPoint[] = EXAMPLES.map((example, i) => ({
  x: example.score,
  y: example.label + (((i * 37) % 11) - 5) * 0.045,
  series: example.label === 1 ? 0 : 1,
  shape: example.label === 1 ? 'circle' : 'square',
}));

/** Slide the threshold and watch the four outcomes, the metrics and the place on the ROC curve. */
export function ClassificationMetricsPlayground() {
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD);
  const view = useMemo(() => classificationView(threshold), [threshold]);
  const { table } = view;

  const thresholdLine: PlotPath[] = [
    { id: 'threshold', points: [{ x: threshold, y: CLASS_DOMAIN[0] }, { x: threshold, y: CLASS_DOMAIN[1] }], series: 3, label: 'Threshold: a score to the right of it is called "yes"' },
  ];
  const rocPaths: PlotPath[] = [{ id: 'roc', points: view.roc, series: 0, label: 'ROC curve' }, DIAGONAL];
  const rocMarker: PlotPoint[] = [{ ...view.current, series: 3, shape: 'diamond' }];

  return (
    <PlaygroundFrame title="Where to draw the line between yes and no" onReset={() => setThreshold(DEFAULT_THRESHOLD)}>
      <div className="plot-medium">
        <Plot2D
          xDomain={SCORE_DOMAIN}
          yDomain={CLASS_DOMAIN}
          xLabel="score given by the model"
          yLabel="real answer (0 = no, 1 = yes)"
          ariaLabel="The score of each example. Real yes examples are in the top row, real no examples in the bottom row."
          points={EXAMPLE_POINTS}
          paths={thresholdLine}
        />
      </div>
      <ul className="plot-legend">
        <li className="series-0">
          <svg width="14" height="14" aria-hidden="true">
            <circle className="legend-mark" cx="7" cy="7" r="5" />
          </svg>
          Really "yes" (top row)
        </li>
        <li className="series-1">
          <svg width="14" height="14" aria-hidden="true">
            <rect className="legend-mark" x="2" y="2" width="10" height="10" />
          </svg>
          Really "no" (bottom row)
        </li>
      </ul>

      <div className="playground-controls">
        <Slider
          id="threshold-slider"
          label="Threshold"
          value={threshold}
          min={0}
          max={1}
          step={0.01}
          defaultValue={DEFAULT_THRESHOLD}
          format={(value) => value.toFixed(2)}
          onChange={setThreshold}
        />
      </div>

      <div className="table-scroll">
        <table className="confusion-table">
          <caption>Confusion matrix: how the 40 examples were sorted</caption>
          <thead>
            <tr>
              <td />
              <th scope="col">Model said "yes"</th>
              <th scope="col">Model said "no"</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Really "yes"</th>
              <td className="is-right">
                <strong>{table.tp}</strong> true positives
              </td>
              <td className="is-wrong">
                <strong>{table.fn}</strong> false negatives
              </td>
            </tr>
            <tr>
              <th scope="row">Really "no"</th>
              <td className="is-wrong">
                <strong>{table.fp}</strong> false positives
              </td>
              <td className="is-right">
                <strong>{table.tn}</strong> true negatives
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <div className="metric-tiles" role="status">
        <Tile name="Accuracy" value={shown(view.accuracy)} meaning="share of all answers that are right" />
        <Tile name="Precision" value={shown(view.precision)} meaning={'of everything called "yes", the share that really is'} />
        <Tile name="Recall" value={shown(view.recall)} meaning={'of everything that really is "yes", the share that was found'} />
        <Tile name="F1" value={shown(view.f1)} meaning="high only when precision and recall are both high" />
      </div>
      {view.notes.map((note) => (
        <p key={note} className="playground-note">
          {note}
        </p>
      ))}

      <h4>The ROC curve</h4>
      <p className="playground-note">
        Every threshold is one point on this curve. The diamond is the threshold you chose. Area under the curve ={' '}
        {shown(view.auc)} (1 is perfect, 0.5 is guessing).
      </p>
      <div className="plot-roc">
        <Plot2D
          xDomain={SCORE_DOMAIN}
          yDomain={SCORE_DOMAIN}
          xLabel={'false positive rate (share of real "no" called "yes")'}
          yLabel={'recall (share of real "yes" found)'}
          ariaLabel="ROC curve with the chosen threshold marked"
          paths={rocPaths}
          points={rocMarker}
        />
      </div>
    </PlaygroundFrame>
  );
}
