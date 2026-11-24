import { useId, useReducer } from 'react';
import { orDash } from '../components/plot/format';
import { paddedDomain, type Domain } from '../components/plot/geometry';
import { Plot2D, type PlotLine, type PlotPath, type PlotPoint, type PointShape } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { BASELINE, CURVES, INITIAL, LEAK, MODELS, TEST, reduce, view, type Show, type State } from './projectState';

const three = (value: number | null) => orDash(value, (v) => v.toFixed(3));

const VIEWS: { value: Show; label: string }[] = [
  { value: 'models', label: 'Cross-validation scores of the three models' },
  { value: 'mistakes', label: 'Mistakes on the test rows, for a threshold you choose' },
  { value: 'leak', label: 'The column that leaks the answer' },
];

const FOLD_DOMAIN: Domain = [0.7, 5.3];
const SHAPES: PointShape[] = ['circle', 'square', 'triangle', 'diamond'];
const SHARE_DOMAIN: Domain = [0, 1];

/** One line per model through its five fold scores, with a mark on each fold. */
function foldPaths(rows: { name: string; folds: number[] }[], firstSeries: number) {
  const paths: PlotPath[] = rows.map((row, i) => ({
    id: row.name,
    points: row.folds.map((y, fold) => ({ x: fold + 1, y })),
    series: firstSeries + i,
    label: row.name,
  }));
  const points: PlotPoint[] = rows.flatMap((row, i) =>
    row.folds.map((y, fold) => ({ x: fold + 1, y, series: firstSeries + i, shape: SHAPES[firstSeries + i] })),
  );
  return { paths, points };
}

const MODEL_PLOT = foldPaths(MODELS, 0);
const BASELINE_LINE: PlotLine[] = [{ id: 'baseline', w: 0, b: BASELINE, style: 'ghost', label: 'Always "stays" (the baseline)' }];
const MODEL_DOMAIN = paddedDomain([BASELINE, ...MODELS.flatMap((m) => m.folds)]);

const LEAK_ROWS = [
  { name: 'random forest without the leaking column', folds: LEAK.without },
  { name: 'random forest with days_since_last_payment', folds: LEAK.with },
];
const LEAK_PLOT = foldPaths(LEAK_ROWS, 1);
const LEAK_DOMAIN = paddedDomain([BASELINE, 1, ...LEAK.with, ...LEAK.without]);

const CURVE_PATHS: PlotPath[] = [
  { id: 'recall', points: CURVES.recall, series: 0, label: 'Recall: share of leaving customers found' },
  { id: 'precision', points: CURVES.precision, series: 1, label: 'Precision: share of warnings that are right' },
];

function ModelsView() {
  return (
    <>
      <div className="plot-medium">
        <Plot2D
          xDomain={FOLD_DOMAIN}
          yDomain={MODEL_DOMAIN}
          xLabel="fold of the cross-validation"
          yLabel="accuracy"
          ariaLabel="The accuracy of each model on each of the five folds, and the baseline"
          paths={MODEL_PLOT.paths}
          points={MODEL_PLOT.points}
          lines={BASELINE_LINE}
        />
      </div>
      <div className="table-scroll">
        <table>
          <caption>Accuracy on the 5 folds of the 1,500 training rows</caption>
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Lowest</th>
              <th scope="col">Mean</th>
              <th scope="col">Highest</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Always "stays"</th>
              <td colSpan={3}>{three(BASELINE)}</td>
            </tr>
            {MODELS.map((model) => (
              <tr key={model.name}>
                <th scope="row">{model.name}</th>
                <td>{three(Math.min(...model.folds))}</td>
                <td>{three(model.mean)}</td>
                <td>{three(Math.max(...model.folds))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function MistakesView({ state, onThreshold }: { state: State; onThreshold(value: number): void }) {
  const { threshold } = state;
  const shown = view(state);
  const { table } = shown;
  const thresholdLine: PlotPath[] = [
    { id: 'threshold', points: [{ x: threshold, y: 0 }, { x: threshold, y: 1 }], series: 3, label: 'The threshold you chose' },
  ];
  return (
    <>
      <div className="plot-medium">
        <Plot2D
          xDomain={SHARE_DOMAIN}
          yDomain={SHARE_DOMAIN}
          xLabel="threshold (chance of leaving)"
          yLabel="share"
          ariaLabel="Precision and recall on the test rows for every threshold, with the chosen threshold marked"
          paths={[...CURVE_PATHS, ...thresholdLine]}
        />
      </div>
      <div className="playground-controls">
        <Slider
          id="project-threshold"
          label="Threshold"
          value={threshold}
          min={0}
          max={1}
          step={0.01}
          defaultValue={INITIAL.threshold}
          format={(value) => value.toFixed(2)}
          onChange={onThreshold}
        />
      </div>
      <div className="table-scroll">
        <table className="confusion-table">
          <caption>Confusion matrix: how the {TEST.rows} test customers were sorted</caption>
          <thead>
            <tr>
              <td />
              <th scope="col">Model said "leaves"</th>
              <th scope="col">Model said "stays"</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Really left</th>
              <td className="is-right">
                <strong>{table.tp}</strong> true positives
              </td>
              <td className="is-wrong">
                <strong>{table.fn}</strong> false negatives
              </td>
            </tr>
            <tr>
              <th scope="row">Really stayed</th>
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
        <div className="metric-tile">
          <span className="metric-name">Recall</span>
          <span className="metric-value">{three(shown.recall)}</span>
          <span className="metric-meaning">of the customers who really left, the share the model warned about</span>
        </div>
        <div className="metric-tile">
          <span className="metric-name">Precision</span>
          <span className="metric-value">{three(shown.precision)}</span>
          <span className="metric-meaning">of the warnings, the share about customers who really left</span>
        </div>
        <div className="metric-tile">
          <span className="metric-name">Accuracy</span>
          <span className="metric-value">{three(shown.accuracy)}</span>
          <span className="metric-meaning">share of all answers that are right</span>
        </div>
      </div>
      {shown.precision === null && (
        <p className="playground-note">No customer is called "leaves" at this threshold, so precision cannot be worked out.</p>
      )}
    </>
  );
}

function LeakView() {
  return (
    <>
      <div className="plot-medium">
        <Plot2D
          xDomain={FOLD_DOMAIN}
          yDomain={LEAK_DOMAIN}
          xLabel="fold of the cross-validation"
          yLabel="accuracy"
          ariaLabel="The accuracy of the random forest on each fold, with and without the column that leaks the answer"
          paths={LEAK_PLOT.paths}
          points={LEAK_PLOT.points}
          lines={BASELINE_LINE}
        />
      </div>
      <p className="playground-note" role="status">
        Mean accuracy without the leaking column: {three(LEAK.withoutMean)}. With it: {three(LEAK.withMean)}. The higher
        score is not real: the column is only big for customers who have already left.
      </p>
    </>
  );
}

/** The saved results of the whole project, as graphs to switch between. Nothing is trained in the browser. */
export function ProjectPlayground() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);

  return (
    <PlaygroundFrame title="The results of the project" onReset={() => dispatch({ type: 'reset' })}>
      <fieldset className="chooser-question">
        <legend>What to show</legend>
        {VIEWS.map((option) => (
          <label key={option.value}>
            <input
              type="radio"
              name={`${id}-show`}
              value={option.value}
              checked={state.show === option.value}
              onChange={() => dispatch({ type: 'show', show: option.value })}
            />
            {option.label}
          </label>
        ))}
      </fieldset>
      {state.show === 'models' && <ModelsView />}
      {state.show === 'mistakes' && (
        <MistakesView state={state} onThreshold={(threshold) => dispatch({ type: 'setThreshold', threshold })} />
      )}
      {state.show === 'leak' && <LeakView />}
    </PlaygroundFrame>
  );
}
