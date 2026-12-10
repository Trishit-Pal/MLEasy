import { useId, useMemo, useReducer } from 'react';
import { plainNumber, short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { INITIAL, MODE_LABELS, computeScalingRun, reduce, view } from './scalingState';
import { parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const whole = (value: number) => Math.round(value).toLocaleString('en-US');

/** The same data and the same model, with and without scaling of the inputs. */
function ScalingPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const run = useMemo(() => computeScalingRun(state.mode, state.steps), [state.mode, state.steps]);
  const shown = useMemo(() => view(state, run), [state, run]);

  const walk: PlotPath[] = [{ id: 'gd', points: shown.path, series: 0, label: 'Path of gradient descent', headIndex: shown.stepIndex }];
  const markers: PlotPoint[] = [
    { x: 0, y: 0, shape: 'square' },
    { ...shown.best, series: 1, shape: 'cross' },
  ];

  return (
    <PlaygroundFrame title="The same data, scaled in three ways" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-mode`}>Scaling</label>
          <select id={`${id}-mode`} value={state.mode} onChange={(event) => { const mode = parseOptionKey(event.target.value, MODE_LABELS); if (mode) dispatch({ type: 'setMode', mode }); }}>
            {Object.entries(MODE_LABELS).map(([mode, label]) => (
              <option key={mode} value={mode}>
                {label}
              </option>
            ))}
          </select>
        </span>
      </div>

      <h4>The data: 40 people</h4>
      <div className="plot-medium">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel="age"
          yLabel="salary"
          ariaLabel="Each person as a point: age from left to right, salary from bottom to top, after the chosen scaling"
          points={shown.points}
        />
      </div>
      <div className="table-scroll">
        <table className="optimizer-table">
          <thead>
            <tr>
              <th scope="col">Input</th>
              <th scope="col">Smallest value</th>
              <th scope="col">Largest value</th>
            </tr>
          </thead>
          <tbody>
            {shown.features.map((feature) => (
              <tr key={feature.name}>
                <th scope="row">{feature.name}</th>
                <td>{short(feature.min)}</td>
                <td>{short(feature.max)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h4>Training: the loss for every pair of weights</h4>
      <p className="playground-note">
        Dark is low. The square is the start (both weights 0). The cross is the best pair of weights. The line is the path of
        gradient descent.
      </p>
      <Plot2D
        xDomain={shown.wDomain}
        yDomain={shown.w2Domain}
        xLabel="weight for age"
        yLabel="weight for salary"
        ariaLabel="Map of the loss for every pair of weights, with the path of gradient descent"
        heatmap={shown.map}
        paths={walk}
        points={markers}
      />
      <Playback
        length={shown.lastStep + 1}
        index={shown.stepIndex}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={(step) => `Step ${step} of ${shown.lastStep}`}
      />

      <div className="metric-tiles" role="status">
        <div className="metric-tile">
          <span className="metric-name">Shape of the loss surface</span>
          <span className="metric-value">{whole(shown.steepnessRatio)} times</span>
          <span className="metric-meaning">steeper in its steepest direction than in its flattest</span>
        </div>
        <div className="metric-tile">
          <span className="metric-name">Learning rate</span>
          <span className="metric-value">{plainNumber(shown.learningRate)}</span>
          <span className="metric-meaning">the biggest one that is safe for this surface</span>
        </div>
        <div className="metric-tile">
          <span className="metric-name">Loss at this step</span>
          <span className="metric-value">{whole(shown.lossNow)}</span>
          <span className="metric-meaning">
            best possible: {whole(shown.bestLoss)}. {shown.reached ? 'Arrived.' : 'Not arrived.'}
          </span>
        </div>
      </div>

      <div className="playground-controls">
        <Slider
          id="steps-slider"
          label="Number of steps"
          value={state.steps}
          min={10}
          max={500}
          step={10}
          defaultValue={INITIAL.steps}
          onChange={(steps) => dispatch({ type: 'setSteps', steps })}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const ScalingPlayground = withPlaygroundBoundary(ScalingPlaygroundView);
