import { useMemo, useReducer } from 'react';
import { short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { B_DOMAIN, INITIAL, POINT_COUNT, W_DOMAIN, computeRuns, lossMap, reduce, view } from './sgdState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const START_MARKER = [{ x: 0, y: 0, shape: 'square' as const }];

/** Three walkers fit the same line: with all the points, with a mini-batch, and with one point per step. */
function SgdPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);

  const runs = useMemo(() => computeRuns(state), [state.learningRate, state.updates, state.batchSize, state.seed]);
  const shown = useMemo(() => view(state, runs), [state, runs]);
  const map = useMemo(() => lossMap(120, 80), []);
  const grid3d = useMemo(() => lossMap(41, 41), []);

  return (
    <PlaygroundFrame title="Three ways to take a step" onReset={() => dispatch({ type: 'reset' })} message={shown.message}>
      <p className="playground-note">
        The map shows the loss for every slope and intercept. Dark is low. The square is the start. All three walkers
        fit a line to the same {POINT_COUNT} students.
      </p>

      <Plot2D
        xDomain={W_DOMAIN}
        yDomain={B_DOMAIN}
        xLabel="slope w"
        yLabel="intercept b"
        ariaLabel="Map of the loss for every slope and intercept, with the path of each of the three walkers"
        heatmap={map}
        paths={shown.paths}
        points={START_MARKER}
      />

      <Playback
        length={shown.lastStep + 1}
        index={shown.stepIndex}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={(step) => `Update ${step} of ${shown.lastStep}`}
      />

      <div className="table-scroll">
        <table className="optimizer-table">
          <thead>
            <tr>
              <th scope="col">Walker</th>
              <th scope="col">Loss on all the points</th>
              <th scope="col">Points looked at so far</th>
            </tr>
          </thead>
          <tbody>
            {shown.rows.map((row) => (
              <tr key={row.id}>
                <th scope="row">
                  <span className={`optimizer-name series-${row.series}`}>
                    <svg width="30" height="10" aria-hidden="true" className="plot-path">
                      <line className="plot-path-line" x1="1" y1="5" x2="29" y2="5" />
                    </svg>
                    {row.label}
                  </span>
                </th>
                <td>{row.diverged ? 'blew up' : short(row.lossNow)}</td>
                <td>{row.pointsSeen.toLocaleString('en-US')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="playground-controls">
        <Slider
          id="lr-slider"
          label="Learning rate"
          value={state.learningRate}
          min={0.005}
          max={1.2}
          step={0.005}
          defaultValue={INITIAL.learningRate}
          format={(value) => value.toFixed(3)}
          onChange={(learningRate) => dispatch({ type: 'setLearningRate', learningRate })}
        />
        <Slider
          id="batch-slider"
          label="Mini-batch size"
          value={state.batchSize}
          min={2}
          max={POINT_COUNT - 1}
          step={1}
          defaultValue={INITIAL.batchSize}
          onChange={(batchSize) => dispatch({ type: 'setBatchSize', batchSize })}
        />
        <Slider
          id="updates-slider"
          label="Number of updates"
          value={state.updates}
          min={10}
          max={300}
          step={10}
          defaultValue={INITIAL.updates}
          onChange={(updates) => dispatch({ type: 'setUpdates', updates })}
        />
      </div>
      <div className="playground-row">
        <button type="button" onClick={() => dispatch({ type: 'shuffle' })}>
          Shuffle again
        </button>
        <span className="playground-note">Picks the points in a new random order. The walker with all the points does not change.</span>
      </div>

      <h4>The loss after every update</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={[0, state.updates]}
          yDomain={[0, shown.lossTop]}
          xLabel="update"
          yLabel="loss"
          ariaLabel="Graph of the loss of each walker after every update"
          paths={shown.lossCurves}
        />
      </div>

      <h4>The same walks in 3D</h4>
      <p className="playground-note">The height is the loss. Drag the graph to turn it.</p>
      <Surface3D
        x={grid3d.w}
        y={grid3d.b}
        z={grid3d.values}
        paths={shown.paths3d}
        xLabel="slope w"
        yLabel="intercept b"
        zLabel="loss"
        ariaLabel="3D graph of the loss bowl with the path of each of the three walkers"
        fallbackSrc="/fallback/surface-sgd.png"
        fallbackAlt="A bowl-shaped surface. One smooth path and two shaky paths run from the rim to the lowest point."
      />
    </PlaygroundFrame>
  );
}

export const SgdPlayground = withPlaygroundBoundary(SgdPlaygroundView);
