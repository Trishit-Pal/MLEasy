import { useMemo, useReducer } from 'react';
import { ClassControls } from '../components/plot/ClassControls';
import { percent, short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClassDatasetId } from '../ml/classData';
import { INITIAL, POINT_CAP, ROUNDS_RANGE, computeRun, reduce, view } from './adaboostState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClassDatasetId[] = ['moons', 'overlap', 'circles', 'xor', 'blobs'];
const ROWS_SHOWN = 10;

/** AdaBoost, one round at a time: the newest stump, the weight of every point, and the vote of all the stumps so far. */
function AdaBoostPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  // The rounds are only run again when the data or the number of rounds changes, not on every playback frame.
  const run = useMemo(() => computeRun(state), [state.data, state.rounds]);
  const shown = useMemo(() => view(state, run), [state, run]);
  const inputNames = state.data.csv ? [state.data.csv.names[0], state.data.csv.names[1]] : ['x₁', 'x₂'];
  const rows = shown.rows.slice(-ROWS_SHOWN);

  return (
    <PlaygroundFrame title="Boosting, round by round" onReset={reset} message={shown.message}>
      <ClassControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? state.data.csv.names[0] : 'first input (x₁)'}
          yLabel={state.data.csv ? state.data.csv.names[1] : 'second input (x₂)'}
          ariaLabel="Points of two groups, the regions that the stumps so far give together, and the line of the newest stump"
          points={shown.points}
          paths={shown.stumpLine ? [{ id: 'stump', points: shown.stumpLine, series: 5, label: 'The question of the newest stump' }] : []}
          heatmap={shown.regions ?? undefined}
          hint="A point with a ring is heavier now than at the start: earlier stumps got it wrong. Drag a point to move it. Click to add a point."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) => dispatch({ type: 'data', action: { type: 'movePoint', index, p } })}
        />
      </div>

      <Playback
        length={shown.lastStep + 1}
        index={shown.step}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={(step) =>
          step === 0 || shown.trainAccuracy === null
            ? 'Before the first round: every point has the same weight'
            : `Round ${step} of ${shown.lastStep} · the stumps so far are right for ${percent(shown.trainAccuracy)} of the points`
        }
      />

      <div className="playground-controls">
        <Slider
          id="rounds-slider"
          label="Number of rounds (stumps)"
          value={state.rounds}
          min={ROUNDS_RANGE[0]}
          max={ROUNDS_RANGE[1]}
          step={1}
          defaultValue={INITIAL.rounds}
          onChange={(rounds) => dispatch({ type: 'setRounds', rounds })}
        />
      </div>

      <h4>The weight of every point after this round</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={[0, shown.weightBars.length + 1]}
          yDomain={[0, shown.weightTop * 1.1]}
          xLabel="number of the point"
          yLabel="weight"
          ariaLabel="The weight of every point drawn as one bar for each point"
          bars={shown.weightBars}
        />
      </div>
      <p className="playground-note">All the weights together are always 1. The next stump tries hardest to get the heavy points right.</p>

      {rows.length > 0 && (
        <>
          <h4>The stumps so far{shown.rows.length > ROWS_SHOWN ? ` (the last ${ROWS_SHOWN})` : ''}</h4>
          <div className="table-scroll">
            <table className="optimizer-table">
              <thead>
                <tr>
                  <th scope="col">Round</th>
                  <th scope="col">Question of the stump</th>
                  <th scope="col">Error (weight of the points it gets wrong)</th>
                  <th scope="col">Say in the vote (alpha)</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.round}>
                    <th scope="row">{row.round}</th>
                    <td>
                      {inputNames[row.feature]} ≤ {short(row.threshold)} ?
                    </td>
                    <td>{short(row.error)}</td>
                    <td>{short(row.alpha)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {shown.errorCurve.length > 1 && (
        <>
          <h4>Share of the points that are still wrong</h4>
          <div className="plot-small">
            <Plot2D
              xDomain={[1, Math.max(2, shown.lastStep)]}
              yDomain={[0, 0.52]}
              xLabel="round"
              yLabel="share wrong"
              ariaLabel="The share of the training points that the stumps so far get wrong, after every round"
              paths={[{ id: 'wrong', points: shown.errorCurve, series: 1, label: 'Training points that the vote so far gets wrong', headIndex: Math.max(0, shown.step - 1) }]}
            />
          </div>
        </>
      )}
    </PlaygroundFrame>
  );
}

export const AdaBoostPlayground = withPlaygroundBoundary(AdaBoostPlaygroundView);
