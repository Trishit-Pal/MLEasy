import { useMemo, useReducer } from 'react';
import { ClassControls, className } from '../components/plot/ClassControls';
import { short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import type { ClassDatasetId } from '../ml/classData';
import {
  INITIAL,
  LEARNING_RATE_RANGE,
  MAX_STEPS,
  POINT_CAP,
  SCORES_INITIAL,
  SCORE_RANGE,
  computeRun,
  reduce,
  reduceScores,
  scoresView,
  view,
} from './softmaxState';

const DATASETS: ClassDatasetId[] = ['three', 'overlap', 'blobs', 'moons'];
const SCORE_NAMES = ['group A', 'group B', 'group C'];
const percent = (share: number) => `${(share * 100).toFixed(1)}%`;
const wholePercent = (share: number) => `${Math.round(share * 100)}%`;

/** Three scores, and the three chances that softmax makes from them. */
export function ScoresPlayground() {
  const [state, dispatch] = useReducer(reduceScores, SCORES_INITIAL);
  const shown = useMemo(() => scoresView(state), [state]);
  const total = shown.powers.reduce((sum, value) => sum + value, 0);

  return (
    <PlaygroundFrame title="From scores to chances" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-controls">
        {state.scores.map((score, index) => (
          <Slider
            key={index}
            id={`score-slider-${index}`}
            label={`Score of ${SCORE_NAMES[index]}`}
            value={score}
            min={SCORE_RANGE[0]}
            max={SCORE_RANGE[1]}
            step={0.1}
            defaultValue={SCORES_INITIAL.scores[index]}
            format={(value) => value.toFixed(1)}
            onChange={(value) => dispatch({ type: 'setScore', index, value })}
          />
        ))}
      </div>

      <div className="table-scroll">
        <table className="optimizer-table">
          <thead>
            <tr>
              <th scope="col">Group</th>
              <th scope="col">Score z</th>
              <th scope="col">e to the power of z</th>
              <th scope="col">Chance = that number ÷ {short(total)}</th>
            </tr>
          </thead>
          <tbody>
            {state.scores.map((score, index) => (
              <tr key={index} className={`series-${index}`}>
                <th scope="row">
                  {SCORE_NAMES[index]}
                  {index === shown.winner && shown.chances.filter((chance) => chance === shown.chances[shown.winner]).length === 1 ? ' (highest)' : ''}
                </th>
                <td>{score.toFixed(1)}</td>
                <td>{short(shown.powers[index])}</td>
                <td>
                  <strong>{percent(shown.chances[index])}</strong>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="plot-small">
        <Plot2D
          xDomain={[-0.6, 2.6]}
          yDomain={[0, 1.05]}
          xLabel="group (0 = A, 1 = B, 2 = C)"
          yLabel="chance"
          ariaLabel="The chance of each of the three groups, drawn as bars that together add up to 1"
          bars={shown.bars}
        />
      </div>
      <p className="playground-note">The three chances always add up to 100%.</p>
    </PlaygroundFrame>
  );
}

/** Several groups: a model trained by gradient descent, shown as one coloured region for each group. */
export function SoftmaxPlayground() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const [resets, countReset] = useReducer((count: number) => count + 1, 0);
  const reset = () => {
    dispatch({ type: 'reset' });
    countReset();
  };
  // Training only runs again when the data or a training setting changes, not on every playback frame.
  const run = useMemo(() => computeRun(state), [state.data, state.learningRate, state.steps]);
  const shown = useMemo(() => view(state, run), [state, run]);
  const lossTop = Math.max(1.2, ...shown.lossCurve.map((p) => p.y)) * 1.05;

  return (
    <PlaygroundFrame title="Train a classifier for three groups" onReset={reset} message={shown.message}>
      <ClassControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? state.data.csv.names[0] : 'first input (x₁)'}
          yLabel={state.data.csv ? state.data.csv.names[1] : 'second input (x₂)'}
          ariaLabel="Points of several groups and the coloured region that the model has learned for each group"
          points={shown.points}
          heatmap={shown.regions ?? undefined}
          hint="Click to add a point. Drag any point to move it. The grey cross is a new point: the bars below show its chances."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) =>
            dispatch(index === shown.dataCount ? { type: 'moveProbe', p } : { type: 'data', action: { type: 'movePoint', index, p } })
          }
        />
      </div>

      <Playback
        length={shown.lastStep + 1}
        index={shown.step}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={(step) =>
          shown.loss === null
            ? 'No model yet'
            : `Step ${step} of ${shown.lastStep} · loss = ${short(shown.loss)} · right for ${wholePercent(shown.accuracy ?? 0)} of the points`
        }
      />

      {shown.probeChances && shown.probeClass !== null && (
        <>
          <h4>The chances for the grey cross</h4>
          <div className="plot-small">
            <Plot2D
              xDomain={[-0.6, shown.classes - 0.4]}
              yDomain={[0, 1.05]}
              xLabel="group (0 is the first group)"
              yLabel="chance"
              ariaLabel="The chance of each group for the new point, drawn as bars"
              bars={shown.probeBars}
            />
          </div>
          <p className="playground-readout" role="status">
            The grey cross at ({short(state.probe.x)}, {short(state.probe.y)}):{' '}
            {shown.probeChances.map((chance, k) => `${className(state.data, k)} ${wholePercent(chance)}`).join(' · ')}
            <br />
            The model puts it in <strong>{className(state.data, shown.probeClass)}</strong>.
          </p>
        </>
      )}

      <div className="playground-controls">
        <Slider
          id="lr-slider"
          label="Learning rate"
          value={Math.log10(state.learningRate)}
          min={Math.log10(LEARNING_RATE_RANGE[0])}
          max={Math.log10(LEARNING_RATE_RANGE[1])}
          step={0.1}
          defaultValue={Math.log10(INITIAL.learningRate)}
          format={(log) => short(10 ** log)}
          onChange={(log) => dispatch({ type: 'setLearningRate', learningRate: 10 ** log })}
        />
        <Slider
          id="steps-slider"
          label="Number of steps"
          value={state.steps}
          min={10}
          max={MAX_STEPS}
          step={10}
          defaultValue={INITIAL.steps}
          onChange={(steps) => dispatch({ type: 'setSteps', steps })}
        />
      </div>

      <h4>The loss after every step</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={[0, Math.max(1, shown.lastStep)]}
          yDomain={[0, lossTop]}
          xLabel="step"
          yLabel="loss"
          ariaLabel="Graph of the loss after every training step"
          paths={[{ id: 'loss', points: shown.lossCurve, series: 0, label: 'Loss on all the points', headIndex: shown.step }]}
        />
      </div>
    </PlaygroundFrame>
  );
}
