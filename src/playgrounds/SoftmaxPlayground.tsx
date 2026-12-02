import { useMemo, useReducer } from 'react';
import { ClassControls } from '../components/plot/ClassControls';
import { percent, short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClassDatasetId } from '../ml/classData';
import { className } from './classDataState';
import { INITIAL, LEARNING_RATE_RANGE, MAX_STEPS, POINT_CAP, computeRun, reduce, view } from './softmaxState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClassDatasetId[] = ['three', 'overlap', 'blobs', 'moons'];

/** Several groups: a model trained by gradient descent, shown as one coloured region for each group. */
function SoftmaxPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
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
            : `Step ${step} of ${shown.lastStep} · loss = ${short(shown.loss)} · right for ${percent(shown.accuracy ?? 0)} of the points`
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
            {shown.probeChances.map((chance, k) => `${className(state.data, k)} ${percent(chance)}`).join(' · ')}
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

export const SoftmaxPlayground = withPlaygroundBoundary(SoftmaxPlaygroundView);
