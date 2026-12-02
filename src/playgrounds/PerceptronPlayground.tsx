import { useMemo, useReducer } from 'react';
import { ClassControls } from '../components/plot/ClassControls';
import { short } from '../components/plot/format';
import { NeuronDiagram } from '../components/plot/NeuronDiagram';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClassDatasetId } from '../ml/classData';
import { className } from './classDataState';
import { INITIAL, POINT_CAP, computeRun, reduce, view } from './perceptronState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClassDatasetId[] = ['blobs', 'overlap', 'moons', 'xor', 'circles'];

/** The perceptron rule, one point at a time: a point on the wrong side moves the line. */
function PerceptronPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  // The run is only calculated again when the data or the order changes, not on every playback frame.
  const run = useMemo(() => computeRun(state), [state.data, state.orderSeed]);
  const shown = useMemo(() => view(state, run), [state, run]);
  const inputNames = state.data.csv ? [state.data.csv.names[0], state.data.csv.names[1]] : ['x₁', 'x₂'];

  return (
    <PlaygroundFrame title="One neuron learns a line" onReset={reset} message={shown.message}>
      <ClassControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? state.data.csv.names[0] : 'first input (x₁)'}
          yLabel={state.data.csv ? state.data.csv.names[1] : 'second input (x₂)'}
          ariaLabel="Points of two groups, the line of the neuron, and a tint that shows which group the neuron answers on each side"
          points={shown.points}
          paths={shown.line ? [{ id: 'line', points: shown.line, series: 5, label: 'The line: here the weighted sum is exactly 0' }] : []}
          heatmap={shown.regions}
          hint="The point with a ring is the one that the neuron looks at in this step. Drag a point to move it, or click to add one."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) => dispatch({ type: 'data', action: { type: 'movePoint', index, p } })}
        />
      </div>

      <Playback
        length={shown.lastStep + 1}
        index={shown.step}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={(step) => `Step ${step} of ${shown.lastStep} · ${shown.stepText}`}
      />

      <NeuronDiagram
        inputs={[
          { name: inputNames[0], value: shown.current?.x1 ?? null, weight: shown.current?.w1 ?? shown.w[0] },
          { name: inputNames[1], value: shown.current?.x2 ?? null, weight: shown.current?.w2 ?? shown.w[1] },
        ]}
        bias={shown.current?.b ?? shown.b}
        sum={shown.current?.sum ?? null}
        output={shown.current?.output ?? null}
        activation="0 or more?"
        ariaLabel="The neuron as a picture: the two inputs are multiplied by their weights, the bias is added, and the output is 1 when the sum is 0 or more"
      />

      <p className="playground-readout" role="status">
        Weights after this step: w₁ = {short(shown.w[0])} · w₂ = {short(shown.w[1])} · bias = {short(shown.b)}
        {shown.current && (
          <>
            <br />
            The neuron answered {shown.current.output} ({className(state.data, shown.current.output)}). The right answer is {shown.current.answer}:{' '}
            <strong>{shown.current.wasWrong ? 'wrong' : 'right'}</strong>.
          </>
        )}
        <br />
        Mistakes in pass {Math.max(1, shown.epoch)} so far: {shown.mistakesSoFar}
      </p>

      <div className="playground-row">
        <button type="button" onClick={() => dispatch({ type: 'newOrder' })}>
          Another order of the points
        </button>
      </div>

      {shown.mistakeBars.length > 0 && (
        <>
          <h4>Mistakes in every pass over the data</h4>
          <div className="plot-small">
            <Plot2D
              xDomain={[0.4, Math.max(3, shown.mistakeBars.length) + 0.6]}
              yDomain={[0, Math.max(5, ...shown.mistakeBars.map((bar) => bar.height)) * 1.1]}
              xLabel="pass over the data"
              yLabel="points that were wrong"
              ariaLabel="One bar for every pass over the data: the number of points that were on the wrong side when the neuron looked at them"
              bars={shown.mistakeBars}
            />
          </div>
        </>
      )}
    </PlaygroundFrame>
  );
}

export const PerceptronPlayground = withPlaygroundBoundary(PerceptronPlaygroundView);
