import { useId, useMemo, useReducer } from 'react';
import { ClassControls } from '../components/plot/ClassControls';
import { percent, short } from '../components/plot/format';
import { NetworkDiagram } from '../components/plot/NetworkDiagram';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClassDatasetId } from '../ml/classData';
import { INITIAL, LAYER_RANGE, LEARNING_RATE_RANGE, NEURON_RANGE, POINT_CAP, STEP_RANGE, computeRun, reduce, view, type HiddenChoice } from './networkState';
import { parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClassDatasetId[] = ['moons', 'circles', 'xor', 'blobs', 'overlap'];
const ACTIVATION_LABELS: Record<HiddenChoice, string> = {
  tanh: 'Tanh',
  relu: 'ReLU',
  sigmoid: 'Sigmoid',
  identity: 'None (the sum goes on unchanged)',
};
/** The surface rises where the second group lies. This view looks at it from the front left, a little from above. */
const SURFACE_VIEW = { x: -1.2, y: -1.5, z: 1.9 };

/** A small network is trained on two groups. The learner chooses its size and its activation function. */
function NetworkPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  // Training only runs again when the data or a setting changes, not on every playback frame.
  const run = useMemo(() => computeRun(state), [state.data, state.layers, state.neurons, state.activation, state.learningRate, state.steps, state.seed]);
  const shown = useMemo(() => view(state, run), [state, run]);
  const inputNames = state.data.csv ? [state.data.csv.names[0], state.data.csv.names[1]] : ['x₁', 'x₂'];

  return (
    <PlaygroundFrame title="Train a small network" onReset={reset} message={shown.message}>
      <ClassControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? state.data.csv.names[0] : 'first input (x₁)'}
          yLabel={state.data.csv ? state.data.csv.names[1] : 'second input (x₂)'}
          ariaLabel="Points of two groups, and a tint that shows which group the network answers at every place"
          points={shown.points}
          heatmap={shown.regions ?? undefined}
          hint="The tint shows the answer of the network at every place. Click to add a point, or drag a point to move it."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) => dispatch({ type: 'data', action: { type: 'movePoint', index, p } })}
        />
      </div>

      <Playback
        key={`playback-${resets}`}
        length={shown.lastStep + 1}
        index={shown.step}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={() =>
          shown.loss === null
            ? 'No training'
            : `Training step ${shown.trainingStep} · loss = ${short(shown.loss)} · right for ${percent(shown.accuracy ?? 0)} of the points · ${shown.stepText}`
        }
      />

      {shown.deadNeurons && (
        <p className="playground-readout" role="status">
          ReLU neurons that give 0 for every point (they cannot learn any more): {shown.deadNeurons.dead} of {shown.deadNeurons.total}
        </p>
      )}

      <div className="playground-controls">
        <Slider
          id="layers-slider"
          label="Hidden layers"
          value={state.layers}
          min={LAYER_RANGE[0]}
          max={LAYER_RANGE[1]}
          step={1}
          defaultValue={INITIAL.layers}
          onChange={(layers) => dispatch({ type: 'setLayers', layers })}
        />
        <Slider
          id="neurons-slider"
          label="Neurons in each hidden layer"
          value={state.neurons}
          min={NEURON_RANGE[0]}
          max={NEURON_RANGE[1]}
          step={1}
          defaultValue={INITIAL.neurons}
          onChange={(neurons) => dispatch({ type: 'setNeurons', neurons })}
        />
        <Slider
          id="network-rate-slider"
          label="Learning rate"
          value={state.learningRate}
          min={LEARNING_RATE_RANGE[0]}
          max={LEARNING_RATE_RANGE[1]}
          step={0.05}
          defaultValue={INITIAL.learningRate}
          format={short}
          onChange={(learningRate) => dispatch({ type: 'setLearningRate', learningRate })}
        />
        <Slider
          id="network-steps-slider"
          label="Number of training steps"
          value={state.steps}
          min={STEP_RANGE[0]}
          max={STEP_RANGE[1]}
          step={100}
          defaultValue={INITIAL.steps}
          onChange={(steps) => dispatch({ type: 'setSteps', steps })}
        />
      </div>

      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-activation`}>Activation function of the hidden neurons</label>
          <select id={`${id}-activation`} value={state.activation} onChange={(event) => { const activation = parseOptionKey(event.target.value, ACTIVATION_LABELS); if (activation) dispatch({ type: 'setActivation', activation }); }}>
            {(Object.keys(ACTIVATION_LABELS) as HiddenChoice[]).map((choice) => (
              <option key={choice} value={choice}>
                {ACTIVATION_LABELS[choice]}
              </option>
            ))}
          </select>
        </span>
        <button type="button" onClick={() => dispatch({ type: 'newStart' })}>
          New random start
        </button>
      </div>

      {shown.network && (
        <>
          <h4>The network at this step</h4>
          <NetworkDiagram
            network={shown.network}
            inputNames={inputNames}
            outputName="chance"
            ariaLabel={`A network with ${shown.sizes.slice(1, -1).join(' and ')} hidden neurons between the two inputs and one output. Every line is one weight.`}
          />
          <p className="playground-note">
            Every line is one weight. A thick line is a big weight. A solid blue line is a positive weight, and a dashed orange line a negative
            one. The inputs are scaled before they go in (mean 0, spread 1), as in the lesson on feature scaling.
          </p>

          <h4>The loss during training</h4>
          <div className="plot-small">
            <Plot2D
              xDomain={[0, Math.max(1, state.steps)]}
              yDomain={[0, shown.lossTop]}
              xLabel="training step"
              yLabel="loss"
              ariaLabel="Graph of the loss during training, up to the step that is shown"
              paths={[{ id: 'loss', points: shown.lossCurve, series: 0, label: 'Log loss on all the points', headIndex: shown.lossCurve.length - 1 }]}
            />
          </div>

          <h4>The chance of the second group, as a surface</h4>
          <p className="playground-note">
            The floor is the graph above. The height is the chance (0 to 1) that the network gives to the second group. Every data point is drawn
            at height 0 (first group) or 1 (second group). Drag to turn the picture.
          </p>
          <Surface3D
            x={shown.surface.x}
            y={shown.surface.y}
            z={shown.surface.z}
            xLabel="x₁"
            yLabel="x₂"
            zLabel="chance"
            ariaLabel="The chance of the second group drawn as a bent surface over the two inputs: high where the second group lies, low where the first group lies"
            points={shown.surface.points}
            eye={SURFACE_VIEW}
            fallbackSrc="/fallback/network-surface.png"
            fallbackAlt="A surface over the two inputs that is near 1 along one half moon and near 0 along the other, with a bent slope between them"
          />
        </>
      )}
    </PlaygroundFrame>
  );
}

export const NetworkPlayground = withPlaygroundBoundary(NetworkPlaygroundView);
