import { useId, useMemo, useReducer, useState } from 'react';
import { ClassControls } from '../components/plot/ClassControls';
import { short } from '../components/plot/format';
import { NetworkDiagram } from '../components/plot/NetworkDiagram';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import type { ClassDatasetId } from '../ml/classData';
import {
  ACTIVATION_DOMAIN,
  INITIAL,
  LAYER_RANGE,
  LEARNING_RATE_RANGE,
  NEURON_RANGE,
  POINT_CAP,
  STEP_RANGE,
  activationView,
  computeRun,
  reduce,
  view,
  type HiddenChoice,
} from './networkState';

const DATASETS: ClassDatasetId[] = ['moons', 'circles', 'xor', 'blobs', 'overlap'];
const ACTIVATION_LABELS: Record<HiddenChoice, string> = {
  tanh: 'Tanh',
  relu: 'ReLU',
  sigmoid: 'Sigmoid',
  identity: 'None (the sum goes on unchanged)',
};
const percent = (share: number) => `${Math.round(share * 100)}%`;
/** The surface rises where the second group lies. This view looks at it from the front left, a little from above. */
const SURFACE_VIEW = { x: -1.4, y: -1.6, z: 1.2 };

/** A small network is trained on two groups. The learner chooses its size and its activation function. */
export function NetworkPlayground() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const [resets, countReset] = useReducer((count: number) => count + 1, 0);
  const reset = () => {
    dispatch({ type: 'reset' });
    countReset();
  };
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
          <select id={`${id}-activation`} value={state.activation} onChange={(event) => dispatch({ type: 'setActivation', activation: event.target.value as HiddenChoice })}>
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

const VALUE_DOMAIN: [number, number] = [-1.25, 3.25];

/** The four activation functions and their slopes, with a movable input. */
export function ActivationPlayground() {
  const [z, setZ] = useState(1);
  const shown = useMemo(() => activationView(z), [z]);
  const inGraph = (y: number) => y >= VALUE_DOMAIN[0] && y <= VALUE_DOMAIN[1];

  return (
    <PlaygroundFrame title="Four activation functions and their slopes" onReset={() => setZ(1)} message={null}>
      <div className="plot-small">
        <Plot2D
          xDomain={ACTIVATION_DOMAIN}
          yDomain={VALUE_DOMAIN}
          xLabel="the weighted sum z that comes in"
          yLabel="what the neuron sends on"
          ariaLabel="Four curves: the step, the sigmoid, tanh and ReLU, each with a mark at the chosen input"
          paths={shown.curves.map((curve) => ({ ...curve, points: curve.points.filter((p) => inGraph(p.y)) }))}
          points={shown.marks.filter((mark) => inGraph(mark.y))}
        />
      </div>

      <div className="playground-controls">
        <Slider
          id="activation-input-slider"
          label="The weighted sum z"
          value={shown.z}
          min={ACTIVATION_DOMAIN[0]}
          max={ACTIVATION_DOMAIN[1]}
          step={0.1}
          defaultValue={1}
          format={short}
          onChange={setZ}
        />
      </div>

      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Function</th>
              <th scope="col">Output for z = {short(shown.z)}</th>
              <th scope="col">Slope there</th>
            </tr>
          </thead>
          <tbody>
            {shown.rows.map((row) => (
              <tr key={row.id}>
                <th scope="row">{row.name}</th>
                <td>{short(row.value)}</td>
                <td>{short(row.slope)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h4>The slopes</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={ACTIVATION_DOMAIN}
          yDomain={[-0.05, 1.1]}
          xLabel="the weighted sum z that comes in"
          yLabel="slope of the function"
          ariaLabel="The slope of each of the four functions, each with a mark at the chosen input"
          paths={shown.slopes}
          points={shown.slopeMarks}
        />
      </div>
      <p className="playground-note">
        A weight learns through the slope of its neuron. Where the slope is almost 0, the neuron learns almost nothing. The step has a slope of
        0 everywhere, so a network of step neurons cannot be trained with gradient descent.
      </p>
    </PlaygroundFrame>
  );
}
