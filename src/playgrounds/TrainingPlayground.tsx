import { useId, useMemo, useReducer, useState } from 'react';
import { plainNumber, short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { useIsBrowser } from '../components/plot/useIsBrowser';
import {
  BATCH_SIZES,
  DEEP_LAYERS,
  DEEP_SCALE_RANGE,
  DROPOUT_RANGE,
  GRAPH_DOMAIN,
  INITIAL,
  LEARNING_RATE_RANGE,
  PATIENCE_RANGE,
  SCALE_RANGE,
  STEPS,
  WEIGHT_DECAY_RANGE,
  computeRun,
  deepView,
  reduce,
  view,
  type DeepActivation,
} from './trainingState';

const percent = (share: number) => `${Math.round(share * 100)}%`;

const TITLE = 'Learn the pattern, not the noise';

/**
 * One network on noisy data, with points held back. The learner switches the training tricks on and off.
 * It trains only in the browser: 1,500 steps of a network that learns noise magnify the tiny differences between
 * the engine that builds the page and the one in the browser, so the built page shows a placeholder instead.
 */
export function TrainingPlayground() {
  const isBrowser = useIsBrowser();
  if (!isBrowser) {
    return (
      <PlaygroundFrame title={TITLE} onReset={() => undefined} message={null}>
        <p className="playground-note playground-waiting">The network is trained in your browser when this part of the page is shown.</p>
      </PlaygroundFrame>
    );
  }
  return <TrainingPlaygroundInBrowser />;
}

function TrainingPlaygroundInBrowser() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const [resets, countReset] = useReducer((count: number) => count + 1, 0);
  const reset = () => {
    dispatch({ type: 'reset' });
    countReset();
  };
  // Training only runs again when a setting changes, not on every playback frame.
  const run = useMemo(
    () => computeRun(state),
    [state.scale, state.batchSize, state.learningRate, state.weightDecay, state.dropout, state.earlyStopping, state.patience, state.seed],
  );
  const shown = useMemo(() => view(state, run), [state, run]);

  return (
    <PlaygroundFrame title={TITLE} onReset={reset} message={shown.message}>
      <p className="playground-note">
        Marks without a ring are the 80 training points. Marks with a ring are 80 more points that are held back: the network never trains on
        them. They show how well it does on new data. The network has 2 hidden layers of 8 neurons.
      </p>
      <div className="plot-square">
        <Plot2D
          xDomain={GRAPH_DOMAIN}
          yDomain={GRAPH_DOMAIN}
          xLabel="first input (x₁)"
          yLabel="second input (x₂)"
          ariaLabel="Two noisy groups of points. Points with a ring are held back. The tint shows which group the network answers at every place."
          points={shown.points}
          heatmap={shown.regions}
        />
      </div>

      <Playback
        key={`playback-${resets}`}
        length={shown.lastStep + 1}
        index={shown.step}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={() => `Training step ${shown.trainingStep} · ${shown.stepText}`}
      />

      <p className="playground-readout" role="status">
        Training loss: <strong>{short(shown.trainLoss)}</strong> (right for {percent(shown.trainAccuracy)}) · validation loss:{' '}
        <strong>{short(shown.validationLoss)}</strong> (right for {percent(shown.validationAccuracy)})
        <br />
        Size of the weights: {short(shown.weightSize)}
        <br />
        Lowest validation loss of this run: {short(shown.best.loss)} at step {shown.best.step}
        <br />
        The network that is kept: step {shown.kept.step}, validation loss {short(shown.kept.validationLoss)} (right for{' '}
        {percent(shown.kept.validationAccuracy)})
      </p>

      <h4>The two losses during training</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={[0, STEPS]}
          yDomain={[0, shown.lossTop]}
          xLabel="training step"
          yLabel="loss"
          ariaLabel="Two curves: the loss on the training points and the loss on the held-back points, up to the step that is shown. A diamond marks the lowest validation loss."
          paths={[
            { id: 'train', points: shown.trainCurve, series: 0, label: 'Training loss' },
            { id: 'validation', points: shown.validationCurve, series: 1, label: 'Validation loss (held-back points)' },
          ]}
          points={shown.best.step <= shown.trainingStep ? [{ x: shown.best.step, y: shown.best.loss, series: 1, shape: 'diamond', ring: true }] : []}
        />
      </div>

      <div className="playground-controls">
        <Slider
          id="decay-slider"
          label="Weight decay"
          value={state.weightDecay}
          min={WEIGHT_DECAY_RANGE[0]}
          max={WEIGHT_DECAY_RANGE[1]}
          step={0.001}
          defaultValue={INITIAL.weightDecay}
          format={short}
          onChange={(weightDecay) => dispatch({ type: 'setWeightDecay', weightDecay })}
        />
        <Slider
          id="dropout-slider"
          label="Dropout (share of hidden neurons switched off in each step)"
          value={state.dropout}
          min={DROPOUT_RANGE[0]}
          max={DROPOUT_RANGE[1]}
          step={0.05}
          defaultValue={INITIAL.dropout}
          format={percent}
          onChange={(dropout) => dispatch({ type: 'setDropout', dropout })}
        />
        <Slider
          id="start-size-slider"
          label="Size of the starting weights"
          value={state.scale}
          min={SCALE_RANGE[0]}
          max={SCALE_RANGE[1]}
          step={0.1}
          defaultValue={INITIAL.scale}
          format={short}
          onChange={(scale) => dispatch({ type: 'setScale', scale })}
        />
        <Slider
          id="training-rate-slider"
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
          id="patience-slider"
          label="Patience of early stopping (steps to wait for a better validation loss)"
          value={state.patience}
          min={PATIENCE_RANGE[0]}
          max={PATIENCE_RANGE[1]}
          step={15}
          defaultValue={INITIAL.patience}
          disabled={!state.earlyStopping}
          onChange={(patience) => dispatch({ type: 'setPatience', patience })}
        />
      </div>

      <div className="playground-row">
        <label>
          <input type="checkbox" checked={state.earlyStopping} onChange={(event) => dispatch({ type: 'setEarlyStopping', on: event.target.checked })} /> Early
          stopping
        </label>
        <span className="field">
          <label htmlFor={`${id}-batch`}>Points in each step (mini-batch)</label>
          <select id={`${id}-batch`} value={state.batchSize} onChange={(event) => dispatch({ type: 'setBatchSize', batchSize: Number(event.target.value) })}>
            {BATCH_SIZES.map((size) => (
              <option key={size} value={size}>
                {size === 80 ? 'All 80 points' : size === 1 ? '1 point' : `${size} points`}
              </option>
            ))}
          </select>
        </span>
        <button type="button" onClick={() => dispatch({ type: 'newStart' })}>
          New random start
        </button>
      </div>
    </PlaygroundFrame>
  );
}

const DEEP_LABELS: Record<DeepActivation, string> = { relu: 'ReLU', tanh: 'Tanh', sigmoid: 'Sigmoid' };
const DEEP_START = { activation: 'relu' as DeepActivation, scale: 1.4 };

/** How big the gradient is in each layer of a deep network, before any training, for a chosen size of the starting weights. */
export function DeepGradientPlayground() {
  const id = useId();
  const [activation, setActivation] = useState<DeepActivation>(DEEP_START.activation);
  const [scale, setScale] = useState(DEEP_START.scale);
  const shown = useMemo(() => deepView(activation, scale), [activation, scale]);
  const reset = () => {
    setActivation(DEEP_START.activation);
    setScale(DEEP_START.scale);
  };

  return (
    <PlaygroundFrame title="The gradient in every layer of a deep network" onReset={reset} message={null}>
      <p className="playground-note">
        A network with 8 hidden layers of 16 neurons, before its first training step. The graph shows how big the gradients of the weights
        are in each layer. Layer 1 is next to the inputs, and layer {DEEP_LAYERS} is the output.
      </p>
      <div className="plot-small">
        <Plot2D
          xDomain={[0.5, DEEP_LAYERS + 0.5]}
          yDomain={[-14, 3]}
          xLabel="layer (1 = next to the inputs)"
          yLabel="size of the gradient, as a power of ten"
          ariaLabel="The size of the gradient in each of the nine layers, drawn as a power of ten: minus 3 stands for 0.001"
          paths={[{ id: 'sizes', points: shown.curve, series: 0, label: 'Mean size of the gradient (−3 stands for 0.001, 0 for 1)' }]}
          points={shown.curve.map((p) => ({ x: p.x, y: p.y, series: 0, shape: 'circle' as const }))}
        />
      </div>
      <p className="playground-readout" role="status">
        Layer 1: {plainNumber(shown.sizes[0])} · layer {DEEP_LAYERS}: {plainNumber(shown.sizes[DEEP_LAYERS - 1])}
        <br />
        {shown.verdict}
      </p>
      <div className="playground-controls">
        <Slider
          id="deep-size-slider"
          label="Size of the starting weights"
          value={scale}
          min={DEEP_SCALE_RANGE[0]}
          max={DEEP_SCALE_RANGE[1]}
          step={0.1}
          defaultValue={DEEP_START.scale}
          format={short}
          onChange={setScale}
        />
      </div>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-deep-activation`}>Activation function</label>
          <select id={`${id}-deep-activation`} value={activation} onChange={(event) => setActivation(event.target.value as DeepActivation)}>
            {(Object.keys(DEEP_LABELS) as DeepActivation[]).map((choice) => (
              <option key={choice} value={choice}>
                {DEEP_LABELS[choice]}
              </option>
            ))}
          </select>
        </span>
      </div>
    </PlaygroundFrame>
  );
}
