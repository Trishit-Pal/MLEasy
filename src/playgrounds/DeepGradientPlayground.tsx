import { useId, useMemo, useState } from 'react';
import { plainNumber, short } from '../components/plot/format';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { DEEP_LAYERS, DEEP_SCALE_RANGE, DEEP_SIZES, view, type DeepActivation } from './deepGradientState';
import { parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DEEP_LABELS: Record<DeepActivation, string> = { relu: 'ReLU', tanh: 'Tanh', sigmoid: 'Sigmoid' };
const DEEP_START = { activation: 'relu' as DeepActivation, scale: 1.4 };

/** How big the gradient is in each layer of a deep network, before any training, for a chosen size of the starting weights. */
function DeepGradientPlaygroundView() {
  const id = useId();
  const [activation, setActivation] = useState<DeepActivation>(DEEP_START.activation);
  const [scale, setScale] = useState(DEEP_START.scale);
  const shown = useMemo(() => view(activation, scale), [activation, scale]);
  const reset = () => {
    setActivation(DEEP_START.activation);
    setScale(DEEP_START.scale);
  };

  return (
    <PlaygroundFrame title="The gradient in every layer of a deep network" onReset={reset} message={null}>
      <p className="playground-note">
        A network with {DEEP_SIZES.length - 2} hidden layers of {DEEP_SIZES[1]} neurons, before its first training step. The graph shows how big the gradients of the weights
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
          <select id={`${id}-deep-activation`} value={activation} onChange={(event) => { const next = parseOptionKey(event.target.value, DEEP_LABELS); if (next) setActivation(next); }}>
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

export const DeepGradientPlayground = withPlaygroundBoundary(DeepGradientPlaygroundView);
