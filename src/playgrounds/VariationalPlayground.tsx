import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  INITIAL,
  MU_RANGE,
  SIGMA_RANGE,
  activeViPreset,
  reduce,
  view,
  type ViPreset,
} from './variationalState';

const PRESETS: { id: ViPreset; label: string }[] = [
  { id: 'wide', label: 'Wide start (0, 1.5)' },
  { id: 'mode', label: 'Mode-seeking (min KL(q‖p))' },
  { id: 'mass', label: 'Mass-covering (min KL(p‖q))' },
];

function VariationalPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
  const preset = activeViPreset(state);

  return (
    <PlaygroundFrame
      title="Fit a simple curve to a tough posterior (variational inference)"
      onReset={() => dispatch({ type: 'reset' })}
    >
      <div className="playground-row" role="group" aria-label="Choose variational fit preset">
        <span>Preset q(z):</span>
        {PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            aria-pressed={preset === p.id}
            onClick={() => dispatch({ type: 'setPreset', preset: p.id })}
          >
            {p.label}
          </button>
        ))}
      </div>

      <div className="playground-controls">
        <Slider
          id="vi-mu-slider"
          label="Approximation center μ"
          value={state.mu}
          min={MU_RANGE[0]}
          max={MU_RANGE[1]}
          step={0.05}
          defaultValue={INITIAL.mu}
          onChange={(mu) => dispatch({ type: 'setMu', mu })}
        />
        <Slider
          id="vi-sigma-slider"
          label="Approximation spread σ"
          value={state.sigma}
          min={SIGMA_RANGE[0]}
          max={SIGMA_RANGE[1]}
          step={0.05}
          defaultValue={INITIAL.sigma}
          onChange={(sigma) => dispatch({ type: 'setSigma', sigma })}
        />
      </div>

      <div className="playground-readout" role="status">
        <span>
          ELBO = <strong>{shown.metrics.elbo.toFixed(3)}</strong> (ceiling log Z ={' '}
          <strong>{shown.metrics.logZ.toFixed(3)}</strong>) | Reverse KL(q‖p) ={' '}
          <strong>{shown.metrics.reverseKl.toFixed(3)}</strong> | Forward KL(p‖q) ={' '}
          <strong>{shown.metrics.forwardKl.toFixed(3)}</strong>
        </span>
      </div>

      <Plot2D
        xDomain={[-5, 5]}
        yDomain={[0, shown.yMax]}
        xLabel="Latent parameter z"
        yLabel="Density"
        ariaLabel={`Two-peak target posterior compared with Gaussian q(${state.mu.toFixed(2)}, ${state.sigma.toFixed(2)}). ELBO is ${shown.metrics.elbo.toFixed(3)}.`}
        paths={shown.paths}
        points={shown.points}
        hint="Blue = hard two-peak posterior p(z | x); dashed orange = simple Gaussian q(z). Maximizing ELBO equals minimizing KL(q || p)."
      />

      <div className="metric-tiles" role="group" aria-label="Variational inference metrics">
        <MetricTile name="ELBO" value={shown.metrics.elbo.toFixed(3)} meaning={`log Z - KL(q || p); never exceeds ceiling ${shown.metrics.logZ.toFixed(3)}`} />
        <MetricTile name="Reverse KL(q || p)" value={shown.metrics.reverseKl.toFixed(3)} meaning="Zero-forcing: locks tightly onto one peak rather than covering empty valleys" />
        <MetricTile name="Forward KL(p || q)" value={shown.metrics.forwardKl.toFixed(3)} meaning="Mass-covering: stretches wide so both peaks stay covered" />
        <MetricTile name="Gap to evidence" value={shown.gapToEvidence.toFixed(3)} meaning="Exact distance log Z - ELBO = Reverse KL(q || p)" />
      </div>
    </PlaygroundFrame>
  );
}

export const VariationalPlayground = withPlaygroundBoundary(VariationalPlaygroundView);
