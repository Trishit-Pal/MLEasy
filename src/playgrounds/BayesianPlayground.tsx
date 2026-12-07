import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  INITIAL,
  N_RANGE,
  PRIOR_RANGE,
  activePriorPreset,
  reduce,
  view,
  type PriorPreset,
} from './bayesianState';

const PRESETS: { id: PriorPreset; label: string }[] = [
  { id: 'flat', label: 'Flat Beta(1, 1)' },
  { id: 'weak', label: 'Balanced Beta(2, 2)' },
  { id: 'strongLow', label: 'Skeptical Beta(6, 14)' },
];

function BayesianPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
  const preset = activePriorPreset(state);

  return (
    <PlaygroundFrame title="Update a Beta prior into a posterior" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose Beta prior preset">
        <span>Prior preset:</span>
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
          id="bay-a0-slider"
          label="Prior successes α₀"
          value={state.alpha0}
          min={PRIOR_RANGE[0]}
          max={PRIOR_RANGE[1]}
          step={1}
          defaultValue={INITIAL.alpha0}
          onChange={(alpha0) => dispatch({ type: 'setAlpha0', alpha0 })}
        />
        <Slider
          id="bay-b0-slider"
          label="Prior failures β₀"
          value={state.beta0}
          min={PRIOR_RANGE[0]}
          max={PRIOR_RANGE[1]}
          step={1}
          defaultValue={INITIAL.beta0}
          onChange={(beta0) => dispatch({ type: 'setBeta0', beta0 })}
        />
        <Slider
          id="bay-n-slider"
          label="Observed trials n"
          value={state.n}
          min={N_RANGE[0]}
          max={N_RANGE[1]}
          step={1}
          defaultValue={INITIAL.n}
          onChange={(n) => dispatch({ type: 'setN', n })}
        />
        <Slider
          id="bay-k-slider"
          label="Observed successes k"
          value={state.k}
          min={0}
          max={state.n}
          step={1}
          defaultValue={INITIAL.k}
          onChange={(k) => dispatch({ type: 'setK', k })}
        />
      </div>

      <div className="playground-readout" role="status">
        <span>
          Posterior: <strong>Beta({shown.post.alphaPost}, {shown.post.betaPost})</strong> | 95% credible CI ={' '}
          <strong>[{shown.post.ci[0].toFixed(3)}, {shown.post.ci[1].toFixed(3)}]</strong>
        </span>
      </div>

      <Plot2D
        xDomain={[0, 1]}
        yDomain={[0, shown.yMax]}
        xLabel="Unknown probability θ"
        yLabel="Density"
        ariaLabel={`Beta(${shown.post.alphaPost}, ${shown.post.betaPost}) posterior curve peaking at MAP ${shown.post.mode?.toFixed(3) ?? 'boundary'}`}
        paths={shown.paths}
        points={shown.points}
        hint="Green thin = Prior, gray thin = scaled Likelihood (data alone), solid blue = updated Posterior (star = MAP)."
      />

      <div className="metric-tiles" role="group" aria-label="Bayesian vs MLE metrics">
        <MetricTile name="Posterior mean" value={shown.post.mean.toFixed(3)} meaning="(α₀ + k) / (α₀ + β₀ + n)" />
        <MetricTile name="MAP vs MLE" value={`${shown.post.mode !== null ? shown.post.mode.toFixed(3) : 'edge'} vs ${shown.post.mle.toFixed(3)}`} meaning="Under flat Beta(1, 1), MAP equals MLE exactly" />
        <MetricTile name="95% credible CI" value={`[${shown.post.ci[0].toFixed(3)}, ${shown.post.ci[1].toFixed(3)}]`} meaning="Direct 95% posterior probability range for θ" />
        <MetricTile name="Frequentist Wilson CI" value={`[${shown.freq.wilson[0].toFixed(3)}, ${shown.freq.wilson[1].toFixed(3)}]`} meaning="Procedure capture band ignoring prior pseudo-counts" />
      </div>
    </PlaygroundFrame>
  );
}

export const BayesianPlayground = withPlaygroundBoundary(BayesianPlaygroundView);
