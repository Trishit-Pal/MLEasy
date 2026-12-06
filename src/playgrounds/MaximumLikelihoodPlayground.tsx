import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  INITIAL,
  MU_RANGE,
  N_RANGE,
  P_GUESS_RANGE,
  SIGMA_RANGE,
  reduce,
  view,
  type MleMode,
} from './mleState';

const MODES: { id: MleMode; label: string }[] = [
  { id: 'bernoulli', label: 'Coin / click rate (p)' },
  { id: 'gaussian', label: 'Normal commute times (μ, σ)' },
];

function MaximumLikelihoodPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);

  return (
    <PlaygroundFrame title="Find the peak of the log-likelihood" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose distribution family">
        <span>Data model:</span>
        {MODES.map((m) => (
          <button
            key={m.id}
            type="button"
            aria-pressed={state.mode === m.id}
            onClick={() => dispatch({ type: 'setMode', mode: m.id })}
          >
            {m.label}
          </button>
        ))}
      </div>

      {state.mode === 'bernoulli' ? (
        <div className="playground-controls">
          <Slider
            id="mle-n-slider"
            label="Total tries n"
            value={state.n}
            min={N_RANGE[0]}
            max={N_RANGE[1]}
            step={1}
            defaultValue={INITIAL.n}
            onChange={(n) => dispatch({ type: 'setN', n })}
          />
          <Slider
            id="mle-k-slider"
            label="Observed successes k"
            value={state.k}
            min={1}
            max={state.n - 1}
            step={1}
            defaultValue={INITIAL.k}
            onChange={(k) => dispatch({ type: 'setK', k })}
          />
          <Slider
            id="mle-p-slider"
            label="Your guess p"
            value={state.pGuess}
            min={P_GUESS_RANGE[0]}
            max={P_GUESS_RANGE[1]}
            step={0.01}
            defaultValue={INITIAL.pGuess}
            format={(v) => v.toFixed(2)}
            onChange={(p) => dispatch({ type: 'setPGuess', p })}
          />
        </div>
      ) : (
        <div className="playground-controls">
          <Slider
            id="mle-mu-slider"
            label="Your guess μ"
            value={state.muGuess}
            min={MU_RANGE[0]}
            max={MU_RANGE[1]}
            step={0.2}
            defaultValue={INITIAL.muGuess}
            format={(v) => v.toFixed(1)}
            onChange={(mu) => dispatch({ type: 'setMuGuess', mu })}
          />
          <Slider
            id="mle-sigma-slider"
            label="Your guess σ"
            value={state.sigmaGuess}
            min={SIGMA_RANGE[0]}
            max={SIGMA_RANGE[1]}
            step={0.2}
            defaultValue={INITIAL.sigmaGuess}
            format={(v) => v.toFixed(1)}
            onChange={(sigma) => dispatch({ type: 'setSigmaGuess', sigma })}
          />
        </div>
      )}

      <div className="playground-readout" role="status">
        <span>Peak: <strong>{shown.mleValue}</strong></span>
        <span>Your guess ℓ = {shown.guessLl.toFixed(2)} (gap below peak: {shown.llGap.toFixed(2)})</span>
      </div>

      <Plot2D
        xDomain={shown.xDomain}
        yDomain={shown.yDomain}
        xLabel={shown.xLabel}
        yLabel={shown.yLabel}
        ariaLabel={shown.ariaLabel}
        paths={shown.paths}
        points={shown.points}
        hint="Star = MLE peak where slope is zero. Diamond = your trial parameter value."
      />

      <div className="metric-tiles" role="group" aria-label="Likelihood summary metrics">
        <MetricTile name="MLE estimate" value={shown.mleValue} meaning="Where the log-likelihood curve hits its top" />
        <MetricTile name="Peak log-likelihood" value={shown.peakLl.toFixed(3)} meaning="Highest log score achievable on this sample" />
        <MetricTile name="Approx SE" value={shown.seEstimate.toFixed(3)} meaning="Uncertainty set by the peak curvature" />
        <MetricTile name={shown.extraLabel} value={shown.extraValue} meaning={state.mode === 'bernoulli' ? 'Sharper peak when n grows' : 'MLE divides squared residuals by n, not n − 1'} />
      </div>
    </PlaygroundFrame>
  );
}

export const MaximumLikelihoodPlayground = withPlaygroundBoundary(MaximumLikelihoodPlaygroundView);
