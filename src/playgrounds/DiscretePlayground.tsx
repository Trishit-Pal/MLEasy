import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { short } from '../components/plot/format';
import { clamp } from '../components/plot/geometry';
import {
  GEOMETRIC_P_RANGE,
  INITIAL,
  N_RANGE,
  P_RANGE,
  RATE_RANGE,
  reduce,
  view,
  type Kind,
} from './discreteState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const CHOICES: { kind: Kind; label: string }[] = [
  { kind: 'bernoulli', label: 'Bernoulli' },
  { kind: 'binomial', label: 'Binomial' },
  { kind: 'geometric', label: 'Geometric' },
  { kind: 'poisson', label: 'Poisson' },
];

// What each tile says beside its number: the formula of the lesson.
const MEAN_FORMULA: Record<Kind, string> = { bernoulli: 'p', binomial: 'n × p', geometric: '1 / p', poisson: 'λ' };
const VARIANCE_FORMULA: Record<Kind, string> = {
  bernoulli: 'p × (1 − p)',
  binomial: 'n × p × (1 − p)',
  geometric: '(1 − p) / p²',
  poisson: 'λ, the same as the mean',
};
const VALUE_NAME: Record<Kind, string> = {
  bernoulli: 'k = 1 means success',
  binomial: 'k = number of successes',
  geometric: 'k = the try of the first success',
  poisson: 'k = number of events',
};

/** Pick a distribution, move its numbers, and read its bars, mean, variance and the chance of at most k. */
function DiscretePlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
  const pRange = state.kind === 'geometric' ? GEOMETRIC_P_RANGE : P_RANGE;

  return (
    <PlaygroundFrame title="Four ways to count chance" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose a distribution">
        <span>Distribution:</span>
        {CHOICES.map((choice) => (
          <button
            key={choice.kind}
            type="button"
            aria-pressed={state.kind === choice.kind}
            onClick={() => dispatch({ type: 'setKind', kind: choice.kind })}
          >
            {choice.label}
          </button>
        ))}
      </div>

      <div className="playground-controls">
        {state.kind === 'binomial' && (
          <Slider
            id="n-slider"
            label="Number of tries n"
            value={state.n}
            min={N_RANGE[0]}
            max={N_RANGE[1]}
            step={1}
            defaultValue={INITIAL.n}
            onChange={(n) => dispatch({ type: 'setN', n })}
          />
        )}
        {state.kind !== 'poisson' && (
          <Slider
            id="p-slider"
            label="Chance of success p"
            value={state.p}
            min={pRange[0]}
            max={pRange[1]}
            step={0.01}
            defaultValue={INITIAL.p}
            format={(value) => value.toFixed(2)}
            onChange={(p) => dispatch({ type: 'setP', p })}
          />
        )}
        {state.kind === 'poisson' && (
          <Slider
            id="rate-slider"
            label="Average rate λ (events per interval)"
            value={state.rate}
            min={RATE_RANGE[0]}
            max={RATE_RANGE[1]}
            step={0.1}
            defaultValue={INITIAL.rate}
            format={(value) => value.toFixed(1)}
            onChange={(rate) => dispatch({ type: 'setRate', rate })}
          />
        )}
        <Slider
          id="k-slider"
          label="k for “at most k”"
          value={state.k}
          min={shown.kRange[0]}
          max={shown.kRange[1]}
          step={1}
          defaultValue={clamp(INITIAL.k, shown.kRange)}
          hint={VALUE_NAME[state.kind]}
          onChange={(k) => dispatch({ type: 'setK', k })}
        />
      </div>

      {state.kind === 'binomial' && (
        <div className="playground-row">
          <label>
            <input type="checkbox" checked={state.compare} onChange={(event) => dispatch({ type: 'setCompare', compare: event.target.checked })} /> Show the
            Poisson with the same mean (λ = n × p)
          </label>
        </div>
      )}

      <Plot2D
        xDomain={shown.xDomain}
        yDomain={shown.yDomain}
        xLabel="k"
        yLabel="chance of exactly k"
        ariaLabel="Bar chart of the chance of each value k, with lines at the mean and one spread each side of it"
        bars={shown.bars}
        paths={shown.marks}
        points={shown.compare?.points ?? []}
        hint={`Each bar is the chance of one value k. The solid bars are the values up to your k. The green line marks the mean and the two dashed lines mark one spread each side of it.${
          shown.compare ? ' The diamonds are the chances of the Poisson with the same mean.' : ''
        }`}
      />

      <p className="playground-readout" role="status">
        {shown.readout}
      </p>

      <div className="metric-tiles" role="status" aria-label="Mean, variance, spread and the chance of at most k">
        <MetricTile name="Mean" value={short(shown.mean)} meaning={MEAN_FORMULA[state.kind]} />
        <MetricTile name="Variance" value={short(shown.variance)} meaning={VARIANCE_FORMULA[state.kind]} />
        <MetricTile name="Spread σ" value={short(shown.spread)} meaning="square root of the variance" />
        <MetricTile name="Chance of at most k" value={short(shown.atMost)} meaning={`the bars from the first value up to k = ${state.k}`} />
        {shown.compare && (
          <MetricTile name="Biggest gap to the Poisson" value={short(shown.compare.biggestGap)} meaning={`dots: Poisson with λ = ${short(shown.compare.rate)}`} />
        )}
      </div>
    </PlaygroundFrame>
  );
}

export const DiscretePlayground = withPlaygroundBoundary(DiscretePlaygroundView);
