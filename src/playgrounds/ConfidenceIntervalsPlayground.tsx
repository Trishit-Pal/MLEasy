import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  INITIAL,
  N_RANGE,
  PROP_N_RANGE,
  SIGMA_RANGE,
  TRIALS,
  TRUE_MU,
  reduce,
  viewIntervals,
  viewProportion,
  type CiMode,
  type ConfidenceLevel,
} from './ciState';

const MODES: { id: CiMode; label: string }[] = [
  { id: 'intervals', label: '30 repeated Student-t intervals' },
  { id: 'proportion', label: 'Proportion CI: Wald vs Wilson' },
];

const LEVELS: ConfidenceLevel[] = [0.9, 0.95, 0.99];

function ConfidenceIntervalsPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const intervalsView = useMemo(() => (state.mode === 'intervals' ? viewIntervals(state) : null), [state]);
  const propView = useMemo(() => (state.mode === 'proportion' ? viewProportion(state) : null), [state]);
  const pct = Math.round(state.confidence * 100);

  return (
    <PlaygroundFrame title="Confidence intervals across repeated samples" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose interval demonstration">
        <span>View:</span>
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
      <div className="playground-row" role="group" aria-label="Choose confidence level">
        <span>Confidence level:</span>
        {LEVELS.map((lv) => (
          <button
            key={lv}
            type="button"
            aria-pressed={state.confidence === lv}
            onClick={() => dispatch({ type: 'setConfidence', confidence: lv })}
          >
            {Math.round(lv * 100)}%
          </button>
        ))}
      </div>

      {state.mode === 'intervals' && intervalsView ? (
        <>
          <div className="playground-controls">
            <Slider
              id="ci-n-slider"
              label="Sample size n"
              value={state.n}
              min={N_RANGE[0]}
              max={N_RANGE[1]}
              step={1}
              defaultValue={INITIAL.n}
              onChange={(n) => dispatch({ type: 'setN', n })}
            />
            <Slider
              id="ci-sigma-slider"
              label="True spread σ"
              value={state.sigma}
              min={SIGMA_RANGE[0]}
              max={SIGMA_RANGE[1]}
              step={0.5}
              defaultValue={INITIAL.sigma}
              format={(v) => v.toFixed(1)}
              onChange={(sigma) => dispatch({ type: 'setSigma', sigma })}
            />
            <div className="playground-row">
              <button type="button" onClick={() => dispatch({ type: 'resample' })}>
                Draw {TRIALS} new samples
              </button>
            </div>
          </div>

          <div className="playground-readout" role="status">
            <span>
              <strong>{intervalsView.sim.hitCount} / {TRIALS}</strong> intervals cover true μ = {TRUE_MU} ({(intervalsView.sim.coverage * 100).toFixed(1)}% hit rate; target {pct}%)
            </span>
          </div>

          <Plot2D
            xDomain={intervalsView.xDomain}
            yDomain={intervalsView.yDomain}
            xLabel="Estimated mean and confidence interval"
            yLabel="Sample number (1 to 30)"
            ariaLabel={`${TRIALS} ${pct}% confidence intervals of sample size ${state.n}; ${intervalsView.sim.hitCount} cover true mean ${TRUE_MU}`}
            paths={intervalsView.paths}
            points={intervalsView.points}
            hint="Blue bars cover the true mean line (x = 10); orange-red bars with × miss it by random sampling luck."
          />

          <div className="metric-tiles" role="group" aria-label="Confidence interval summary">
            <MetricTile name="Empirical coverage" value={`${intervalsView.sim.hitCount} / ${TRIALS}`} meaning={`Long-run target at ${pct}% confidence`} />
            <MetricTile name="Average width" value={intervalsView.sim.meanWidth.toFixed(2)} meaning="Higher confidence or larger σ widens bars; larger n narrows them" />
            <MetricTile
              name="Commute lesson sample"
              value={`[${intervalsView.commuteCi.low.toFixed(2)}, ${intervalsView.commuteCi.high.toFixed(2)}]`}
              meaning={`9 commute times (${pct}% Student-t interval, df = 8)`}
            />
          </div>
        </>
      ) : propView ? (
        <>
          <div className="playground-controls">
            <Slider
              id="ci-prop-n-slider"
              label="Total trials n"
              value={state.propN}
              min={PROP_N_RANGE[0]}
              max={PROP_N_RANGE[1]}
              step={1}
              defaultValue={INITIAL.propN}
              onChange={(n) => dispatch({ type: 'setPropN', n })}
            />
            <Slider
              id="ci-prop-k-slider"
              label="Successes k"
              value={state.propK}
              min={0}
              max={state.propN}
              step={1}
              defaultValue={INITIAL.propK}
              onChange={(k) => dispatch({ type: 'setPropK', k })}
            />
          </div>

          <div className="playground-readout" role="status">
            <span>p̂ = {propView.res.pHat.toFixed(3)} ({state.propK}/{state.propN})</span>
            <span>
              {propView.waldOutOfBounds
                ? 'Wald spills past [0, 1]; Wilson stays valid.'
                : 'Notice how Wilson shifts slightly inward toward 0.50 when n is small.'}
            </span>
          </div>

          <Plot2D
            xDomain={propView.xDomain}
            yDomain={propView.yDomain}
            xLabel="Proportion p"
            yLabel=""
            showYTicks={false}
            ariaLabel={`Wald versus Wilson ${pct}% proportion intervals for ${state.propK} of ${state.propN}`}
            paths={propView.paths}
            points={propView.points}
            hint="Top orange-red bar = Wald normal approximation. Bottom blue bar = Wilson score interval."
          />

          <div className="metric-tiles" role="group" aria-label="Wald and Wilson proportion intervals">
            <MetricTile
              name={`Wald ${pct}%`}
              value={`[${propView.res.wald[0].toFixed(3)}, ${propView.res.wald[1].toFixed(3)}]`}
              meaning="Can overshoot below 0 or above 1 for rare events"
            />
            <MetricTile
              name={`Wilson ${pct}%`}
              value={`[${propView.res.wilson[0].toFixed(3)}, ${propView.res.wilson[1].toFixed(3)}]`}
              meaning="Inverts the score test so bounds always stay in [0, 1]"
            />
          </div>
        </>
      ) : null}
    </PlaygroundFrame>
  );
}

export const ConfidenceIntervalsPlayground = withPlaygroundBoundary(ConfidenceIntervalsPlaygroundView);
