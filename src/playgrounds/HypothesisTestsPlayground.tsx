import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  INITIAL,
  MU0,
  N_RANGE,
  SIGMA,
  TOTAL_TESTS_RANGE,
  XBAR_RANGE,
  reduce,
  viewMultiple,
  viewSingle,
  type AlphaLevel,
  type HypothesisMode,
} from './hypothesisState';

const MODES: { id: HypothesisMode; label: string }[] = [
  { id: 'single', label: 'Single test, p-value & power' },
  { id: 'multiple', label: 'Multiple testing (Bonferroni vs BH)' },
];

const ALPHAS: AlphaLevel[] = [0.01, 0.05, 0.1];

function HypothesisTestsPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const single = useMemo(() => (state.mode === 'single' ? viewSingle(state) : null), [state]);
  const multiple = useMemo(() => (state.mode === 'multiple' ? viewMultiple(state) : null), [state]);

  return (
    <PlaygroundFrame title="Null curve, power and multiple testing" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose testing mode">
        <span>Mode:</span>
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

      <div className="playground-row" role="group" aria-label="Choose significance level alpha">
        <span>Significance α:</span>
        {ALPHAS.map((a) => (
          <button
            key={a}
            type="button"
            aria-pressed={state.alpha === a}
            onClick={() => dispatch({ type: 'setAlpha', alpha: a })}
          >
            {a}
          </button>
        ))}
      </div>

      {state.mode === 'single' && single ? (
        <>
          <div className="playground-controls">
            <Slider
              id="ht-xbar-slider"
              label="Observed / true shifted mean x̄"
              value={state.xBar}
              min={XBAR_RANGE[0]}
              max={XBAR_RANGE[1]}
              step={0.5}
              defaultValue={INITIAL.xBar}
              format={(v) => v.toFixed(1)}
              onChange={(xBar) => dispatch({ type: 'setXBar', xBar })}
            />
            <Slider
              id="ht-n-slider"
              label="Sample size n (known σ = 10)"
              value={state.n}
              min={N_RANGE[0]}
              max={N_RANGE[1]}
              step={5}
              defaultValue={INITIAL.n}
              onChange={(n) => dispatch({ type: 'setN', n })}
            />
          </div>

          <div className="playground-readout" role="status">
            <span>
              z = {single.res.z.toFixed(2)}, two-sided p = <strong>{single.res.pValue.toFixed(4)}</strong> —{' '}
              {single.rejectNull ? `Reject H₀ (μ₀ = ${MU0})` : `Fail to reject H₀ (μ₀ = ${MU0})`} at α = {state.alpha}
            </span>
          </div>

          <Plot2D
            xDomain={single.xDomain}
            yDomain={single.yDomain}
            xLabel={`Sample mean x̄ (H₀: μ₀ = ${MU0}, σ = ${SIGMA})`}
            yLabel="Sampling density"
            ariaLabel={`Two-sided z-test with z = ${single.res.z.toFixed(2)}, p = ${single.res.pValue.toFixed(4)}, power = ${single.res.power.toFixed(3)}`}
            paths={single.paths}
            bars={single.bars}
            points={single.points}
            hint="Blue curve = H₀ null distribution with shaded α rejection tails. Green curve = shifted true mean; diamond = observed x̄."
          />

          <div className="metric-tiles" role="group" aria-label="Single test summary metrics">
            <MetricTile name="z-statistic" value={single.res.z.toFixed(3)} meaning={`SE = ${(SIGMA / Math.sqrt(state.n)).toFixed(2)}`} />
            <MetricTile name="p-value" value={single.res.pValue.toFixed(4)} meaning="Area beyond ±|z| under H₀" />
            <MetricTile name="Power (1 − β)" value={`${(single.res.power * 100).toFixed(1)}%`} meaning="Chance to reject H₀ when true shift equals x̄ − μ₀" />
            <MetricTile name="Type II error β" value={`${(single.beta * 100).toFixed(1)}%`} meaning="Chance of missing a real shift of this size" />
          </div>
        </>
      ) : multiple ? (
        <>
          <div className="playground-controls">
            <Slider
              id="ht-m-slider"
              label="Simultaneous tests m"
              value={state.totalTests}
              min={TOTAL_TESTS_RANGE[0]}
              max={TOTAL_TESTS_RANGE[1]}
              step={10}
              defaultValue={INITIAL.totalTests}
              onChange={(totalTests) => dispatch({ type: 'setTotalTests', totalTests })}
            />
            <Slider
              id="ht-true-slider"
              label="True real effects among m"
              value={state.trueEffects}
              min={0}
              max={Math.min(20, state.totalTests)}
              step={1}
              defaultValue={INITIAL.trueEffects}
              onChange={(trueEffects) => dispatch({ type: 'setTrueEffects', trueEffects })}
            />
            <div className="playground-row">
              <button type="button" onClick={() => dispatch({ type: 'resample' })}>
                Draw new batch of {state.totalTests} tests
              </button>
            </div>
          </div>

          <div className="playground-readout" role="status">
            <span>
              Raw α false positives: <strong>{multiple.sim.counts.rawFalsePositives}</strong> | Bonferroni false positives:{' '}
              <strong>{multiple.sim.counts.bonfFalsePositives}</strong> | BH false positives:{' '}
              <strong>{multiple.sim.counts.bhFalsePositives}</strong>
            </span>
          </div>

          <Plot2D
            xDomain={multiple.xDomain}
            yDomain={multiple.yDomain}
            xLabel="Sorted p-value rank i (1 to m)"
            yLabel="p-value"
            ariaLabel={`Multiple testing plot for ${state.totalTests} hypotheses comparing Bonferroni and Benjamini-Hochberg thresholds`}
            lines={multiple.lines}
            points={multiple.points}
            hint="Blue dots = true effects; orange-red × = pure null noise. Points under the rising BH line pass FDR control."
          />

          <div className="metric-tiles" role="group" aria-label="Multiple testing comparison">
            <MetricTile
              name="Unadjusted (p ≤ α)"
              value={`${multiple.sim.counts.rawRejected} hits (${multiple.sim.counts.rawFalsePositives} false)`}
              meaning="Testing many metrics lets noise slip under α"
            />
            <MetricTile
              name="Bonferroni (α / m)"
              value={`${multiple.sim.counts.bonfRejected} hits (${multiple.sim.counts.bonfFalsePositives} false)`}
              meaning={`Strict cutoff ${multiple.bonfCut.toFixed(4)}; protects family error, sacrifices power`}
            />
            <MetricTile
              name="Benjamini-Hochberg"
              value={`${multiple.sim.counts.bhRejected} hits (${multiple.sim.counts.bhFalsePositives} false)`}
              meaning="Controls expected false discovery rate among discoveries"
            />
          </div>
        </>
      ) : null}
    </PlaygroundFrame>
  );
}

export const HypothesisTestsPlayground = withPlaygroundBoundary(HypothesisTestsPlaygroundView);
