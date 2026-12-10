import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  INITIAL,
  LOOKS_RANGE,
  METRICS_RANGE,
  reduce,
  viewMetrics,
  viewPeeking,
  type PitfallMode,
} from './abPitfallsState';

const MODES: { id: PitfallMode; label: string }[] = [
  { id: 'peeking', label: 'Daily peeking in A/A tests' },
  { id: 'metrics', label: 'Multiple guardrail metrics' },
];

function AbPitfallsPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const peek = useMemo(() => (state.mode === 'peeking' ? viewPeeking(state) : null), [state]);
  const met = useMemo(() => (state.mode === 'metrics' ? viewMetrics(state) : null), [state]);

  return (
    <PlaygroundFrame title="How peeking and multiple metrics inflate false wins" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row">
        <span className="playground-row" role="group" aria-label="Choose pitfall">
          <span>Pitfall:</span>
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
        </span>
        <span className="playground-row" role="group" aria-label="Choose significance level">
          <span>Alpha:</span>
          {([0.05, 0.01] as const).map((a) => (
            <button key={a} type="button" aria-pressed={state.alpha === a} onClick={() => dispatch({ type: 'setAlpha', alpha: a })}>
              α = {a}
            </button>
          ))}
        </span>
      </div>

      {state.mode === 'peeking' && peek ? (
        <>
          <div className="playground-controls">
            <Slider
              id="ap-looks-slider"
              label="Interim checks while running (looks)"
              value={state.looks}
              min={LOOKS_RANGE[0]}
              max={LOOKS_RANGE[1]}
              step={1}
              defaultValue={INITIAL.looks}
              onChange={(looks) => dispatch({ type: 'setLooks', looks })}
            />
            <div className="playground-row">
              <button type="button" onClick={() => dispatch({ type: 'resample' })}>
                Simulate 300 fresh A/A experiments
              </button>
            </div>
          </div>

          <div className="playground-readout" role="status">
            <span>
              Under zero true effect, naive peeking triggers <strong>{(peek.sim.naiveFalseWinRate * 100).toFixed(1)}%</strong> false wins (vs nominal{' '}
              {(state.alpha * 100).toFixed(0)}%; sequential boundary holds at <strong>{(peek.sim.sequentialFalseWinRate * 100).toFixed(1)}%</strong>)
            </span>
          </div>

          <Plot2D
            xDomain={[1, Math.max(2, state.looks)]}
            yDomain={[0, peek.yMax]}
            xLabel="Number of looks at streaming data"
            yLabel="Cumulative false-win rate (%)"
            ariaLabel={`Peeking simulation over ${state.looks} looks showing naive false wins ${(peek.sim.naiveFalseWinRate * 100).toFixed(1)}%`}
            paths={peek.paths}
            lines={peek.lines}
            points={peek.points}
            hint="Checking an A/A test repeatedly climbs far past the dashed α line; sequential cutoffs cap false alarms safely."
          />

          <div className="metric-tiles" role="group" aria-label="Peeking inflation metrics">
            <MetricTile name="Naive peeking false wins" value={`${(peek.sim.naiveFalseWinRate * 100).toFixed(1)}%`} meaning={`Across ${state.looks} looks at p <= ${state.alpha}`} />
            <MetricTile name="Sequential boundary rate" value={`${(peek.sim.sequentialFalseWinRate * 100).toFixed(1)}%`} meaning={`Using strict per-look cutoff α / ${state.looks}`} />
            <MetricTile name="Target nominal rate" value={`${(state.alpha * 100).toFixed(0)}%`} meaning="Valid only if checked once at planned sample size" />
          </div>
        </>
      ) : met ? (
        <>
          <div className="playground-controls">
            <Slider
              id="ap-metrics-slider"
              label="Independent metrics checked m"
              value={state.metrics}
              min={METRICS_RANGE[0]}
              max={METRICS_RANGE[1]}
              step={1}
              defaultValue={INITIAL.metrics}
              onChange={(metrics) => dispatch({ type: 'setMetrics', metrics })}
            />
          </div>

          <div className="playground-readout" role="status">
            <span>
              With m = <strong>{state.metrics}</strong> metrics and zero real effects: expected false wins ={' '}
              <strong>{met.res.expectedFalseWins.toFixed(2)}</strong>, chance of at least one false alarm ={' '}
              <strong>{(met.res.anyFalseWinProb * 100).toFixed(1)}%</strong>
            </span>
          </div>

          <Plot2D
            xDomain={[1, METRICS_RANGE[1]]}
            yDomain={[0, 80]}
            xLabel="Number of metrics inspected (m)"
            yLabel="P(at least one false win) (%)"
            ariaLabel={`Multiple-metrics curve: ${state.metrics} metrics yields ${(met.res.anyFalseWinProb * 100).toFixed(1)}% chance of a false positive`}
            paths={met.paths}
            points={met.points}
            hint="Even when nothing changed, tracking 10–20 dashboard metrics makes a false 'statistically significant' win almost routine."
          />

          <div className="metric-tiles" role="group" aria-label="Multiple metric summary">
            <MetricTile name="P(>= 1 false win)" value={`${(met.res.anyFalseWinProb * 100).toFixed(1)}%`} meaning={`1 − (1 − ${state.alpha})^${state.metrics}`} />
            <MetricTile name="Expected false wins" value={met.res.expectedFalseWins.toFixed(2)} meaning="m × α pure noise winners per test" />
          </div>
        </>
      ) : null}
    </PlaygroundFrame>
  );
}

export const AbPitfallsPlayground = withPlaygroundBoundary(AbPitfallsPlaygroundView);
