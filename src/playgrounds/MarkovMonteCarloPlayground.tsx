import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  DART_RANGE,
  INITIAL,
  STATE_NAMES,
  STEP_RANGE,
  reduce,
  viewChain,
  viewMonteCarlo,
  type MarkovMode,
  type StartState,
} from './markovState';

const MODES: { id: MarkovMode; label: string }[] = [
  { id: 'chain', label: '3-state Markov chain convergence' },
  { id: 'montecarlo', label: 'Monte Carlo darts estimating π' },
];

function MarkovMonteCarloPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const chain = useMemo(() => (state.mode === 'chain' ? viewChain(state) : null), [state]);
  const mc = useMemo(() => (state.mode === 'montecarlo' ? viewMonteCarlo(state) : null), [state]);

  return (
    <PlaygroundFrame title="Markov chain states and Monte Carlo darts" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose simulation mode">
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

      {state.mode === 'chain' && chain ? (
        <>
          <div className="playground-row" role="group" aria-label="Choose day 0 starting weather">
            <span>Start at day 0:</span>
            {STATE_NAMES.map((name, idx) => (
              <button
                key={name}
                type="button"
                aria-pressed={state.startState === idx}
                onClick={() => dispatch({ type: 'setStartState', start: idx as StartState })}
              >
                100% {name}
              </button>
            ))}
          </div>

          <div className="playground-controls">
            <Slider
              id="mk-step-slider"
              label="Step t (days forward)"
              value={state.step}
              min={STEP_RANGE[0]}
              max={STEP_RANGE[1]}
              step={1}
              defaultValue={INITIAL.step}
              onChange={(step) => dispatch({ type: 'setStep', step })}
            />
          </div>

          <div className="playground-readout" role="status">
            <span>
              Day {state.step}: Sunny <strong>{(chain.current[0] * 100).toFixed(1)}%</strong>, Cloudy{' '}
              <strong>{(chain.current[1] * 100).toFixed(1)}%</strong>, Rainy{' '}
              <strong>{(chain.current[2] * 100).toFixed(1)}%</strong>
            </span>
          </div>

          <Plot2D
            xDomain={[0, 20]}
            yDomain={[0, 1]}
            xLabel="Steps t"
            yLabel="State probability"
            ariaLabel={`Markov chain trajectory at step ${state.step}: Sunny ${(chain.current[0] * 100).toFixed(1)}%`}
            paths={chain.paths}
            points={chain.points}
            hint="Whichever starting day you choose, all curves settle onto the same long-run stationary distribution."
          />

          <div className="metric-tiles" role="group" aria-label="Stationary weather shares">
            <MetricTile name="Stationary Sunny" value={`${(chain.stationary[0] * 100).toFixed(2)}%`} meaning="Steady-state share regardless of day 0" />
            <MetricTile name="Stationary Cloudy" value={`${(chain.stationary[1] * 100).toFixed(2)}%`} meaning="Steady-state share regardless of day 0" />
            <MetricTile name="Stationary Rainy" value={`${(chain.stationary[2] * 100).toFixed(2)}%`} meaning="Steady-state share regardless of day 0" />
          </div>
        </>
      ) : mc ? (
        <>
          <div className="playground-controls">
            <Slider
              id="mc-dart-slider"
              label="Random darts thrown N"
              value={state.dartCount}
              min={DART_RANGE[0]}
              max={DART_RANGE[1]}
              step={50}
              defaultValue={INITIAL.dartCount}
              onChange={(count) => dispatch({ type: 'setDartCount', count })}
            />
            <div className="playground-row">
              <button type="button" onClick={() => dispatch({ type: 'resample' })}>
                Throw {state.dartCount} new darts
              </button>
            </div>
          </div>

          <div className="playground-readout" role="status">
            <span>
              4 × ({mc.sim.insideCount} / {state.dartCount}) = π̂ ≈ <strong>{mc.sim.piEstimate.toFixed(4)}</strong> (true π = 3.1416, SE = {mc.sim.stdError.toFixed(4)})
            </span>
          </div>

          <Plot2D
            xDomain={[0, 1]}
            yDomain={[0, 1]}
            lockAspect
            xLabel="x"
            yLabel="y"
            ariaLabel={`Monte Carlo unit-square darts: ${mc.sim.insideCount} inside of ${state.dartCount} estimating pi as ${mc.sim.piEstimate.toFixed(4)}`}
            paths={mc.paths}
            points={mc.points}
            hint="Blue dots land inside the quarter circle (x² + y² <= 1); orange-red × fall outside. Standard error shrinks like 1/√N."
          />

          <div className="metric-tiles" role="group" aria-label="Monte Carlo estimation metrics">
            <MetricTile name="Estimate π̂" value={mc.sim.piEstimate.toFixed(4)} meaning="4 × fraction of darts inside unit quarter circle" />
            <MetricTile name="Absolute error" value={Math.abs(mc.sim.piEstimate - Math.PI).toFixed(4)} meaning="Gap between simulation and 3.1416" />
            <MetricTile name="Standard error" value={mc.sim.stdError.toFixed(4)} meaning="Scales inversely with √N (4× darts halves SE)" />
          </div>
        </>
      ) : null}
    </PlaygroundFrame>
  );
}

export const MarkovMonteCarloPlayground = withPlaygroundBoundary(MarkovMonteCarloPlaygroundView);
