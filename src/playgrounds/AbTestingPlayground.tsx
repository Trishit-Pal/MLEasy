import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  INITIAL,
  LIFT_RANGE,
  MDE_RANGE,
  P0_RANGE,
  reduce,
  viewPlan,
  viewRun,
  type AbMode,
  type PowerTarget,
} from './abTestingState';

const MODES: { id: AbMode; label: string }[] = [
  { id: 'plan', label: '1. Size sample & MDE' },
  { id: 'run', label: '2. Simulate A/B run & decide' },
];

function AbTestingPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const plan = useMemo(() => (state.mode === 'plan' ? viewPlan(state) : null), [state]);
  const run = useMemo(() => (state.mode === 'run' ? viewRun(state) : null), [state]);

  return (
    <PlaygroundFrame title="Size an A/B test and read the result" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose A/B stage">
        <span>Stage:</span>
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

      <div className="playground-row">
        <span className="playground-row" role="group" aria-label="Choose significance level">
          <span>Alpha:</span>
          {([0.05, 0.01] as const).map((a) => (
            <button key={a} type="button" aria-pressed={state.alpha === a} onClick={() => dispatch({ type: 'setAlpha', alpha: a })}>
              α = {a}
            </button>
          ))}
        </span>
        <span className="playground-row" role="group" aria-label="Choose power target">
          <span>Power:</span>
          {([0.8, 0.9] as PowerTarget[]).map((pw) => (
            <button key={pw} type="button" aria-pressed={state.power === pw} onClick={() => dispatch({ type: 'setPower', power: pw })}>
              {Math.round(pw * 100)}%
            </button>
          ))}
        </span>
      </div>

      <div className="playground-controls">
        <Slider
          id="ab-p0-slider"
          label="Baseline rate p₀"
          value={state.p0}
          min={P0_RANGE[0]}
          max={P0_RANGE[1]}
          step={0.01}
          defaultValue={INITIAL.p0}
          format={(v) => `${(v * 100).toFixed(0)}%`}
          onChange={(p0) => dispatch({ type: 'setP0', p0 })}
        />
        <Slider
          id="ab-mde-slider"
          label="Minimum detectable effect (MDE)"
          value={state.mde}
          min={MDE_RANGE[0]}
          max={MDE_RANGE[1]}
          step={0.005}
          defaultValue={INITIAL.mde}
          format={(v) => `+${(v * 100).toFixed(1)} pp`}
          onChange={(mde) => dispatch({ type: 'setMde', mde })}
        />
        {state.mode === 'run' && run && (
          <>
            <Slider
              id="ab-lift-slider"
              label="True hidden lift in simulation"
              value={state.trueLift}
              min={LIFT_RANGE[0]}
              max={LIFT_RANGE[1]}
              step={0.005}
              defaultValue={INITIAL.trueLift}
              format={(v) => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)} pp`}
              onChange={(trueLift) => dispatch({ type: 'setTrueLift', trueLift })}
            />
            <div className="playground-row">
              <button type="button" onClick={() => dispatch({ type: 'resample' })}>
                Run new experiment ({run.nPerArm.toLocaleString()} per arm)
              </button>
            </div>
          </>
        )}
      </div>

      {state.mode === 'plan' && plan ? (
        <>
          <div className="playground-readout" role="status">
            <span>
              Need <strong>{plan.sized.nPerArm.toLocaleString()}</strong> users per arm ({(plan.sized.nPerArm * 2).toLocaleString()} total) — halving MDE multiplies users by{' '}
              <strong>{plan.ratio.toFixed(1)}×</strong>
            </span>
          </div>

          <Plot2D
            xDomain={[1, 8]}
            yDomain={[0, plan.yMax]}
            xLabel="Minimum detectable effect MDE (percentage points)"
            yLabel="Users needed per arm"
            ariaLabel={`Sample size curve showing ${plan.sized.nPerArm} users per arm needed for ${(state.mde * 100).toFixed(1)} percentage-point MDE`}
            paths={plan.paths}
            points={plan.points}
            hint="Chasing half the lift requires roughly four times as many users because variance shrinks inversely with n."
          />

          <div className="metric-tiles" role="group" aria-label="Sample size planning numbers">
            <MetricTile name="Users per arm" value={plan.sized.nPerArm.toLocaleString()} meaning={`Catch +${(state.mde * 100).toFixed(1)} pp with ${Math.round(state.power * 100)}% power`} />
            <MetricTile name="Users for half MDE" value={plan.halfMde.nPerArm.toLocaleString()} meaning={`Need ~4× users to catch +${(state.mde * 50).toFixed(2)} pp`} />
            <MetricTile name="MDE at 4,000 / arm" value={`+${(plan.mdeAt4k * 100).toFixed(2)} pp`} meaning={`Smallest effect caught at ${Math.round(state.power * 100)}% power on fixed traffic`} />
          </div>
        </>
      ) : run ? (
        <>
          <div className="playground-readout" role="status">
            <span>
              Diff = <strong>{(run.test.diff * 100).toFixed(2)} pp</strong>, p = <strong>{run.test.pValue.toFixed(4)}</strong> — {run.verdict}
            </span>
          </div>

          <Plot2D
            xDomain={[0.3, 2.7]}
            yDomain={[0, run.yMax]}
            xLabel="Control A (1) vs Treatment B (2)"
            yLabel="Conversion rate (%)"
            ariaLabel={`Simulated A/B experiment: Control ${(run.test.pA * 100).toFixed(2)}% vs Treatment ${(run.test.pB * 100).toFixed(2)}%`}
            bars={run.bars}
            paths={run.paths}
            hint="Gray line across Treatment bar spans the 95% confidence interval for the lift added to Control."
          />

          <div className="metric-tiles" role="group" aria-label="A/B test result metrics">
            <MetricTile name="Observed lift" value={`${run.test.diff >= 0 ? '+' : ''}${(run.test.diff * 100).toFixed(2)} pp`} meaning={`${run.kB}/${run.nPerArm} vs ${run.kA}/${run.nPerArm}`} />
            <MetricTile name="95% treatment CI" value={`[${(run.test.ci[0] * 100).toFixed(2)}, ${(run.test.ci[1] * 100).toFixed(2)}] pp`} meaning="Compare lower bound against minimum business value" />
            <MetricTile name="Two-sided p-value" value={run.test.pValue.toFixed(4)} meaning={`z = ${run.test.zStat.toFixed(2)} at α = ${state.alpha}`} />
          </div>
        </>
      ) : null}
    </PlaygroundFrame>
  );
}

export const AbTestingPlayground = withPlaygroundBoundary(AbTestingPlaygroundView);
