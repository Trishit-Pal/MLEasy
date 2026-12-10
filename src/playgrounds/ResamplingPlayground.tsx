import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  INITIAL,
  REPLICATES_RANGE,
  reduce,
  viewBootstrap,
  viewPermutation,
  type BootStat,
  type ResampleMode,
} from './resamplingState';

const MODES: { id: ResampleMode; label: string }[] = [
  { id: 'bootstrap', label: 'Bootstrap confidence interval' },
  { id: 'permutation', label: 'Permutation hypothesis test' },
];

const STATS: { id: BootStat; label: string }[] = [
  { id: 'mean', label: 'Mean' },
  { id: 'median', label: 'Median' },
];

function ResamplingPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const boot = useMemo(() => (state.mode === 'bootstrap' ? viewBootstrap(state) : null), [state]);
  const perm = useMemo(() => (state.mode === 'permutation' ? viewPermutation(state) : null), [state]);

  return (
    <PlaygroundFrame title="Bootstrap intervals and permutation p-values" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose resampling method">
        <span>Method:</span>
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

      {state.mode === 'bootstrap' && (
        <div className="playground-row">
          <span className="playground-row" role="group" aria-label="Choose statistic">
            <span>Statistic:</span>
            {STATS.map((s) => (
              <button
                key={s.id}
                type="button"
                aria-pressed={state.stat === s.id}
                onClick={() => dispatch({ type: 'setStat', stat: s.id })}
              >
                {s.label}
              </button>
            ))}
          </span>
          <span role="group" aria-label="Toggle extreme outlier">
            <button
              type="button"
              aria-pressed={state.skewed}
              onClick={() => dispatch({ type: 'toggleSkewed' })}
            >
              {state.skewed ? 'Outlier 62 added (click to restore)' : 'Inject extreme value (25 → 62)'}
            </button>
          </span>
        </div>
      )}

      <div className="playground-controls">
        <Slider
          id="rs-replicates-slider"
          label="Resamples B"
          value={state.replicates}
          min={REPLICATES_RANGE[0]}
          max={REPLICATES_RANGE[1]}
          step={200}
          defaultValue={INITIAL.replicates}
          onChange={(replicates) => dispatch({ type: 'setReplicates', replicates })}
        />
        <div className="playground-row">
          <button type="button" onClick={() => dispatch({ type: 'resample' })}>
            Draw new {state.replicates} resamples
          </button>
        </div>
      </div>

      {state.mode === 'bootstrap' && boot ? (
        <>
          <div className="playground-readout" role="status">
            <span>
              Sample {state.stat} = <strong>{boot.res.observed.toFixed(2)}</strong> | 95% bootstrap percentile CI ={' '}
              <strong>[{boot.res.ciLow.toFixed(2)}, {boot.res.ciHigh.toFixed(2)}]</strong>
            </span>
          </div>

          <Plot2D
            xDomain={boot.xDomain}
            yDomain={boot.yDomain}
            xLabel={`Bootstrap ${state.stat} values across ${state.replicates} draws with replacement`}
            yLabel="Relative bar height"
            ariaLabel={`Bootstrap distribution of sample ${state.stat}: 95% CI [${boot.res.ciLow.toFixed(2)}, ${boot.res.ciHigh.toFixed(2)}]`}
            bars={boot.bars}
            paths={boot.paths}
            points={boot.points}
            hint="Blue bars show the empirical bootstrap distribution; orange-red vertical lines mark the 2.5th and 97.5th percentiles."
          />

          <div className="metric-tiles" role="group" aria-label="Bootstrap interval summary">
            <MetricTile name={`Observed ${state.stat}`} value={boot.res.observed.toFixed(2)} meaning="Computed directly on the original 6-item sample" />
            <MetricTile name="Bootstrap SE" value={boot.res.se.toFixed(3)} meaning="Works even for medians where simple SE formulas fail" />
            <MetricTile name="95% percentile CI" value={`[${boot.res.ciLow.toFixed(2)}, ${boot.res.ciHigh.toFixed(2)}]`} meaning="Central 95% of resampled statistics" />
          </div>
        </>
      ) : perm ? (
        <>
          <div className="playground-readout" role="status">
            <span>
              Observed gap = <strong>{perm.res.observedDiff.toFixed(2)}</strong> | Shuffled p ={' '}
              <strong>{perm.res.pValue.toFixed(4)}</strong> (exact across {perm.exact.totalSplits} splits: {perm.exact.pValue.toFixed(4)})
            </span>
          </div>

          <Plot2D
            xDomain={perm.xDomain}
            yDomain={perm.yDomain}
            xLabel="Permuted mean(A) − mean(B) under null of identical groups"
            yLabel="Relative bar height"
            ariaLabel={`Permutation null distribution: observed diff ${perm.res.observedDiff.toFixed(2)}, exact p-value ${perm.exact.pValue.toFixed(4)}`}
            bars={perm.bars}
            paths={perm.paths}
            hint="Gray bars fall inside ±observed gap; orange-red bars lie at least as far out as our observed difference."
          />

          <div className="metric-tiles" role="group" aria-label="Permutation test summary">
            <MetricTile name="Observed diff" value={perm.res.observedDiff.toFixed(2)} meaning="Mean(A) − Mean(B) in original assignment" />
            <MetricTile name="Monte Carlo p-value" value={perm.res.pValue.toFixed(4)} meaning={`(extreme + 1) / (${state.replicates} + 1)`} />
            <MetricTile name="Exact p-value" value={perm.exact.pValue.toFixed(4)} meaning={`Enumerated all C(12, 6) = ${perm.exact.totalSplits} possible group splits`} />
          </div>
        </>
      ) : null}
    </PlaygroundFrame>
  );
}

export const ResamplingPlayground = withPlaygroundBoundary(ResamplingPlaygroundView);
