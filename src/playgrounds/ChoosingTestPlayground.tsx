import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  INITIAL,
  OUTLIER_RANGE,
  SHIFT_RANGE,
  reduce,
  viewCategorical,
  viewContinuous,
  type TestChoiceMode,
} from './choosingTestState';

const MODES: { id: TestChoiceMode; label: string }[] = [
  { id: 'continuous', label: 'Two continuous groups (Welch t vs Mann-Whitney U)' },
  { id: 'categorical', label: '2×2 count table (Chi-square test)' },
];

function ChoosingTestPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const cont = useMemo(() => (state.mode === 'continuous' ? viewContinuous(state) : null), [state]);
  const cat = useMemo(() => (state.mode === 'categorical' ? viewCategorical(state) : null), [state]);

  return (
    <PlaygroundFrame title="Pick a test and compare t, rank and chi-square" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose outcome type">
        <span>Data type:</span>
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

      {state.mode === 'continuous' && cont ? (
        <>
          <div className="playground-controls">
            <Slider
              id="ct-outlier-slider"
              label="Add an outlier to one Group B point (+)"
              value={state.outlierBoost}
              min={OUTLIER_RANGE[0]}
              max={OUTLIER_RANGE[1]}
              step={1}
              defaultValue={INITIAL.outlierBoost}
              onChange={(boost) => dispatch({ type: 'setOutlierBoost', boost })}
            />
          </div>

          <div className="playground-readout" role="status">
            <span>
              Welch t p = <strong>{cont.welch.pValue.toFixed(4)}</strong> | Mann-Whitney U p ={' '}
              <strong>{cont.mw.pValue.toFixed(4)}</strong>
              {cont.disagrees ? ' — One outlier broke the mean comparison while ranks kept steady.' : ''}
            </span>
          </div>

          <Plot2D
            xDomain={cont.xDomain}
            yDomain={cont.yDomain}
            xLabel="Observed score"
            yLabel=""
            showYTicks={false}
            ariaLabel={`Two-group dot plot: Welch t p = ${cont.welch.pValue.toFixed(4)} versus Mann-Whitney U p = ${cont.mw.pValue.toFixed(4)}`}
            points={cont.points}
            paths={cont.paths}
            hint="Top row = Group A; bottom row = Group B. Vertical ticks mark group means. Drag the outlier slider to stress the t-test."
          />

          <div className="metric-tiles" role="group" aria-label="Welch t versus Mann-Whitney metrics">
            <MetricTile name="Welch t-statistic" value={cont.welch.t.toFixed(3)} meaning={`df = ${cont.welch.df.toFixed(2)} (unequal variances allowed)`} />
            <MetricTile name="Welch p-value" value={cont.welch.pValue.toFixed(4)} meaning="Sensitive to skewed outliers pulling mean B and variance B" />
            <MetricTile name="Mann-Whitney U" value={cont.mw.uA.toFixed(1)} meaning="Uses only pairwise wins / ranks across both groups" />
            <MetricTile name="Rank p-value" value={cont.mw.pValue.toFixed(4)} meaning="Unchanged once the outlier sits above all Group A values" />
          </div>
        </>
      ) : cat ? (
        <>
          <div className="playground-controls">
            <Slider
              id="ct-shift-slider"
              label="Shift clicks from Group B into Group A"
              value={state.shift}
              min={SHIFT_RANGE[0]}
              max={SHIFT_RANGE[1]}
              step={1}
              defaultValue={INITIAL.shift}
              onChange={(shift) => dispatch({ type: 'setShift', shift })}
            />
          </div>

          <div className="playground-readout" role="status">
            <span>
              χ² = <strong>{cat.chi.chi2.toFixed(3)}</strong> (df = {cat.chi.df}), p = <strong>{cat.chi.pValue.toFixed(4)}</strong> —{' '}
              {cat.chi.pValue <= 0.05 ? 'Reject independence at α = 0.05' : 'Consistent with equal rates at α = 0.05'}
            </span>
          </div>

          <Plot2D
            xDomain={[0.5, 3.3]}
            yDomain={[0, 1]}
            xLabel="Group A (left) vs Group B (right) conversion share"
            yLabel="Share converted"
            ariaLabel={`2x2 contingency comparison showing chi-square = ${cat.chi.chi2.toFixed(3)}, p = ${cat.chi.pValue.toFixed(4)}`}
            bars={cat.bars}
            hint="Solid bars = observed conversion shares; faint gray bars = expected share under independence."
          />

          <div className="table-scroll">
            <table className="optimizer-table">
              <caption>2×2 Contingency Table (Observed vs Expected under independence)</caption>
              <thead>
                <tr>
                  <th scope="col">Group</th>
                  <th scope="col">Converted (Expected)</th>
                  <th scope="col">No action (Expected)</th>
                  <th scope="col">Row total</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Group A</th>
                  <td>{cat.table[0][0]} ({cat.chi.expected[0][0].toFixed(1)})</td>
                  <td>{cat.table[0][1]} ({cat.chi.expected[0][1].toFixed(1)})</td>
                  <td>40</td>
                </tr>
                <tr>
                  <th scope="row">Group B</th>
                  <td>{cat.table[1][0]} ({cat.chi.expected[1][0].toFixed(1)})</td>
                  <td>{cat.table[1][1]} ({cat.chi.expected[1][1].toFixed(1)})</td>
                  <td>40</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="metric-tiles" role="group" aria-label="Chi-square summary metrics">
            <MetricTile name="Pearson χ²" value={cat.chi.chi2.toFixed(3)} meaning="Sum of (Observed − Expected)² / Expected over 4 cells" />
            <MetricTile name="Degrees of freedom" value={String(cat.chi.df)} meaning="(rows − 1) × (cols − 1) = 1 × 1" />
            <MetricTile name="p-value" value={cat.chi.pValue.toFixed(4)} meaning="Tail area of χ²(1) beyond observed statistic" />
          </div>
        </>
      ) : null}
    </PlaygroundFrame>
  );
}

export const ChoosingTestPlayground = withPlaygroundBoundary(ChoosingTestPlaygroundView);
