import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  INITIAL,
  X_DOMAIN,
  Y_DOMAIN,
  reduce,
  view,
  type BandMode,
  type TablePreset,
} from './regressionTableState';

const PRESETS: { id: TablePreset; label: string }[] = [
  { id: 'clean', label: 'Strong slope (n = 8)' },
  { id: 'flat', label: 'Flat noise cloud' },
  { id: 'outlier', label: 'High-leverage outlier' },
];

const BANDS: { id: BandMode; label: string }[] = [
  { id: 'both', label: 'Mean CI + prediction band' },
  { id: 'ci', label: '95% mean CI only' },
  { id: 'pi', label: '95% prediction band only' },
];

const formatP = (p: number) => (p < 0.0001 ? '< 0.0001' : p.toFixed(4));

function RegressionTablePlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
  const { fit } = shown;

  return (
    <PlaygroundFrame title="Read every column of a regression table" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose dataset preset">
        <span>Data preset:</span>
        {PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            aria-pressed={state.preset === p.id}
            onClick={() => dispatch({ type: 'setPreset', preset: p.id })}
          >
            {p.label}
          </button>
        ))}
      </div>

      <div className="playground-row" role="group" aria-label="Choose uncertainty band">
        <span>Bands:</span>
        {BANDS.map((b) => (
          <button
            key={b.id}
            type="button"
            aria-pressed={state.bandMode === b.id}
            onClick={() => dispatch({ type: 'setBandMode', bandMode: b.id })}
          >
            {b.label}
          </button>
        ))}
      </div>

      <div className="playground-readout" role="status">
        <span>
          Slope = <strong>{fit.slope.toFixed(3)}</strong> (SE = {fit.seSlope.toFixed(3)}, t = {fit.tSlope.toFixed(2)}, p = {formatP(fit.pSlope)})
        </span>
      </div>

      <Plot2D
        xDomain={X_DOMAIN}
        yDomain={Y_DOMAIN}
        xLabel="Study hours (x)"
        yLabel="Exam score (y)"
        ariaLabel={`OLS regression scatter plot with slope ${fit.slope.toFixed(2)} and R squared ${fit.rSquared.toFixed(3)}`}
        lines={shown.lines}
        paths={shown.paths}
        points={shown.points}
        onAddPoint={(p) => dispatch({ type: 'addPoint', p })}
        onMovePoint={(index, p) => dispatch({ type: 'movePoint', index, p })}
        hint="Drag any dot (or click to add up to 14 points) and watch every column of the OLS table below update live."
      />

      <div className="table-scroll">
        <table className="optimizer-table">
          <caption>OLS Regression Coefficient Table (df_resid = {fit.dfResid})</caption>
          <thead>
            <tr>
              <th scope="col">Term</th>
              <th scope="col">coef</th>
              <th scope="col">std err</th>
              <th scope="col">t</th>
              <th scope="col">P&gt;|t|</th>
              <th scope="col">[0.025</th>
              <th scope="col">0.975]</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Intercept</th>
              <td>{fit.intercept.toFixed(4)}</td>
              <td>{fit.seIntercept.toFixed(4)}</td>
              <td>{fit.tIntercept.toFixed(3)}</td>
              <td>{formatP(fit.pIntercept)}</td>
              <td>{fit.ciIntercept[0].toFixed(3)}</td>
              <td>{fit.ciIntercept[1].toFixed(3)}</td>
            </tr>
            <tr>
              <th scope="row">Slope (x)</th>
              <td>{fit.slope.toFixed(4)}</td>
              <td>{fit.seSlope.toFixed(4)}</td>
              <td>{fit.tSlope.toFixed(3)}</td>
              <td>{formatP(fit.pSlope)}</td>
              <td>{fit.ciSlope[0].toFixed(3)}</td>
              <td>{fit.ciSlope[1].toFixed(3)}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div className="metric-tiles" role="group" aria-label="Model-level regression fit statistics">
        <MetricTile name="R²" value={fit.rSquared.toFixed(4)} meaning="Share of y variance explained by x" />
        <MetricTile name="Adjusted R²" value={fit.adjRSquared.toFixed(4)} meaning="Penalized for model parameters (1 slope)" />
        <MetricTile name="F-statistic" value={`${fit.fStat.toFixed(2)} (p ${formatP(fit.fPValue)})`} meaning="Note F = t² exactly for a single slope" />
        <MetricTile name="Residual SE (s)" value={fit.sigmaHat.toFixed(3)} meaning="Typical vertical distance around the fitted line" />
      </div>
    </PlaygroundFrame>
  );
}

export const RegressionTablePlayground = withPlaygroundBoundary(RegressionTablePlaygroundView);
