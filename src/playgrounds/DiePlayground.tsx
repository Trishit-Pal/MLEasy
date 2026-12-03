import { useMemo, useReducer } from 'react';
import { NO_VALUE, short } from '../components/plot/format';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D, type PlotPath } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { INITIAL, LOAD_RANGE, reduce, shapeView, throwsView, type DieKind, type ThrowCount } from './dieState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const CHOICES: { kind: DieKind; label: string }[] = [
  { kind: 'fair', label: 'Fair die' },
  { kind: 'loaded', label: 'Loaded die' },
  { kind: 'two-dice', label: 'Sum of two fair dice' },
];

const THROW_COUNTS: ThrowCount[] = [10, 100, 1000];
const CDF_Y_DOMAIN: [number, number] = [0, 1.05];

/** Pick a die, see its PMF bars beside its CDF steps, and throw it to compare the sample average with E[X]. */
function DiePlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const { kind, load, throws } = state;
  const shape = useMemo(() => shapeView(kind, load), [kind, load]);
  const outcomes = useMemo(() => throwsView(throws, shape), [throws, shape]);
  const shown = useMemo(() => ({ ...shape, ...outcomes }), [shape, outcomes]);

  const pmfPaths: PlotPath[] = useMemo(() => [shape.meanLine], [shape]);
  const cdfPath: PlotPath[] = useMemo(
    () => [{ id: 'cdf', points: shape.cdfSteps, series: 0, label: 'CDF: chance up to x, F(x)' }],
    [shape],
  );
  const averageText = shown.throwAverage === null ? NO_VALUE : short(shown.throwAverage);
  const averageMeaning =
    shown.throwCount === 0 ? 'press a throw button below' : `average of the last ${shown.throwCount.toLocaleString('en-US')} throws`;

  return (
    <PlaygroundFrame title="A die that can be loaded" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose a random variable">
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

      {state.kind === 'loaded' && (
        <div className="playground-controls">
          <Slider
            id="load-slider"
            label="Load towards 6 (moves chance from 1 to 6)"
            value={state.load}
            min={LOAD_RANGE[0]}
            max={LOAD_RANGE[1]}
            step={0.05}
            defaultValue={INITIAL.load}
            format={(value) => value.toFixed(2)}
            onChange={(load) => dispatch({ type: 'setLoad', load })}
          />
        </div>
      )}

      <div className="playground-split">
        <div className="playground-panel plot-split">
          <h4>PMF: chance of each value, p(x)</h4>
          <Plot2D
            xDomain={shown.xDomain}
            yDomain={shown.yDomainPmf}
            xLabel="outcome x"
            yLabel="chance p(x)"
            ariaLabel="Bar chart of the probability mass function and a dashed line at the expected value"
            bars={shown.pmfBars}
            paths={pmfPaths}
            hint="Each bar height is the chance of that outcome. The green line marks E[X], the balance point."
          />
        </div>
        <div className="playground-panel plot-split">
          <h4>CDF: chance up to x, F(x)</h4>
          <Plot2D
            xDomain={shown.xDomain}
            yDomain={CDF_Y_DOMAIN}
            xLabel="outcome x"
            yLabel="F(x) = P(X ≤ x)"
            ariaLabel="Step chart of the cumulative distribution function climbing from 0 to 1"
            paths={cdfPath}
            points={shown.cdfDots}
            hint="At each outcome the steps jump by that outcome's bar height, ending at 1."
          />
        </div>
      </div>

      <p className="playground-readout" role="status">
        {shown.readout}
      </p>

      <div className="metric-tiles" role="group" aria-label="Expected value, variance and throw average">
        <MetricTile name="Expected value E[X]" value={short(shown.mean)} meaning="long-run average (balance point)" />
        <MetricTile name="Average of throws" value={averageText} meaning={averageMeaning} />
        <MetricTile name="Variance Var(X)" value={short(shown.variance)} meaning="average squared distance from E[X]" />
        <MetricTile name="Spread σ" value={short(shown.spread)} meaning="square root of Var(X)" />
      </div>

      <div className="playground-row">
        <span>Simulate throws:</span>
        {THROW_COUNTS.map((count) => (
          <button key={count} type="button" onClick={() => dispatch({ type: 'throw', count })}>
            Throw {count.toLocaleString('en-US')} times
          </button>
        ))}
      </div>
    </PlaygroundFrame>
  );
}

export const DiePlayground = withPlaygroundBoundary(DiePlaygroundView);
