import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { shortOrNotDefined } from '../components/plot/format';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import type { TimeSeriesKind } from '../ml/advanced';
import {
  INITIAL,
  MAX_LAG,
  PHI_RANGE,
  SERIES_LENGTH,
  WINDOW_RANGE,
  reduce,
  view,
} from './timeSeriesState';

const SERIES_KINDS: { id: TimeSeriesKind; label: string }[] = [
  { id: 'ar1', label: 'Stationary AR(1)' },
  { id: 'trend', label: 'Upward trend' },
  { id: 'seasonal', label: 'Seasonal wave' },
  { id: 'random-walk', label: 'Random walk' },
];

function TimeSeriesPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);

  return (
    <PlaygroundFrame
      title="Inspect stationarity, autocorrelation and time-ordered forecasts"
      onReset={() => dispatch({ type: 'reset' })}
    >
      <div className="playground-row" role="group" aria-label="Choose time-series pattern">
        <span>Pattern:</span>
        {SERIES_KINDS.map((k) => (
          <button
            key={k.id}
            type="button"
            aria-pressed={state.kind === k.id}
            onClick={() => dispatch({ type: 'setKind', kind: k.id })}
          >
            {k.label}
          </button>
        ))}
      </div>

      <div className="playground-controls">
        {state.kind === 'ar1' && (
          <Slider
            id="ts-phi-slider"
            label="Step-to-step memory φ"
            value={state.phi}
            min={PHI_RANGE[0]}
            max={PHI_RANGE[1]}
            step={0.05}
            defaultValue={INITIAL.phi}
            onChange={(phi) => dispatch({ type: 'setPhi', phi })}
          />
        )}
        <Slider
          id="ts-window-slider"
          label="Moving-average window w"
          value={state.window}
          min={WINDOW_RANGE[0]}
          max={WINDOW_RANGE[1]}
          step={1}
          defaultValue={INITIAL.window}
          onChange={(window) => dispatch({ type: 'setWindow', window })}
        />
      </div>

      <div className="playground-readout" role="status">
        <span>
          <strong>{shown.stationaryLabel}</strong> | Lag-1 ACF = <strong>{shown.lag1Acf.toFixed(3)}</strong> | Test MAE:
          Naive = <strong>{shortOrNotDefined(shown.naiveMae)}</strong>, {state.window}-step MA ={' '}
          <strong>{shortOrNotDefined(shown.maMae)}</strong>
        </span>
      </div>

      <div className="playground-split plot-split">
        <Plot2D
          xDomain={[1, SERIES_LENGTH]}
          yDomain={shown.seriesYDomain}
          xLabel="Time step t"
          yLabel="Value y_t"
          ariaLabel={`Time series of 60 steps split chronologically at t = ${shown.splitIndex} with naive and moving-average forecasts.`}
          paths={shown.seriesPaths}
          points={shown.seriesPoints}
          hint="Always split by time: the first 48 steps train baselines; steps 49–60 score forecasts without leaking future rows."
        />
        <Plot2D
          xDomain={[0.5, MAX_LAG + 0.5]}
          yDomain={[-1, 1]}
          xLabel="Lag k"
          yLabel="Autocorrelation r_k"
          ariaLabel={`Sample autocorrelation bars for lags 1 to ${MAX_LAG}; lag-1 correlation is ${shown.lag1Acf.toFixed(3)}.`}
          bars={shown.acfBars}
          paths={shown.acfPaths}
          hint="Bars beyond the dashed ±1.96/√n noise band mark real lag correlation. Non-stationary series decay slowly."
        />
      </div>

      <div className="metric-tiles" role="group" aria-label="Time-series summary metrics">
        <MetricTile name="Behavior" value={state.kind === 'ar1' ? 'Stationary' : state.kind === 'seasonal' ? 'Cyclic' : 'Non-stationary'} meaning="Stationary series hold steady mean, variance and lag links" />
        <MetricTile name="Lag-1 ACF" value={shown.lag1Acf.toFixed(3)} meaning={`Correlation between step t and step t-1 (noise band ±${shown.acfBound.toFixed(2)})`} />
        <MetricTile name="Naive forecast MAE" value={shortOrNotDefined(shown.naiveMae)} meaning="Repeating the last training observation y_T across the future window" />
        <MetricTile name={`${state.window}-step MA MAE`} value={shortOrNotDefined(shown.maMae)} meaning={`Averaging the last ${state.window} training values to smooth random noise`} />
      </div>
    </PlaygroundFrame>
  );
}

export const TimeSeriesPlayground = withPlaygroundBoundary(TimeSeriesPlaygroundView);
