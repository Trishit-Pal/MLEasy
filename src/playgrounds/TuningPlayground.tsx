import { useMemo, useReducer } from 'react';
import { plainNumber, short } from '../components/plot/format';
import { Plot2D, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { INITIAL, MAP_X_DOMAIN, MAP_Y_DOMAIN, lossMap, reduce, view, type Search, type Try } from './tuningState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const GRID_SERIES = 0;
const RANDOM_SERIES = 1;

function marks(search: Search, series: number, shape: 'square' | 'triangle'): PlotPoint[] {
  const isBest = (t: Try) => t === search.best;
  return [
    ...search.tries.filter((t) => !isBest(t)).map((t) => ({ x: t.degree, y: t.logRidge, series, shape })),
    { x: search.best.degree, y: search.best.logRidge, series, shape: 'diamond' as const }, // the winner, drawn last so it is on top
  ];
}

function ResultTile({ name, search }: { name: string; search: Search }) {
  return (
    <div className="metric-tile">
      <span className="metric-name">{name}: best of {search.tries.length} tries</span>
      <span className="metric-value">validation loss {short(search.best.loss)}</span>
      <span className="metric-meaning">
        degree {search.best.degree}, ridge strength {plainNumber(10 ** search.best.logRidge)}. Loss of this model on the test points:{' '}
        {short(search.testLoss)}
      </span>
    </div>
  );
}

/** Two ways to look for good settings, on a map of the validation loss. */
function TuningPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
  const map = useMemo(() => lossMap(), []);
  const points = useMemo(
    () => [...marks(shown.grid, GRID_SERIES, 'square'), ...marks(shown.random, RANDOM_SERIES, 'triangle')],
    [shown],
  );

  return (
    <PlaygroundFrame title="Search for the best settings" onReset={() => dispatch({ type: 'reset' })}>
      <p className="playground-note">
        Every place on the map is one pair of settings. The colour is the validation loss of a model trained with them. Dark is
        good. On the up-down axis, −4 means a ridge strength of 0.0001, 0 means 1, and 3 means 1000.
      </p>
      <Plot2D
        xDomain={MAP_X_DOMAIN}
        yDomain={MAP_Y_DOMAIN}
        xLabel="degree of the curve"
        yLabel="ridge strength (as a power of 10)"
        ariaLabel="Map of the validation loss for every degree and ridge strength, with the settings tried by grid search and by random search"
        heatmap={map}
        points={points}
      />
      <ul className="plot-legend">
        <li className={`series-${GRID_SERIES}`}>
          <svg width="14" height="14" aria-hidden="true">
            <rect className="legend-mark" x="2" y="2" width="10" height="10" />
          </svg>
          Grid search tries
        </li>
        <li className={`series-${RANDOM_SERIES}`}>
          <svg width="14" height="14" aria-hidden="true">
            <polygon className="legend-mark" points="7,1 1,12 13,12" />
          </svg>
          Random search tries
        </li>
        <li>
          <svg width="14" height="14" aria-hidden="true">
            <rect className="plot-legend-train" x="3" y="3" width="8" height="8" transform="rotate(45 7 7)" />
          </svg>
          A diamond marks the best try of each search
        </li>
      </ul>

      <div className="metric-tiles" role="status">
        <ResultTile name="Grid search" search={shown.grid} />
        <ResultTile name="Random search" search={shown.random} />
      </div>

      <div className="playground-controls">
        <Slider
          id="budget-slider"
          label="Values tried for each setting"
          value={state.perAxis}
          min={2}
          max={6}
          step={1}
          defaultValue={INITIAL.perAxis}
          format={(value) => `${value} (${value * value} tries)`}
          onChange={(perAxis) => dispatch({ type: 'setPerAxis', perAxis })}
        />
      </div>
      <div className="playground-row">
        <button type="button" onClick={() => dispatch({ type: 'newRandom' })}>
          New random tries
        </button>
      </div>
    </PlaygroundFrame>
  );
}

export const TuningPlayground = withPlaygroundBoundary(TuningPlaygroundView);
