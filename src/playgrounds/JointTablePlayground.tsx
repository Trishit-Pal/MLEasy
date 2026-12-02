import { useMemo, useReducer } from 'react';
import { NOT_DEFINED, short, shortOrNotDefined } from '../components/plot/format';
import { MetricTile } from '../components/plot/MetricTile';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { CARS, CHILDREN, INITIAL, MAX_COUNT, reduce, view } from './jointTableState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const formatCount = (n: number): string => (Number.isInteger(n) ? String(n) : short(n));
const rowLabel = (cars: number): string => (cars === 1 ? '1 car' : `${cars} cars`);
const colLabel = (children: number): string => (children === 1 ? '1 child' : `${children} children`);

/** Edit a 2 x 3 table of family counts to inspect marginals, conditionals, independence, covariance and correlation. */
function JointTablePlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);

  const selectedCars = CARS[state.selectedRow];
  const independenceText =
    shown.independent === null ? NOT_DEFINED : shown.independent ? 'independent' : 'not independent';
  const conditionalParts = CHILDREN.map(
    (children, j) => `P(Y = ${children} | X = ${selectedCars}) = ${shortOrNotDefined(shown.conditionalY?.[j])}`,
  );

  return (
    <PlaygroundFrame title="Two things at once: cars (X) and children (Y)" onReset={() => dispatch({ type: 'reset' })} message={shown.message}>
      <div className="playground-row">
        <button type="button" onClick={() => dispatch({ type: 'reset' })}>
          20 families (start)
        </button>
        <button type="button" onClick={() => dispatch({ type: 'useZeroCovariance' })}>
          Zero covariance, not independent
        </button>
        <button type="button" onClick={() => dispatch({ type: 'makeIndependent' })} disabled={shown.total === 0}>
          Fill independent table with same margins
        </button>
      </div>

      <div className="playground-row" role="group" aria-label="Pick a row to inspect conditional chances">
        <span>Inspect row:</span>
        {CARS.map((cars, i) => (
          <button
            key={cars}
            type="button"
            aria-pressed={state.selectedRow === i}
            onClick={() => dispatch({ type: 'selectRow', row: i })}
          >
            X = {rowLabel(cars)}
          </button>
        ))}
      </div>

      <div className="table-scroll">
        <table className="joint-table">
          <thead>
            <tr>
              <th scope="col">Cars (X) \ Children (Y)</th>
              {CHILDREN.map((children) => (
                <th key={children} scope="col">
                  Y = {children} ({colLabel(children)})
                </th>
              ))}
              <th scope="col">Row total / p_X(x)</th>
            </tr>
          </thead>
          <tbody>
            {CARS.map((cars, i) => (
              <tr key={cars} className={state.selectedRow === i ? 'is-picked' : undefined}>
                <th scope="row">X = {rowLabel(cars)}</th>
                {CHILDREN.map((children, j) => {
                  const count = state.counts[i][j];
                  const chance = shown.jointChances?.[i][j] ?? null;
                  return (
                    <td key={children}>
                      <div className="joint-cell">
                        <button
                          type="button"
                          aria-label={`One fewer family with ${rowLabel(cars)} and ${colLabel(children)}`}
                          disabled={count <= 0}
                          onClick={() => dispatch({ type: 'stepCell', row: i, col: j, delta: -1 })}
                        >
                          −
                        </button>
                        <span className="joint-count">{formatCount(count)}</span>
                        <button
                          type="button"
                          aria-label={`One more family with ${rowLabel(cars)} and ${colLabel(children)}`}
                          disabled={count >= MAX_COUNT}
                          onClick={() => dispatch({ type: 'stepCell', row: i, col: j, delta: 1 })}
                        >
                          +
                        </button>
                      </div>
                      <span className="joint-chance">p = {shortOrNotDefined(chance)}</span>
                    </td>
                  );
                })}
                <td>
                  <span className="joint-total">{formatCount(shown.rowTotals[i])}</span>
                  <span className="joint-chance">p_X = {shortOrNotDefined(shown.marginalX?.[i])}</span>
                </td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <th scope="row">Column total / p_Y(y)</th>
              {CHILDREN.map((children, j) => (
                <td key={children}>
                  <span className="joint-total">{formatCount(shown.colTotals[j])}</span>
                  <span className="joint-chance">p_Y = {shortOrNotDefined(shown.marginalY?.[j])}</span>
                </td>
              ))}
              <td>
                <span className="joint-total">{formatCount(shown.total)}</span>
                <span className="joint-chance">total families</span>
              </td>
            </tr>
          </tfoot>
        </table>
      </div>

      <p className="playground-readout" role="status">
        Row X = {rowLabel(selectedCars)}: {conditionalParts.join(' · ')}
      </p>

      <div className="metric-tiles" role="status" aria-label="Summary numbers of the joint table">
        <MetricTile name="Independence" value={independenceText} meaning="whether every p(x, y) = p_X(x) × p_Y(y)" />
        <MetricTile
          name={`Conditional mean E[Y | X = ${selectedCars}]`}
          value={shortOrNotDefined(shown.conditionalMeanY)}
          meaning={`average children when X = ${rowLabel(selectedCars)}`}
        />
        <MetricTile name="Covariance Cov(X, Y)" value={shortOrNotDefined(shown.covariance)} meaning="whether X and Y rise together" />
        <MetricTile name="Correlation ρ" value={shortOrNotDefined(shown.correlation)} meaning="covariance scaled between −1 and 1" />
      </div>
    </PlaygroundFrame>
  );
}

export const JointTablePlayground = withPlaygroundBoundary(JointTablePlaygroundView);
