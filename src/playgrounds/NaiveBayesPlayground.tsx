import { useMemo, useReducer } from 'react';
import { ClassControls } from '../components/plot/ClassControls';
import { percent, plainNumber, short } from '../components/plot/format';
import { Plot2D, type PlotPath } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Surface3D } from '../components/plot/Surface3D';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClassDatasetId } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { className } from './classDataState';
import { INITIAL, POINT_CAP, computeModel, reduce, view } from './naiveBayesState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClassDatasetId[] = ['overlap', 'blobs', 'three', 'circles', 'moons', 'xor'];
/** The groups of the built-in data lie along the diagonal of the graph. Seen from the side, their hills stand next to each other. */
const SIDE_VIEW = { x: 1.7, y: -1.5, z: 0.9 };
/** Small numbers written out in full with three digits: 0.0927, 0.000214. */
const exact = (value: number) => plainNumber(value, 3);

/** One bell curve per group for one input, with a line at the value of the new point. */
function BellGraph(props: { curves: Point[][]; top: number; at: number; domain: [number, number]; label: string; names: string[] }) {
  const paths: PlotPath[] = props.curves.map((points, group) => ({ id: `group-${group}`, points, series: group, label: props.names[group] }));
  paths.push({ id: 'at', points: [{ x: props.at, y: 0 }, { x: props.at, y: props.top * 1.1 }], series: 5, label: 'The value of the new point', thin: true });
  return (
    <div className="plot-small">
      <Plot2D
        xDomain={props.domain}
        yDomain={[0, props.top * 1.1]}
        xLabel={props.label}
        yLabel="fit"
        ariaLabel={`One bell curve for each group for the ${props.label}, with a line at the value of the new point`}
        paths={paths}
      />
    </div>
  );
}

/** What naive Bayes learns for each group, and its calculation for one new point, number by number. */
function NaiveBayesPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  // The model depends on the data only, so dragging the new point does not fit it again.
  const model = useMemo(() => computeModel(state), [state.data]);
  const shown = useMemo(() => view(state, model), [state, model]);
  const names = shown.groups.map((_, group) => className(state.data, group));
  const firstName = state.data.csv ? state.data.csv.names[0] : 'first input (x₁)';
  const secondName = state.data.csv ? state.data.csv.names[1] : 'second input (x₂)';

  return (
    <PlaygroundFrame title="Naive Bayes, number by number" onReset={reset} message={shown.message}>
      <ClassControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={firstName}
          yLabel={secondName}
          ariaLabel="Points of several groups, the regions that naive Bayes gives, and a new point"
          points={shown.points}
          heatmap={shown.regions ?? undefined}
          hint="The grey cross is a new point. Drag it, or any other point. Click to add a point."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) =>
            dispatch(index === shown.dataCount ? { type: 'moveProbe', p } : { type: 'data', action: { type: 'movePoint', index, p } })
          }
        />
      </div>

      {shown.rows && shown.bells && shown.probeLabel !== null && (
        <>
          <h4>What the model learned from the points</h4>
          <div className="table-scroll">
            <table className="optimizer-table">
              <thead>
                <tr>
                  <th scope="col">Group</th>
                  <th scope="col">Share of the points</th>
                  <th scope="col">First input: centre, spread</th>
                  <th scope="col">Second input: centre, spread</th>
                </tr>
              </thead>
              <tbody>
                {shown.groups.map((group, k) =>
                  group.prior === 0 ? null : (
                    <tr key={k} className={`series-${k}`}>
                      <th scope="row">{names[k]}</th>
                      <td>{short(group.prior)}</td>
                      <td>
                        {short(group.mean.x)}, {short(group.spread.x)}
                      </td>
                      <td>
                        {short(group.mean.y)}, {short(group.spread.y)}
                      </td>
                    </tr>
                  ),
                )}
              </tbody>
            </table>
          </div>

          <h4>
            The calculation for the grey cross at ({short(state.probe.x)}, {short(state.probe.y)})
          </h4>
          <div className="table-scroll">
            <table className="optimizer-table">
              <thead>
                <tr>
                  <th scope="col">Group</th>
                  <th scope="col">Share</th>
                  <th scope="col">× fit of the first input</th>
                  <th scope="col">× fit of the second input</th>
                  <th scope="col">= product</th>
                  <th scope="col">Chance</th>
                </tr>
              </thead>
              <tbody>
                {shown.rows.map((row, k) =>
                  row.prior === 0 ? null : (
                    <tr key={k} className={`series-${k}`}>
                      <th scope="row">{names[k]}</th>
                      <td>{short(row.prior)}</td>
                      <td>{exact(row.fitX)}</td>
                      <td>{exact(row.fitY)}</td>
                      <td>{exact(row.product)}</td>
                      <td>
                        <strong>{percent(row.chance)}</strong>
                      </td>
                    </tr>
                  ),
                )}
              </tbody>
            </table>
          </div>
          <p className="playground-readout" role="status">
            The chance of a group is its product divided by the sum of all the products. The new point is put in{' '}
            <strong>{names[shown.probeLabel]}</strong>.
            <br />
            The model is right for {percent(shown.accuracy ?? 0)} of the data points.
          </p>

          <h4>Where the "fit" numbers come from</h4>
          <p className="playground-note">
            For each input, every group has its own bell curve. The fit is the height of that curve at the value of the new point (the thin grey
            line).
          </p>
          <BellGraph curves={shown.bells.first} top={shown.bells.top} at={state.probe.x} domain={shown.xDomain} label={firstName} names={names} />
          <BellGraph curves={shown.bells.second} top={shown.bells.top} at={state.probe.y} domain={shown.yDomain} label={secondName} names={names} />
        </>
      )}

      <h4>The groups as hills</h4>
      <p className="playground-note">
        The floor is the graph above, with the data points lying on it. The height is the product from the table: share × fit × fit. Every group
        makes one hill. A new point belongs to the group whose hill is higher at its place. Drag to turn the picture.
      </p>
      <Surface3D
        x={shown.surface.x}
        y={shown.surface.y}
        z={shown.surface.z}
        xLabel="x₁"
        yLabel="x₂"
        zLabel="product"
        ariaLabel="One hill for each group over the two inputs; the border between two groups runs through the valley between their hills"
        points={shown.surface.points}
        eye={SIDE_VIEW}
        fallbackSrc="/fallback/naive-bayes-hills.png"
        fallbackAlt="Two smooth hills side by side, one over each group of points, with a valley between them"
      />
    </PlaygroundFrame>
  );
}

export const NaiveBayesPlayground = withPlaygroundBoundary(NaiveBayesPlaygroundView);
