import { useId, useMemo, useReducer } from 'react';
import { ClassControls } from '../components/plot/ClassControls';
import { percent, plainNumber, short } from '../components/plot/format';
import { Plot2D, type PlotArrow } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClassDatasetId } from '../ml/classData';
import { className } from './classDataState';
import { INITIAL, K_RANGE, POINT_CAP, computeModel, reduce, view } from './knnState';
import { parseOption } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClassDatasetId[] = ['moons', 'circles', 'xor', 'overlap', 'three'];

/** A new point, its k nearest neighbours, their votes, and the regions that follow from them. */
function KnnPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  // The regions and the accuracy curves do not depend on the place of the new point, so dragging it stays smooth.
  const model = useMemo(() => computeModel(state), [state.data, state.k, state.metric, state.weighted]);
  const shown = useMemo(() => view(state, model), [state, model]);

  // a line from the new point to each neighbour that votes
  const arrows: PlotArrow[] = shown.neighbours.map((neighbour, i) => ({ id: `neighbour-${i}`, from: state.probe, to: neighbour, series: 5 }));

  return (
    <PlaygroundFrame title="Ask the nearest neighbours" onReset={reset} message={shown.message}>
      <ClassControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? state.data.csv.names[0] : 'first input (x₁)'}
          yLabel={state.data.csv ? state.data.csv.names[1] : 'second input (x₂)'}
          ariaLabel="Points of several groups, the regions that k-nearest neighbours gives, and a new point joined to its nearest neighbours"
          points={shown.points}
          arrows={arrows}
          heatmap={shown.regions ?? undefined}
          hint="The grey cross is a new point. The arrows lead to the neighbours that vote for it. Drag the cross, or any point. Click to add a point."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) =>
            dispatch(index === shown.dataCount ? { type: 'moveProbe', p } : { type: 'data', action: { type: 'movePoint', index, p } })
          }
        />
      </div>

      {shown.votes && shown.probeLabel !== null && (
        <p className="playground-readout" role="status">
          The {shown.usedK} nearest {shown.usedK === 1 ? 'neighbour votes' : 'neighbours vote'}:{' '}
          {shown.votes.map((vote, group) => `${className(state.data, group)} ${state.weighted ? plainNumber(vote, 3) : short(vote)}`).join(' · ')}
          {state.weighted && ' (each vote counts 1 ÷ distance)'}
          <br />
          The new point is put in <strong>{className(state.data, shown.probeLabel)}</strong>.
          <br />
          Right for {percent(shown.trainAccuracy ?? 0)} of the data points.
        </p>
      )}

      <div className="playground-controls">
        <Slider
          id="k-slider"
          label="Number of neighbours (k)"
          value={state.k}
          min={K_RANGE[0]}
          max={K_RANGE[1]}
          step={1}
          defaultValue={INITIAL.k}
          onChange={(k) => dispatch({ type: 'setK', k })}
        />
      </div>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-metric`}>Distance</label>
          <select id={`${id}-metric`} value={state.metric} onChange={(event) => { const metric = parseOption(event.target.value, ['euclidean', 'manhattan'] as const); if (metric) dispatch({ type: 'setMetric', metric }); }}>
            <option value="euclidean">Straight line</option>
            <option value="manhattan">City block (left-right plus up-down)</option>
          </select>
        </span>
        <label>
          <input type="checkbox" checked={state.weighted} onChange={(event) => dispatch({ type: 'setWeighted', weighted: event.target.checked })} />{' '}
          Closer neighbours count more
        </label>
      </div>

      {shown.curves && (
        <>
          <h4>How good is each k?</h4>
          <div className="plot-small">
            <Plot2D
              xDomain={[K_RANGE[0], K_RANGE[1]]}
              yDomain={[0.3, 1.04]}
              xLabel="number of neighbours (k)"
              yLabel="share of right answers"
              ariaLabel="The share of right answers for every k, on points the model has seen and on points that were kept aside"
              paths={[
                { id: 'seen', points: shown.curves.seen, series: 0, label: 'On points the model has seen', headIndex: shown.usedK - 1, thin: true },
                { id: 'unseen', points: shown.curves.unseen, series: 1, label: 'On points that were kept aside', headIndex: shown.usedK - 1 },
              ]}
            />
          </div>
          <p className="playground-note">
            For this graph, 30% of the points are kept aside. The model only knows the other 70%. The dots mark the k that is chosen now.
          </p>
        </>
      )}
    </PlaygroundFrame>
  );
}

export const KnnPlayground = withPlaygroundBoundary(KnnPlaygroundView);
