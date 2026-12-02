import { useMemo, useReducer } from 'react';
import { ClusterControls } from '../components/plot/ClusterControls';
import { plural } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClusterDatasetId } from '../ml/clusterData';
import { EPS_RANGE, INITIAL, MIN_POINTS_RANGE, POINT_CAP, computeRun, reduce, view } from './dbscanState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClusterDatasetId[] = ['moons', 'rings', 'blobs', 'withOutliers', 'uneven', 'stretched'];
const ordinal = (n: number) => `${n}${n === 1 ? 'st' : n === 2 ? 'nd' : n === 3 ? 'rd' : 'th'}`;

/** DBSCAN: clusters grow from core point to core point; points in thin regions stay noise. */
function DbscanPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  // The clusters are only calculated again when the data or a setting changes, not when the probe or the playback moves.
  const run = useMemo(() => computeRun(state), [state.data, state.eps, state.minPoints]);
  const shown = useMemo(() => view(state, run), [state, run]);

  return (
    <PlaygroundFrame title="Clusters are the dense regions" onReset={reset} message={shown.message}>
      <ClusterControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? `${state.data.csv.names[0]} (stretched to 1–9)` : 'first input (x₁)'}
          yLabel={state.data.csv ? `${state.data.csv.names[1]} (stretched to 1–9)` : 'second input (x₂)'}
          ariaLabel="Points without labels in the colour and shape of their cluster. Border points carry a ring and noise points are crosses. A circle shows the radius around a movable diamond."
          points={shown.points}
          paths={[{ id: 'radius', points: shown.probeCircle, series: 5, label: 'The radius around the diamond' }]}
          hint="Drag the diamond to see how many points lie within the radius at any place. Drag a point to move it, or click to add one."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) => dispatch(index === shown.probeIndex ? { type: 'moveProbe', p } : { type: 'data', action: { type: 'movePoint', index, p } })}
        />
      </div>

      <Playback
        length={shown.lastStep + 1}
        index={shown.step}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={(step) => `Step ${step} of ${shown.lastStep} · ${shown.stepText}`}
      />

      <p className="playground-readout" role="status">
        {plural(shown.clusters, 'cluster', 'clusters')}
        {shown.clusters > 0 && <> · points in them: {shown.sizes.join(', ')}</>} · {plural(shown.noiseCount, 'noise point', 'noise points')}
        <br />
        {plural(shown.coreCount, 'core point', 'core points')} · {plural(shown.borderCount, 'border point', 'border points')} (with a ring)
        <br />
        Inside the circle around the diamond: {plural(shown.probeCount, 'point', 'points')}. A point at that place would{' '}
        <strong>{shown.probeIsDense ? 'be a core point' : 'not be a core point'}</strong>.
      </p>

      <div className="playground-controls">
        <Slider
          id="eps-slider"
          label="Radius (eps)"
          value={state.eps}
          min={EPS_RANGE[0]}
          max={EPS_RANGE[1]}
          step={0.05}
          defaultValue={INITIAL.eps}
          onChange={(eps) => dispatch({ type: 'setEps', eps })}
        />
        <Slider
          id="min-points-slider"
          label="Points needed within the radius (the point itself counts)"
          value={state.minPoints}
          min={MIN_POINTS_RANGE[0]}
          max={MIN_POINTS_RANGE[1]}
          step={1}
          defaultValue={INITIAL.minPoints}
          onChange={(minPoints) => dispatch({ type: 'setMinPoints', minPoints })}
        />
      </div>

      {shown.distanceCurve.length > 1 && (
        <>
          <h4>A help to choose the radius: the distance to the {ordinal(shown.neighbourRank)} closest neighbour</h4>
          <div className="plot-small">
            <Plot2D
              xDomain={[1, shown.distanceCurve.length]}
              yDomain={[0, shown.distanceTop]}
              xLabel="the points, sorted by this distance"
              yLabel="distance"
              ariaLabel="For every point the distance to its closest neighbours, sorted from small to big, and the chosen radius as a level line"
              paths={[
                { id: 'distances', points: shown.distanceCurve, series: 0, label: `Distance to the ${ordinal(shown.neighbourRank)} closest other point` },
                { id: 'eps', points: shown.epsLine, series: 4, label: 'The chosen radius' },
              ]}
            />
          </div>
          <p className="playground-note">
            A point whose distance lies below the level line is a core point. Where the curve starts to climb steeply, the points begin to
            be far from their neighbours: a radius near that bend, or a little above it, is a good first try.
          </p>
        </>
      )}
    </PlaygroundFrame>
  );
}

export const DbscanPlayground = withPlaygroundBoundary(DbscanPlaygroundView);
