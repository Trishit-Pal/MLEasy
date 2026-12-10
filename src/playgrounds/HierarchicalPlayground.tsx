import { useId, useMemo, useReducer } from 'react';
import { ClusterControls } from '../components/plot/ClusterControls';
import { plural, short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClusterDatasetId } from '../ml/clusterData';
import type { Linkage } from '../ml/hierarchical';
import { INITIAL, K_SLIDER_RANGE, POINT_CAP, computeMerges, reduce, view } from './hierarchicalState';
import { parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClusterDatasetId[] = ['blobs', 'uneven', 'stretched', 'moons', 'rings'];
const LINKAGE_NAMES: Record<Linkage, string> = {
  single: 'Single (the two closest points)',
  complete: 'Complete (the two farthest points)',
  average: 'Average (the mean of all pairs)',
  ward: 'Ward (the smallest rise of the inertia)',
};

/** Hierarchical clustering: the joins played back, and the tree of joins with the line where it is cut. */
function HierarchicalPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  // The joins are only calculated again when the data or the linkage changes, not when the tree is cut elsewhere.
  const merges = useMemo(() => computeMerges(state), [state.data, state.linkage]);
  const shown = useMemo(() => view(state, merges), [state, merges]);

  return (
    <PlaygroundFrame title="Joining the closest clusters, one pair at a time" onReset={reset} message={shown.message}>
      <ClusterControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? `${state.data.csv.names[0]} (stretched to 1–9)` : 'first input (x₁)'}
          yLabel={state.data.csv ? `${state.data.csv.names[1]} (stretched to 1–9)` : 'second input (x₂)'}
          ariaLabel="Points without labels, drawn with the colour and shape of the cluster they are in at this step"
          points={shown.points}
          hint="Points with a ring were added to their cluster by the last join. Drag a point to move it, or click to add one."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) => dispatch({ type: 'data', action: { type: 'movePoint', index, p } })}
        />
      </div>

      {/* The start is not the last frame here, so a playback that is running must be stopped by Reset: a new key builds it again. */}
      <Playback
        key={`playback-${resets}-${state.linkage}`}
        length={shown.lastStep + 1}
        index={shown.step}
        onIndex={(step) => dispatch({ type: 'setStep', step })}
        stepLabel={(step) => `Join ${step} of ${shown.lastStep} · ${plural(shown.clusters, 'cluster', 'clusters')} left · ${shown.stepText}`}
      />

      <p className="playground-readout" role="status">
        {plural(shown.clusters, 'cluster', 'clusters')} · points in the biggest ones: {shown.sizes.join(', ')}
        <br />
        {shown.lastDistance === null ? 'No join yet' : `Last join at a distance of ${short(shown.lastDistance)}`}
        {shown.nextDistance !== null && ` · the next join would be at ${short(shown.nextDistance)}`}
      </p>

      <div className="playground-controls">
        <Slider
          id="clusters-slider"
          label="Number of clusters (where the tree is cut)"
          value={Math.min(shown.clusters, K_SLIDER_RANGE[1])}
          min={K_SLIDER_RANGE[0]}
          max={K_SLIDER_RANGE[1]}
          step={1}
          defaultValue={INITIAL.clusters}
          onChange={(clusters) => dispatch({ type: 'setClusters', clusters })}
        />
      </div>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-linkage`}>Distance between two clusters (linkage)</label>
          <select id={`${id}-linkage`} value={state.linkage} onChange={(event) => { const linkage = parseOptionKey(event.target.value, LINKAGE_NAMES); if (linkage) dispatch({ type: 'setLinkage', linkage }); }}>
            {(Object.keys(LINKAGE_NAMES) as Linkage[]).map((linkage) => (
              <option key={linkage} value={linkage}>
                {LINKAGE_NAMES[linkage]}
              </option>
            ))}
          </select>
        </span>
      </div>

      {shown.dendrogram.length > 0 && (
        <>
          <h4>The tree of joins (dendrogram)</h4>
          <Plot2D
            xDomain={[-1, shown.pointCount]}
            yDomain={[0, shown.dendrogramTop]}
            xLabel="the points, side by side in the order of the tree"
            yLabel="distance of the join"
            ariaLabel="The tree of joins. Every bracket joins two clusters at the height of their distance. A level line shows where the tree is cut."
            paths={shown.dendrogram}
          />
          <p className="playground-note">
            Every point starts at the bottom. A bracket joins two clusters, and its height is the distance between them. The level line is the
            cut: each coloured part below it is one cluster. A long way up without a bracket means that the clusters below are far apart.
          </p>
        </>
      )}
    </PlaygroundFrame>
  );
}

export const HierarchicalPlayground = withPlaygroundBoundary(HierarchicalPlaygroundView);
