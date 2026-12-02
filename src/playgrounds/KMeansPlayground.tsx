import { useId, useMemo, useReducer } from 'react';
import { ClusterControls } from '../components/plot/ClusterControls';
import { short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClusterDatasetId } from '../ml/clusterData';
import { INITIAL, K_RANGE, POINT_CAP, computeElbow, computeRun, reduce, view } from './kmeansState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClusterDatasetId[] = ['blobs', 'uneven', 'stretched', 'moons', 'rings'];

/** K-means played back step by step: points take the colour of their closest centre, then the centres move. */
function KMeansPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  // The run is only calculated again when the data, k or the start changes, not on every playback frame.
  const steps = useMemo(() => computeRun(state), [state.data, state.k, state.init, state.seed, state.customCentres]);
  const elbow = useMemo(() => computeElbow(state), [state.data]);
  const shown = useMemo(() => view(state, steps, elbow), [state, steps, elbow]);

  return (
    <PlaygroundFrame title="K-means, step by step" onReset={reset} message={shown.message}>
      <ClusterControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? `${state.data.csv.names[0]} (stretched to 1–9)` : 'first input (x₁)'}
          yLabel={state.data.csv ? `${state.data.csv.names[1]} (stretched to 1–9)` : 'second input (x₂)'}
          ariaLabel="Points without labels, the centres of the groups as ringed marks, and a tint that shows which centre is closest at every place"
          points={shown.points}
          heatmap={shown.regions}
          hint="The ringed marks are the centres. Drag a centre to a new starting place, then press Play. Drag a point to move it, or click to add one."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) =>
            dispatch(index >= shown.dataCount ? { type: 'moveCentre', index, p } : { type: 'data', action: { type: 'movePoint', index, p } })
          }
        />
      </div>

      <Playback
        length={shown.lastStep + 1}
        index={shown.step}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={(step) => `Step ${step} of ${shown.lastStep} · ${shown.stepText}`}
      />

      <p className="playground-readout" role="status">
        Inertia: <strong>{short(shown.inertia)}</strong> · points in the groups: {shown.phase === 'start' ? 'none yet' : shown.groupSizes.join(', ')}
        <br />
        {shown.isStuck
          ? `This start ends in a worse answer. Other starts reach an inertia of ${short(shown.bestInertia)}.`
          : `The best of several starts reaches an inertia of ${short(shown.bestInertia)}.`}
      </p>

      <div className="playground-controls">
        <Slider
          id="k-slider"
          label="Number of groups (k)"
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
          <label htmlFor={`${id}-init`}>First centres</label>
          <select id={`${id}-init`} value={state.init} onChange={(event) => dispatch({ type: 'setInit', init: event.target.value === 'plusplus' ? 'plusplus' : 'random' })}>
            <option value="random">Random points</option>
            <option value="plusplus">Careful start (k-means++)</option>
          </select>
        </span>
        <button type="button" onClick={() => dispatch({ type: 'newStart' })}>
          New random start
        </button>
      </div>

      {shown.elbow.length > 1 && (
        <>
          <h4>The best inertia for every number of groups</h4>
          <div className="plot-small">
            <Plot2D
              xDomain={[K_RANGE[0], K_RANGE[1]]}
              yDomain={[0, Math.max(1, shown.elbow[0].y) * 1.05]}
              xLabel="number of groups (k)"
              yLabel="inertia"
              ariaLabel="The best inertia found for every number of groups from 1 to 6"
              paths={[{ id: 'elbow', points: shown.elbow, series: 1, label: 'Inertia of the best of several starts', headIndex: shown.elbowHead }]}
            />
          </div>
          <p className="playground-note">
            More groups always give less inertia. Look for the bend, the "elbow": after it, another group helps only a little.
          </p>
        </>
      )}
    </PlaygroundFrame>
  );
}

export const KMeansPlayground = withPlaygroundBoundary(KMeansPlaygroundView);
