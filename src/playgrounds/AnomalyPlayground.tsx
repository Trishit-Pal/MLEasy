import { useId, useMemo, useReducer } from 'react';
import { ClusterControls } from '../components/plot/ClusterControls';
import { plural, short } from '../components/plot/format';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClusterDatasetId } from '../ml/clusterData';
import { INITIAL, POINT_CAP, SHARE_RANGE, TREES, computeModel, reduce, view } from './anomalyState';
import { parseOption } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClusterDatasetId[] = ['withOutliers', 'blobs', 'moons', 'stripes', 'rings'];

/** A strangeness score for every point and every place, with two methods: distance from the mean in spreads, and random cuts. */
function AnomalyPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  // The scores are only calculated again when the data, the method or the random trees change.
  const model = useMemo(() => computeModel(state), [state.data, state.method, state.seed]);
  const shown = useMemo(() => view(state, model), [state, model]);
  const isForest = state.method === 'isolation';

  return (
    <PlaygroundFrame title="Which points are strange?" onReset={reset} message={shown.message}>
      <ClusterControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? `${state.data.csv.names[0]} (stretched to 1–9)` : 'first input (x₁)'}
          yLabel={state.data.csv ? `${state.data.csv.names[1]} (stretched to 1–9)` : 'second input (x₂)'}
          ariaLabel="Points without labels over a map of the strangeness score. Flagged points are ringed squares, the others circles. A movable diamond shows the score at any place."
          points={shown.points}
          heatmap={shown.heat}
          paths={shown.cuts?.lines ?? []}
          hint="Bright places have a high score: a point there would be strange. Ringed squares are the flagged points. Drag the diamond to read the score at any place. Click to add a point."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) => dispatch(index === shown.probeIndex ? { type: 'moveProbe', p } : { type: 'data', action: { type: 'movePoint', index, p } })}
        />
      </div>

      <p className="playground-readout" role="status">
        {shown.flaggedCount} of {plural(shown.dataCount, 'point', 'points')} flagged
        {shown.threshold !== null && <> (score {short(shown.threshold)} or more)</>}
        {shown.planted && (
          <>
            <br />
            Of the {shown.planted.planted} planted strange points, {shown.planted.found} are flagged.
          </>
        )}
        <br />
        Score at the diamond: <strong>{short(shown.probeScore)}</strong> {isForest ? '(near 1 = strange, below 0.5 = normal)' : 'spreads from the mean'}
        {shown.cuts && (
          <>
            <br />
            {shown.cuts.leftInBox > 1
              ? `In tree ${shown.cuts.tree} the cuts stop after ${shown.cuts.inThisTree}, the limit of a tree. ${shown.cuts.leftInBox} points are still in the box around the diamond, so this tree counts as ${short(shown.cuts.countsAs)} cuts.`
              : `In tree ${shown.cuts.tree} the diamond is alone after ${plural(shown.cuts.inThisTree, 'cut', 'cuts')}.`}{' '}
            Over all {TREES} trees: {short(shown.cuts.average)} cuts on average. A usual point needs about {short(shown.cuts.usual)}.
          </>
        )}
      </p>

      <div className="playground-controls">
        <Slider
          id="share-slider"
          label="Share of the points to flag"
          value={state.share}
          min={SHARE_RANGE[0]}
          max={SHARE_RANGE[1]}
          step={0.01}
          defaultValue={INITIAL.share}
          format={(share) => `${Math.round(share * 100)}%`}
          onChange={(share) => dispatch({ type: 'setShare', share })}
        />
      </div>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-method`}>Method</label>
          <select id={`${id}-method`} value={state.method} onChange={(event) => { const method = parseOption(event.target.value, ['spreads', 'isolation'] as const); if (method) dispatch({ type: 'setMethod', method }); }}>
            <option value="spreads">Distance from the mean in spreads (one bell)</option>
            <option value="isolation">Random cuts (isolation forest)</option>
          </select>
        </span>
        {isForest && (
          <>
            <button type="button" onClick={() => dispatch({ type: 'nextTree' })}>
              Another tree
            </button>
            <button type="button" onClick={() => dispatch({ type: 'newTrees' })}>
              New random trees
            </button>
          </>
        )}
      </div>
    </PlaygroundFrame>
  );
}

export const AnomalyPlayground = withPlaygroundBoundary(AnomalyPlaygroundView);
