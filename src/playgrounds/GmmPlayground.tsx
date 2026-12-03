import { useId, useMemo, useReducer } from 'react';
import { ClusterControls } from '../components/plot/ClusterControls';
import { percent, short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClusterDatasetId } from '../ml/clusterData';
import { clusterPointsOf } from './clusterDataState';
import { INITIAL, K_RANGE, POINT_CAP, computeHills, computeKMeans, computeRun, reduce, view } from './gmmState';
import { parseOption } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClusterDatasetId[] = ['stripes', 'stretched', 'blobs', 'uneven', 'moons', 'rings'];
const COLOUR_NAMES = ['blue', 'orange', 'green', 'pink', 'yellow'];
/** Seen along the diagonal and from above: two long hills that run along the diagonal then stand side by side. */
const HILLS_VIEW = { x: -1.3, y: -1.3, z: 1.5 };

/** A Gaussian mixture fitted with EM: the E and M steps played back, the bells as ellipses, and the mixture as hills. */
function GmmPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  // EM is only run again when the data, the number of bells or the start changes, not on every playback frame.
  const steps = useMemo(() => computeRun(state), [state.data, state.k, state.seed]);
  const centres = useMemo(() => computeKMeans(state), [state.data, state.k, state.seed]);
  const hills = useMemo(() => computeHills(steps), [steps]);
  const floorPoints = useMemo(() => clusterPointsOf(state.data).map((p) => ({ x: p.x, y: p.y, z: 0 })), [state.data]);
  const shown = useMemo(() => view(state, steps, centres), [state, steps, centres]);
  const nameOf = (bell: number) => `${COLOUR_NAMES[bell] ?? `number ${bell + 1}`} bell`;

  return (
    <PlaygroundFrame title="A mixture of bells, fitted step by step" onReset={reset} message={shown.message}>
      <ClusterControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? `${state.data.csv.names[0]} (stretched to 1–9)` : 'first input (x₁)'}
          yLabel={state.data.csv ? `${state.data.csv.names[1]} (stretched to 1–9)` : 'second input (x₂)'}
          ariaLabel="Points without labels in the colour of the bell with their biggest share, and two closed lines around every bell that show its place and shape"
          points={shown.points}
          paths={shown.ellipses}
          heatmap={shown.regions ?? undefined}
          hint="Drag the diamond to see how a place is shared between the bells. A point with a ring belongs to no bell for more than 90%. Drag a point to move it, or click to add one."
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
        Shares of the bells: {shown.shares.map((share, bell) => `${nameOf(bell)} ${percent(share)}`).join(' · ')}
        <br />
        The diamond belongs to: {shown.probeShares.map((share, bell) => `${nameOf(bell)} ${percent(share)}`).join(' · ')}
        <br />
        Points with a ring (no bell above 90%): {shown.unsureCount} · log-likelihood: <strong>{short(shown.logLikelihood)}</strong>
      </p>

      <div className="playground-controls">
        <Slider id="bells-slider" label="Number of bells (k)" value={state.k} min={K_RANGE[0]} max={K_RANGE[1]} step={1} defaultValue={INITIAL.k} onChange={(k) => dispatch({ type: 'setK', k })} />
      </div>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-regions`}>Pale colours show</label>
          <select id={`${id}-regions`} value={state.regions} onChange={(event) => { const regions = parseOption(event.target.value, ['mixture', 'kmeans', 'none'] as const); if (regions) dispatch({ type: 'setRegions', regions }); }}>
            <option value="mixture">The bell with the biggest share (mixture)</option>
            <option value="kmeans">The closest centre (k-means)</option>
            <option value="none">Nothing</option>
          </select>
        </span>
        <button type="button" onClick={() => dispatch({ type: 'newStart' })}>
          New random start
        </button>
      </div>

      {shown.curve.length > 1 && (
        <>
          <h4>The log-likelihood after every round</h4>
          <div className="plot-small">
            <Plot2D
              xDomain={[0, Math.max(1, shown.curve.length - 1)]}
              yDomain={shown.curveDomain}
              xLabel="round (one E step and one M step)"
              yLabel="log-likelihood"
              ariaLabel="The log-likelihood of the mixture after every round of EM. It never falls."
              paths={[{ id: 'likelihood', points: shown.curve, series: 1, label: 'How well the bells describe the points (higher is better)', headIndex: shown.curveHead }]}
            />
          </div>
        </>
      )}

      <h4>The finished mixture as hills</h4>
      <p className="playground-note">
        The height shows how dense the mixture expects the points to be at each place. Every bell is one hill. The dots on the floor are the
        data points. Drag to turn the picture.
      </p>
      <Surface3D
        x={hills.x}
        y={hills.y}
        z={hills.z}
        xLabel="first input"
        yLabel="second input"
        zLabel="density"
        ariaLabel="The density of the finished mixture drawn as hills over the two inputs, with the data points on the floor"
        points={floorPoints}
        eye={HILLS_VIEW}
        fallbackSrc="/fallback/mixture-hills.png"
        fallbackAlt="Two long narrow hills side by side over a floor, with dots under each hill"
      />
    </PlaygroundFrame>
  );
}

export const GmmPlayground = withPlaygroundBoundary(GmmPlaygroundView);
