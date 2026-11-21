import { useMemo, useReducer } from 'react';
import { ClusterControls } from '../components/plot/ClusterControls';
import { short } from '../components/plot/format';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import type { ClusterDatasetId } from '../ml/clusterData';
import { ANGLE_RANGE, CLOUD_INITIAL, INITIAL, KEPT_RANGE, POINT_CAP, cloudView, reduce, reduceCloud, view } from './pcaState';

const DATASETS: ClusterDatasetId[] = ['stretched', 'stripes', 'blobs', 'moons', 'rings', 'uneven'];
const percent = (share: number) => `${(Math.round(share * 1000) / 10).toFixed(1)}%`;
/** From the side that faces the sheet, so that it is seen as a surface with the cloud on it, not edge-on as a line. */
const SHEET_VIEW = { x: -0.6, y: -1.8, z: 1.4 };

/** Two inputs: a line through the mean that the learner turns, to find the direction that keeps the most spread. */
export function PcaPlayground() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const [resets, countReset] = useReducer((count: number) => count + 1, 0);
  const reset = () => {
    dispatch({ type: 'reset' });
    countReset();
  };
  const shown = useMemo(() => view(state), [state]);
  const dataIndexes = useMemo(() => Array.from({ length: shown.dataCount }, (_, i) => i), [shown.dataCount]);

  return (
    <PlaygroundFrame title="Turn the line: which direction keeps the most spread?" onReset={reset} message={shown.message}>
      <ClusterControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? `${state.data.csv.names[0]} (stretched to 1–9)` : 'first input (x₁)'}
          yLabel={state.data.csv ? `${state.data.csv.names[1]} (stretched to 1–9)` : 'second input (x₂)'}
          ariaLabel="Points, a line through their mean that can be turned, a short line from every point to its closest place on that line, and two arrows for the directions that PCA finds"
          points={shown.points}
          movable={dataIndexes}
          paths={[{ id: 'line', points: shown.line, series: 5, label: 'The line: each point is replaced by its closest place on it' }, ...shown.droplines]}
          arrows={shown.arrows}
          hint="The ringed diamond is the mean. The two arrows are the directions that PCA finds. Drag a point to move it, or click to add one."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) => dispatch({ type: 'data', action: { type: 'movePoint', index, p } })}
        />
      </div>

      <p className="playground-readout" role="status">
        The line at {state.angle}° keeps <strong>{percent(shown.keptShare)}</strong> of the spread ({short(shown.kept)} of {short(shown.total)}) and
        loses {short(shown.lost)}.
        <br />
        The best direction is {short(shown.bestAngle)}°. It keeps {percent(shown.bestShare)}.
      </p>

      <div className="playground-controls">
        <Slider
          id="angle-slider"
          label="Direction of the line (degrees)"
          value={state.angle}
          min={ANGLE_RANGE[0]}
          max={ANGLE_RANGE[1]}
          step={1}
          defaultValue={INITIAL.angle}
          onChange={(angle) => dispatch({ type: 'setAngle', angle })}
        />
      </div>
      <div className="playground-row">
        <button type="button" onClick={() => dispatch({ type: 'snapToBest' })}>
          Turn the line to the best direction
        </button>
      </div>

      <h4>The share of the spread that the line keeps, for every direction</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={[ANGLE_RANGE[0], ANGLE_RANGE[1]]}
          yDomain={[0, 1.05]}
          xLabel="direction of the line (degrees)"
          yLabel="share kept"
          ariaLabel="The share of the spread that the line keeps for every direction from 0 to 180 degrees"
          paths={[{ id: 'kept', points: shown.curve, series: 1, label: 'Share of the spread along the line', headIndex: shown.curveHead }]}
        />
      </div>
    </PlaygroundFrame>
  );
}

/** Three inputs that lie close to a flat sheet: kept as one, two or three numbers, and built up again. */
export function CloudPlayground() {
  const [state, dispatch] = useReducer(reduceCloud, CLOUD_INITIAL);
  const shown = useMemo(() => cloudView(state), [state]);
  const points = useMemo(
    () => [...shown.original.map((p) => ({ ...p, series: 0 })), ...shown.rebuilt.map((p) => ({ ...p, series: 1 }))],
    [shown.original, shown.rebuilt],
  );
  const reach = Math.ceil(Math.max(...shown.flat.map((p) => Math.max(Math.abs(p.x), Math.abs(p.y)))) * 1.1);

  return (
    <PlaygroundFrame title="Three numbers that really hold two" onReset={() => dispatch({ type: 'reset' })}>
      <p className="playground-note">
        Every blue circle is one example with three inputs. The cloud is nearly flat: the surface is the flat sheet that PCA lays through it.
        The orange squares are the examples built up again from the kept directions only. Drag to turn the picture.
      </p>
      <Surface3D
        x={shown.sheet.x}
        y={shown.sheet.y}
        z={shown.sheet.z}
        xLabel="first input"
        yLabel="second input"
        zLabel="third input"
        ariaLabel="A cloud of points with three inputs that lies close to a tilted flat sheet, and the same points built up again from fewer numbers"
        points={points}
        eye={SHEET_VIEW}
        fallbackSrc="/fallback/pca-sheet.png"
        fallbackAlt="A tilted flat sheet in a box, with a cloud of dots lying close to it"
      />
      <p className="playground-readout" role="status">
        {state.kept} of 3 directions kept: <strong>{percent(shown.keptShare)}</strong> of the spread
        <br />
        Mean squared distance between a point and its rebuilt copy: {short(shown.error)}
      </p>
      <div className="playground-controls">
        <Slider
          id="kept-slider"
          label="Directions kept (numbers for each example)"
          value={state.kept}
          min={KEPT_RANGE[0]}
          max={KEPT_RANGE[1]}
          step={1}
          defaultValue={CLOUD_INITIAL.kept}
          onChange={(kept) => dispatch({ type: 'setKept', kept })}
        />
      </div>

      <h4>The same examples as two numbers: the flat picture</h4>
      <div className="plot-square">
        <Plot2D
          xDomain={[-reach, reach]}
          yDomain={[-reach, reach]}
          xLabel="place along the 1st direction"
          yLabel="place along the 2nd direction"
          ariaLabel="Every example drawn with its place along the first and along the second direction"
          points={shown.flat}
        />
      </div>

      <h4>The share of the spread along each direction</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={[0.4, 3.6]}
          yDomain={[0, 1]}
          xLabel="direction (1st, 2nd, 3rd)"
          yLabel="share of the spread"
          ariaLabel="Three bars: the share of the spread along the first, the second and the third direction. Kept directions are drawn strong, dropped ones faint."
          bars={shown.bars}
        />
      </div>
    </PlaygroundFrame>
  );
}
