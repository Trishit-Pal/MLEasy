import { useMemo, useReducer } from 'react';
import { percentRoundedTo1, short } from '../components/plot/format';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { INITIAL, KEPT_RANGE, reduce, view } from './cloudState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

/** From the side that faces the sheet, so that it is seen as a surface with the cloud on it, not edge-on as a line. */
const SHEET_VIEW = { x: -0.6, y: -1.8, z: 1.4 };

/** Three inputs that lie close to a flat sheet: kept as one, two or three numbers, and built up again. */
function CloudPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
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
        {state.kept} of {KEPT_RANGE[1]} directions kept: <strong>{percentRoundedTo1(shown.keptShare)}</strong> of the spread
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
          defaultValue={INITIAL.kept}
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

export const CloudPlayground = withPlaygroundBoundary(CloudPlaygroundView);
