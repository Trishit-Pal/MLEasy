import { useId, useMemo, useReducer } from 'react';
import { short } from '../components/plot/format';
import { linspace } from '../components/plot/geometry';
import { Plot2D, type PlotArrow, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { SURFACES, type SurfaceId } from '../ml/surfaces';
import { GRADIENT_SURFACES, INITIAL, STEP_SIZE_RANGE, reduce, view } from './gradientState';
import { heightGrid } from './optimizerState';

const MAP_COLUMNS = 140;
const MAP_ROWS = 90;
const GRID_3D = 41;

/** Move a point on a surface and see its gradient as an arrow; step downhill one step at a time. */
export function GradientPlayground() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
  const surface = SURFACES[state.surface];

  const map = useMemo(() => ({ values: heightGrid(surface, MAP_COLUMNS, MAP_ROWS), scale: surface.scale }), [surface]);
  const grid3d = useMemo(
    () => ({
      x: linspace(surface.xDomain[0], surface.xDomain[1], GRID_3D),
      y: linspace(surface.yDomain[0], surface.yDomain[1], GRID_3D),
      z: heightGrid(surface, GRID_3D, GRID_3D),
    }),
    [surface],
  );
  const path3d = useMemo(
    () => [{ x: shown.path.map((p) => p.x), y: shown.path.map((p) => p.y), z: shown.path.map((p) => surface.f(p)), series: 0, name: 'Where the point has been' }],
    [shown.path, surface],
  );

  const point: PlotPoint[] = [state.p];
  const trail: PlotPath[] = [{ id: 'trail', points: shown.path, series: 0, label: 'Where the point has been', thin: true }];
  const arrows: PlotArrow[] = shown.isFlat
    ? []
    : [
        { id: 'uphill', ...shown.uphill, series: 1, label: 'uphill' },
        { id: 'downhill', ...shown.downhill, series: 2, label: 'downhill' },
      ];

  return (
    <PlaygroundFrame title="The gradient: which way is uphill?" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-surface`}>Surface</label>
          <select id={`${id}-surface`} value={state.surface} onChange={(event) => dispatch({ type: 'setSurface', surface: event.target.value as SurfaceId })}>
            {GRADIENT_SURFACES.map((surfaceId) => (
              <option key={surfaceId} value={surfaceId}>
                {SURFACES[surfaceId].label}
              </option>
            ))}
          </select>
        </span>
      </div>
      <p className="playground-note">The map shows a surface from above. Dark colours are low ground. Yellow is high ground.</p>

      <Plot2D
        xDomain={surface.xDomain}
        yDomain={surface.yDomain}
        xLabel="w1"
        yLabel="w2"
        ariaLabel="Map of a surface seen from above, with a point and two arrows: one pointing uphill and one pointing downhill"
        heatmap={map}
        paths={trail}
        arrows={arrows}
        points={point}
        hint="Drag the point, or click anywhere on the map. The orange arrow is the gradient: it points uphill. The green arrow points the opposite way."
        onAddPoint={(p) => dispatch({ type: 'move', p })}
        onMovePoint={(_, p) => dispatch({ type: 'move', p })}
      />

      <p className="playground-readout" role="status">
        Point: w1 = {short(state.p.x)}, w2 = {short(state.p.y)} · height = {short(shown.height)}
        <br />
        Gradient = ({short(shown.gradient.x)}, {short(shown.gradient.y)}){' '}
        {shown.isFlat && '· The ground is flat here, so there is no uphill direction. This is the lowest point.'}
      </p>

      <div className="playground-row">
        <button type="button" className="playback-play" onClick={() => dispatch({ type: 'step' })}>
          Take one step downhill
        </button>
      </div>
      <div className="playground-controls">
        <Slider
          id="step-slider"
          label="Step size (learning rate)"
          value={state.stepSize}
          min={STEP_SIZE_RANGE[0]}
          max={STEP_SIZE_RANGE[1]}
          step={0.01}
          defaultValue={INITIAL.stepSize}
          format={(value) => value.toFixed(2)}
          onChange={(stepSize) => dispatch({ type: 'setStepSize', stepSize })}
        />
      </div>

      <h4>The same surface in 3D</h4>
      <p className="playground-note">The height is the value of the surface. Drag the graph to turn it.</p>
      <Surface3D
        x={grid3d.x}
        y={grid3d.y}
        z={grid3d.z}
        paths={path3d}
        xLabel="w1"
        yLabel="w2"
        zLabel="height"
        ariaLabel={`3D graph of the surface "${surface.label}" with the point and the path it has taken`}
        fallbackSrc={`/fallback/surface-${surface.id}.png`}
        fallbackAlt={`A 3D picture of the surface "${surface.label}". ${surface.about}`}
      />
    </PlaygroundFrame>
  );
}
