import { useId, useMemo, useReducer } from 'react';
import { plainNumber, short } from '../components/plot/format';
import { Plot2D, type PlotArrow, type PlotLine, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { SURFACES, type SurfaceId } from '../ml/surfaces';
import {
  CURVES,
  GAP_RANGE,
  GRADIENT_INITIAL,
  GRADIENT_SURFACES,
  SLOPE_INITIAL,
  STEP_SIZE_RANGE,
  X_RANGE,
  gradientView,
  reduceGradient,
  reduceSlope,
  slopeView,
  type CurveId,
} from './calculusState';
import { heightGrid } from './optimizerState';

const DIRECTION_TEXT = {
  up: 'The slope is positive: the curve goes up here.',
  down: 'The slope is negative: the curve goes down here.',
  flat: 'The slope is zero: the curve is flat here.',
};

/** Slide a point along a curve and see its slope, as a line through two points that move together. */
export function SlopePlayground() {
  const id = useId();
  const [state, dispatch] = useReducer(reduceSlope, SLOPE_INITIAL);
  const shown = useMemo(() => slopeView(state), [state]);

  const curve: PlotPath[] = [{ id: 'curve', points: shown.curve, series: 5, label: 'The curve' }];
  const lines: PlotLine[] = [
    { id: 'tangent', ...shown.tangentLine, style: 'best', label: 'Line that touches the curve at the point (its slope is the derivative)' },
    { id: 'secant', ...shown.secantLine, style: 'model', label: 'Line through the two points' },
  ];
  const points: PlotPoint[] = [shown.point];
  if (shown.isSecondVisible) points.push({ ...shown.second, series: 1, shape: 'diamond' });
  const rise = shown.second.y - shown.point.y;

  return (
    <PlaygroundFrame title="The slope of a curve at one point" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-curve`}>Curve</label>
          <select id={`${id}-curve`} value={state.curve} onChange={(event) => dispatch({ type: 'setCurve', curve: event.target.value as CurveId })}>
            {Object.entries(CURVES).map(([curveId, item]) => (
              <option key={curveId} value={curveId}>
                {item.label}
              </option>
            ))}
          </select>
        </span>
      </div>

      <Plot2D
        xDomain={X_RANGE}
        yDomain={shown.yDomain}
        xLabel="x"
        yLabel="y"
        ariaLabel="A curve with a chosen point, a second point, the line through both, and the line that touches the curve at the chosen point"
        paths={curve}
        lines={lines}
        points={points}
        movable={[0]}
        hint="Drag the round point left and right. The diamond is the second point. With a keyboard: use the arrow keys on the round point, or the sliders."
        onMovePoint={(_, p) => dispatch({ type: 'setX', x: p.x })}
      />

      <p className="playground-readout" role="status">
        Slope between the two points = rise ÷ run = {plainNumber(rise, 3)} ÷ {short(state.gap)} = {short(shown.secantSlope)}
        {!shown.isSecondVisible && ' (The second point is outside the graph.)'}
        <br />
        Slope of the curve at the point (the derivative) = {short(shown.trueSlope)}
        <br />
        {DIRECTION_TEXT[shown.direction]}
      </p>

      <div className="playground-controls">
        <Slider
          id="x-slider"
          label="Position of the point (x)"
          value={state.x}
          min={X_RANGE[0]}
          max={X_RANGE[1]}
          step={0.05}
          defaultValue={SLOPE_INITIAL.x}
          format={(value) => value.toFixed(2)}
          onChange={(x) => dispatch({ type: 'setX', x })}
        />
        <Slider
          id="gap-slider"
          label="Distance to the second point"
          value={state.gap}
          min={GAP_RANGE[0]}
          max={GAP_RANGE[1]}
          step={0.01}
          defaultValue={SLOPE_INITIAL.gap}
          format={(value) => value.toFixed(2)}
          onChange={(gap) => dispatch({ type: 'setGap', gap })}
        />
      </div>
    </PlaygroundFrame>
  );
}

const MAP_COLUMNS = 140;
const MAP_ROWS = 90;
const GRID_3D = 41;

function linspace(from: number, to: number, count: number): number[] {
  return Array.from({ length: count }, (_, i) => from + ((to - from) * i) / (count - 1));
}

/** Move a point on a surface and see its gradient as an arrow; step downhill one step at a time. */
export function GradientPlayground() {
  const id = useId();
  const [state, dispatch] = useReducer(reduceGradient, GRADIENT_INITIAL);
  const shown = useMemo(() => gradientView(state), [state]);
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
          defaultValue={GRADIENT_INITIAL.stepSize}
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
