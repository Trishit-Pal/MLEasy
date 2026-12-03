import { useId, useMemo, useReducer } from 'react';
import { plainNumber, short } from '../components/plot/format';
import { Plot2D, type PlotLine, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { CURVES, GAP_RANGE, INITIAL, X_RANGE, reduce, view } from './slopeState';
import { parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DIRECTION_TEXT = {
  up: 'The slope is positive: the curve goes up here.',
  down: 'The slope is negative: the curve goes down here.',
  flat: 'The slope is zero: the curve is flat here.',
};

/** Slide a point along a curve and see its slope, as a line through two points that move together. */
function SlopePlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);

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
          <select id={`${id}-curve`} value={state.curve} onChange={(event) => { const curve = parseOptionKey(event.target.value, CURVES); if (curve) dispatch({ type: 'setCurve', curve }); }}>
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
          defaultValue={INITIAL.x}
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
          defaultValue={INITIAL.gap}
          format={(value) => value.toFixed(2)}
          onChange={(gap) => dispatch({ type: 'setGap', gap })}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const SlopePlayground = withPlaygroundBoundary(SlopePlaygroundView);
