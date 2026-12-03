import { useId, useMemo, useReducer } from 'react';
import { short } from '../components/plot/format';
import { Plot2D, type PlotArrow, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import type { Vec2 } from '../ml/surfaces';
import { AXIS, INITIAL, PRESETS, SHAPE, reduce, view, type PresetId } from './vectorState';
import { parseOption, parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const ORIGIN: Vec2 = { x: 0, y: 0 };
const pair = (v: Vec2) => `(${short(v.x)}, ${short(v.y)})`;
const FACING_TEXT = {
  same: 'The dot product is positive: the two arrows point roughly the same way.',
  'right-angle': 'The dot product is zero: the two arrows are at a right angle.',
  opposite: 'The dot product is negative: the two arrows point roughly opposite ways.',
};
const CELL_NAMES = [
  ['top left', 'top right'],
  ['bottom left', 'bottom right'],
];

const sameMatrix = (a: readonly (readonly number[])[], b: readonly (readonly number[])[]) =>
  a[0][0] === b[0][0] && a[0][1] === b[0][1] && a[1][0] === b[1][0] && a[1][1] === b[1][1];

/** Drag two vectors, or move a shape with a 2 by 2 matrix. */
function VectorPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
  const isMatrix = state.mode === 'matrix';
  const presetNow = (Object.keys(PRESETS) as PresetId[]).find((key) => sameMatrix(PRESETS[key].matrix, state.matrix));

  let arrows: PlotArrow[];
  let paths: PlotPath[];
  let points: PlotPoint[] = [];
  if (isMatrix) {
    arrows = [
      { id: 'first', from: ORIGIN, to: shown.firstColumn, series: 1, label: 'where (1, 0) goes' },
      { id: 'second', from: ORIGIN, to: shown.secondColumn, series: 2, label: 'where (0, 1) goes' },
    ];
    paths = [
      { id: 'before', points: SHAPE, series: 5, label: 'The shape before', thin: true },
      { id: 'after', points: shown.transformed, series: 0, label: 'The shape after the matrix' },
    ];
  } else {
    arrows = [
      { id: 'sum', from: ORIGIN, to: shown.sum, series: 2, label: 'a + b' },
      { id: 'a', from: ORIGIN, to: state.a, series: 0, label: 'a' },
      { id: 'b', from: ORIGIN, to: state.b, series: 1, label: 'b' },
    ];
    // the two thin lines complete the parallelogram: walking along a and then along b ends at a + b
    paths = [
      { id: 'a-then-b', points: [state.a, shown.sum], series: 5, label: '', thin: true },
      { id: 'b-then-a', points: [state.b, shown.sum], series: 5, label: '', thin: true },
    ];
    points = [
      { ...state.a, series: 0 },
      { ...state.b, series: 1 },
    ];
  }

  return (
    <PlaygroundFrame title="Vectors and matrices you can move" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-mode`}>Show</label>
          <select id={`${id}-mode`} value={state.mode} onChange={(event) => { const mode = parseOption(event.target.value, ['vectors', 'matrix'] as const); if (mode) dispatch({ type: 'setMode', mode }); }}>
            <option value="vectors">Two vectors</option>
            <option value="matrix">A matrix that moves a shape</option>
          </select>
        </span>
        {isMatrix && (
          <span className="field">
            <label htmlFor={`${id}-preset`}>Matrix</label>
            <select id={`${id}-preset`} value={presetNow ?? 'custom'} onChange={(event) => { const preset = parseOptionKey(event.target.value, PRESETS); if (preset) dispatch({ type: 'setPreset', preset }); }}>
              {Object.entries(PRESETS).map(([key, preset]) => (
                <option key={key} value={key}>
                  {preset.label}
                </option>
              ))}
              {!presetNow && <option value="custom">Your own numbers</option>}
            </select>
          </span>
        )}
      </div>

      <div className="plot-square">
        <Plot2D
          xDomain={AXIS}
          yDomain={AXIS}
          xLabel="first number (x)"
          yLabel="second number (y)"
          ariaLabel={isMatrix ? 'A shape before and after it is moved by the matrix' : 'Two vectors drawn as arrows from the centre, and their sum'}
          lockAspect
          arrows={arrows}
          paths={paths}
          points={points}
          hint={isMatrix ? 'Pick a matrix, or change its four numbers with the sliders.' : 'Drag the tip of arrow a or arrow b. With a keyboard: press N or P to pick a tip, then the arrow keys to move it.'}
          onMovePoint={isMatrix ? undefined : (index, p) => dispatch({ type: index === 0 ? 'moveA' : 'moveB', p })}
        />
      </div>

      {isMatrix ? (
        <>
          <p className="playground-readout" role="status">
            Matrix = [ {short(state.matrix[0][0])} &nbsp; {short(state.matrix[0][1])} ]
            <br />
            &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[ {short(state.matrix[1][0])} &nbsp; {short(state.matrix[1][1])} ]
            <br />
            (1, 0) goes to {pair(shown.firstColumn)} · (0, 1) goes to {pair(shown.secondColumn)}
            <br />
            {shown.isFlat
              ? 'This matrix squashes the whole shape onto one line. The shape cannot be brought back.'
              : `Areas become ${short(Math.abs(shown.determinant))} times as big${shown.determinant < 0 ? ', and the shape is mirrored' : ''}.`}
          </p>
          <div className="playground-controls">
            {state.matrix.map((row, r) =>
              row.map((value, c) => (
                <Slider
                  key={`${r}${c}`}
                  id={`cell-${r}${c}-slider`}
                  label={`Number ${CELL_NAMES[r][c]}`}
                  value={value}
                  min={-2}
                  max={2}
                  step={0.1}
                  defaultValue={INITIAL.matrix[r][c]}
                  format={(v) => v.toFixed(1)}
                  onChange={(next) => dispatch({ type: 'setCell', row: r, column: c, value: next })}
                />
              )),
            )}
          </div>
        </>
      ) : (
        <p className="playground-readout" role="status">
          a = {pair(state.a)}, length {short(shown.lengthA)} · b = {pair(state.b)}, length {short(shown.lengthB)}
          <br />a + b = {pair(shown.sum)}
          <br />a · b = {short(state.a.x)} × {short(state.b.x)} + {short(state.a.y)} × {short(state.b.y)} = {short(shown.dot)}
          <br />
          {shown.angle === null ? 'One arrow has length 0, so there is no angle between them.' : `Angle between a and b = ${short(shown.angle)} degrees. `}
          {shown.angle !== null && FACING_TEXT[shown.facing]}
        </p>
      )}
    </PlaygroundFrame>
  );
}

export const VectorPlayground = withPlaygroundBoundary(VectorPlaygroundView);
