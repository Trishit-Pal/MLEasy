import { useId, useMemo, useReducer, useState } from 'react';
import { paddedDomain } from '../components/plot/geometry';
import { Plot2D, type PlotBar } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { ARRAY_LENGTH, INITIAL, OPERATIONS, reduce, view } from './arrayState';
import { parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const BAR_WIDTH = 0.24;
const SERIES = { a: 0, b: 1, result: 2 };

/**
 * One whole number from -9 to 9. While the box has the focus it shows exactly what was typed, so that a minus sign
 * can be typed before its digit; the number that is really used appears when the box is left.
 */
function NumberBox(props: { id: string; label: string; value: number; onChange(value: number): void }) {
  const [typed, setTyped] = useState<string | null>(null);
  return (
    <input
      id={props.id}
      type="number"
      min={-9}
      max={9}
      step={1}
      value={typed ?? String(props.value)}
      aria-label={props.label}
      onChange={(event) => {
        setTyped(event.target.value); // the browser reports "" for an empty box and for a lone minus sign
        props.onChange(Number.isFinite(event.target.valueAsNumber) ? event.target.valueAsNumber : 0);
      }}
      onBlur={() => setTyped(null)}
    />
  );
}

function NumberRow(props: { name: 'a' | 'b'; values: number[]; isUsed: boolean; onChange(index: number, value: number): void }) {
  const id = useId();
  return (
    <div className={`array-row series-${SERIES[props.name]}${props.isUsed ? '' : ' is-unused'}`} role="group" aria-label={`The numbers of array ${props.name}`}>
      <span className="array-name">{props.name} =</span>
      {props.values.map((value, index) => (
        <NumberBox key={index} id={`${id}-${index}`} label={`${props.name}, position ${index}`} value={value} onChange={(next) => props.onChange(index, next)} />
      ))}
    </div>
  );
}

/** Two small arrays, one operation, and the NumPy code that does it. */
function ArrayPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);

  const bars: PlotBar[] = [];
  for (let i = 0; i < ARRAY_LENGTH; i++) {
    bars.push({ x: i - BAR_WIDTH, width: BAR_WIDTH, height: state.a[i], series: SERIES.a });
    if (shown.usesB) bars.push({ x: i, width: BAR_WIDTH, height: state.b[i], series: SERIES.b });
    if (shown.resultBars) bars.push({ x: i + BAR_WIDTH, width: BAR_WIDTH, height: shown.resultBars[i], series: SERIES.result });
  }
  const heights = bars.map((bar) => bar.height);

  return (
    <PlaygroundFrame title="Try NumPy operations" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-op`}>Operation</label>
          <select id={`${id}-op`} value={state.op} onChange={(event) => { const op = parseOptionKey(event.target.value, OPERATIONS); if (op) dispatch({ type: 'setOperation', op }); }}>
            {Object.entries(OPERATIONS).map(([key, operation]) => (
              <option key={key} value={key}>
                {operation.label}
              </option>
            ))}
          </select>
        </span>
        <button type="button" onClick={() => dispatch({ type: 'shuffle' })}>
          New numbers
        </button>
      </div>

      <NumberRow name="a" values={state.a} isUsed onChange={(index, value) => dispatch({ type: 'setValue', array: 'a', index, value })} />
      <NumberRow name="b" values={state.b} isUsed={shown.usesB} onChange={(index, value) => dispatch({ type: 'setValue', array: 'b', index, value })} />

      <p className="playground-readout" role="status">
        NumPy code: <strong>{shown.code}</strong>
        <br />
        Result: <strong style={{ whiteSpace: 'pre' }}>{shown.resultText}</strong>
        <br />
        {shown.explain}
      </p>

      <div className="plot-medium">
        <Plot2D
          xDomain={[-0.6, ARRAY_LENGTH - 0.4]}
          yDomain={paddedDomain([...heights, 0])}
          xLabel="position in the array (counting starts at 0)"
          yLabel="value"
          ariaLabel="The numbers of the arrays drawn as bars, one group of bars for each position"
          bars={bars}
        />
      </div>
      <ul className="plot-legend">
        <li className={`series-${SERIES.a}`}>
          <svg width="14" height="14" aria-hidden="true">
            <rect className="legend-mark" x="2" y="2" width="10" height="10" />
          </svg>
          a
        </li>
        {shown.usesB && (
          <li className={`series-${SERIES.b}`}>
            <svg width="14" height="14" aria-hidden="true">
              <rect className="legend-mark" x="2" y="2" width="10" height="10" />
            </svg>
            b
          </li>
        )}
        {shown.resultBars && (
          <li className={`series-${SERIES.result}`}>
            <svg width="14" height="14" aria-hidden="true">
              <rect className="legend-mark" x="2" y="2" width="10" height="10" />
            </svg>
            the result
          </li>
        )}
      </ul>
    </PlaygroundFrame>
  );
}

export const ArrayPlayground = withPlaygroundBoundary(ArrayPlaygroundView);
