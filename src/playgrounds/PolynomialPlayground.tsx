import { useId, useMemo, useReducer, useState } from 'react';
import { CsvUpload, type CsvData } from '../components/plot/CsvUpload';
import { short } from '../components/plot/format';
import { Plot2D, type PlotLine, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { DATA, INITIAL, MAX_DEGREE, reduce, view } from './polynomialState';
import { parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const PROBE_STEPS = 140;

/** Points, a curve of a chosen degree, and the curve's answer for a new input. */
function PolynomialPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const [isCsvOpen, setIsCsvOpen] = useState(false);
  const [csvNotice, setCsvNotice] = useState('');
  const shown = useMemo(() => view(state), [state]);
  const { xDomain, yDomain } = shown;

  function pickData(value: string) {
    setCsvNotice('');
    setIsCsvOpen(value === 'csv');
    if (value !== 'csv') {
      const dataId = parseOptionKey(value, DATA);
      if (dataId) dispatch({ type: 'setData', dataId });
    }
  }

  function onCsvData(data: CsvData) {
    setCsvNotice(data.notice);
    dispatch({ type: 'setCsv', csv: { points: data.points, xName: data.xName, yName: data.yName } });
  }

  function onCsvClear() {
    setCsvNotice('');
    dispatch({ type: 'setCsv', csv: null });
  }

  function reset() {
    setIsCsvOpen(false);
    setCsvNotice('');
    dispatch({ type: 'reset' });
  }

  const dataCount = shown.points.length;
  const points: PlotPoint[] = [...shown.points];
  if (shown.prediction !== null) points.push({ x: state.probeX, y: shown.prediction, series: 3, shape: 'diamond' }); // the answer for the new input
  const lines: PlotLine[] = shown.line ? [{ id: 'line', ...shown.line, style: 'ghost', label: 'A straight line through the same points' }] : [];

  return (
    <PlaygroundFrame title="Fit a curve" onReset={reset} message={shown.message}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-data`}>Data</label>
          <select id={`${id}-data`} value={isCsvOpen ? 'csv' : state.dataId} onChange={(event) => pickData(event.target.value)}>
            {Object.entries(DATA).map(([key, data]) => (
              <option key={key} value={key}>
                {data.label}
              </option>
            ))}
            <option value="csv">My own file (CSV)</option>
          </select>
        </span>
      </div>
      {isCsvOpen && <CsvUpload onData={onCsvData} onClear={onCsvClear} />}
      {csvNotice && <p className="playground-note">{csvNotice}</p>}

      <Plot2D
        xDomain={xDomain}
        yDomain={yDomain}
        xLabel={shown.xLabel}
        yLabel={shown.yLabel}
        ariaLabel={`Data points with a fitted curve of degree ${shown.usedDegree}`}
        points={points}
        lines={lines}
        paths={shown.curve.length > 0 ? [{ id: 'curve', points: shown.curve, series: 1, label: `The fitted curve of degree ${shown.usedDegree}` }] : []}
        movable={Array.from({ length: dataCount }, (_, index) => index)}
        hint="Click on the graph to add a point. Drag a point to move it. The pink diamond is the curve's answer for the new input."
        onAddPoint={(p) => dispatch({ type: 'addPoint', p })}
        onMovePoint={(index, p) => dispatch({ type: 'movePoint', index, p })}
      />
      <p className="playground-readout" role="status">
        {shown.loss === null ? (
          'No curve yet.'
        ) : (
          <>
            {shown.formula ?? `A curve of degree ${shown.usedDegree} has ${shown.usedDegree + 1} numbers to learn. The formula is too long to show.`}
            <br />
            Loss of the curve: <strong>{short(shown.loss)}</strong>
            {shown.lineLoss !== null && shown.usedDegree > 1 && <> · loss of a straight line: {short(shown.lineLoss)}</>}
            <br />
            For the new input {short(state.probeX)}, the curve predicts <strong>{short(shown.prediction ?? NaN)}</strong>.
            {shown.isOutsideData && ' This input lies outside the data, so the answer is only a guess.'}
          </>
        )}
      </p>

      <div className="playground-controls">
        <Slider
          id="degree-slider"
          label="Degree of the curve"
          value={state.degree}
          min={1}
          max={MAX_DEGREE}
          step={1}
          defaultValue={INITIAL.degree}
          onChange={(degree) => dispatch({ type: 'setDegree', degree })}
        />
        <Slider
          id="input-slider"
          label={`New input (${shown.xLabel})`}
          value={state.probeX}
          min={xDomain[0]}
          max={xDomain[1]}
          step={(xDomain[1] - xDomain[0]) / PROBE_STEPS}
          defaultValue={(xDomain[0] + xDomain[1]) / 2}
          format={short}
          onChange={(x) => dispatch({ type: 'setProbe', x })}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const PolynomialPlayground = withPlaygroundBoundary(PolynomialPlaygroundView);
