import { useId, useMemo, useReducer, useState } from 'react';
import { CsvUpload, type CsvData } from '../components/plot/CsvUpload';
import { short } from '../components/plot/format';
import { Plot2D, type PlotLine, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { DATA, INITIAL, MAX_DEGREE, featureSpace, reduce, view, type DataId } from './polynomialState';

const PROBE_STEPS = 140;

/** Points, a curve of a chosen degree, and the curve's answer for a new input. */
export function PolynomialPlayground() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const [isCsvOpen, setIsCsvOpen] = useState(false);
  const [csvNotice, setCsvNotice] = useState('');
  const shown = useMemo(() => view(state), [state]);
  const { xDomain, yDomain } = shown;

  function pickData(value: string) {
    setCsvNotice('');
    setIsCsvOpen(value === 'csv');
    if (value !== 'csv') dispatch({ type: 'setData', dataId: value as DataId });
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
      <ul className="plot-legend">
        <li className="series-1">
          <svg width="14" height="14" aria-hidden="true">
            <rect className="legend-mark" x="2" y="2" width="10" height="10" />
          </svg>
          the curve (degree {shown.usedDegree})
        </li>
        {shown.line && <li>thin grey line: a straight line through the same points, for comparison</li>}
      </ul>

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

/** The stopping-distance data in 3D: speed and speed² on the floor, the distance as the height. */
export function FeatureSpacePlayground() {
  const id = useId();
  const [degree, setDegree] = useState<1 | 2>(2);
  const space = useMemo(() => featureSpace(degree), [degree]);

  return (
    <PlaygroundFrame title="The curve is a flat plane" onReset={() => setDegree(2)}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-model`}>Model</label>
          <select id={`${id}-model`} value={degree} onChange={(event) => setDegree(event.target.value === '1' ? 1 : 2)}>
            <option value={2}>Degree 2: uses speed and speed²</option>
            <option value={1}>Degree 1: uses speed only</option>
          </select>
        </span>
      </div>
      <p className="playground-note">
        Every dot is one car. The floor has two inputs: the speed, and the speed multiplied by itself. The height is the distance to stop. The
        coloured sheet is the model. The orange line is the curve from the graph above. Drag to turn the picture.
      </p>
      <Surface3D
        x={space.x}
        y={space.y}
        z={space.z}
        xLabel="speed"
        yLabel="speed²"
        zLabel="distance"
        ariaLabel="The stopping-distance data drawn with speed and speed squared as two inputs, and the model as a flat plane"
        points={space.points}
        path={degree === 2 ? space.curve : undefined}
        fallbackSrc="/fallback/polynomial-plane.png"
        fallbackAlt="Dots that rise along a curved path on the floor, with a flat tilted plane passing through them"
      />
    </PlaygroundFrame>
  );
}
