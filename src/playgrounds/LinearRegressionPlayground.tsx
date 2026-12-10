import { useId, useMemo, useReducer, useState } from 'react';
import { CsvUpload, type CsvData } from '../components/plot/CsvUpload';
import { short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D, type PlotLine } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { DEFAULTS, INITIAL, computeFit, reduce, view } from './linearRegressionState';
import { parseOption } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const SOURCE_OPTIONS = [
  { value: 'hours-score', label: 'Study hours and exam score (same data as the code)' },
  { value: 'line', label: 'Made-up: straight line' },
  { value: 'outlier', label: 'Made-up: one outlier' },
  { value: 'curve', label: 'Made-up: curved' },
  { value: 'no-pattern', label: 'Made-up: no pattern' },
  { value: 'csv', label: 'Your own CSV file' },
];
const ONLY_MADE_UP_HINT = 'Pick a made-up dataset to use this.';

function LinearRegressionPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const [isCsvOpen, setIsCsvOpen] = useState(false);

  // Training only runs again when the data or a training setting changes, not on every playback frame.
  const fit = useMemo(
    () => computeFit(state),
    [state.basePoints, state.addedPoints, state.learningRate, state.steps, state.scaleInputs],
  );
  const shown = useMemo(() => view(state, fit), [state, fit]);

  const isMadeUp = !isCsvOpen && state.source.kind === 'generated';
  const sourceValue = isCsvOpen ? 'csv' : state.source.kind === 'generated' ? state.source.id : 'hours-score';

  function pickSource(value: string) {
    setIsCsvOpen(value === 'csv');
    if (value === 'csv') return; // the graph keeps its data until a file is chosen
    if (value === 'hours-score') {
      dispatch({ type: 'pickSource', source: { kind: 'hours-score' } });
      return;
    }
    const id = parseOption(value, ['line', 'outlier', 'curve', 'no-pattern'] as const);
    if (id) dispatch({ type: 'pickSource', source: { kind: 'generated', id } });
  }

  function onCsvData(data: CsvData) {
    dispatch({
      type: 'pickSource',
      source: { kind: 'csv', xName: data.xName, yName: data.yName, notice: data.notice },
      csvPoints: data.points,
    });
  }

  function onCsvClear() {
    if (state.source.kind === 'csv') {
      setIsCsvOpen(false);
      dispatch({ type: 'pickSource', source: { kind: 'hours-score' } });
    }
  }

  function reset() {
    setIsCsvOpen(false);
    dispatch({ type: 'reset' });
  }

  const lines: PlotLine[] = [];
  if (shown.best && state.showBest) lines.push({ id: 'best', ...shown.best, style: 'best', label: 'Best possible line' });
  if (shown.current) lines.push({ id: 'model', ...shown.current, style: 'model', label: 'Line at this step' });

  const readout = (step: number) =>
    shown.current && shown.loss !== null
      ? `Step ${step} of ${shown.lastStep} · slope w = ${short(shown.current.w)} · intercept b = ${short(shown.current.b)} · loss = ${short(shown.loss)}`
      : 'No line yet';

  return (
    <PlaygroundFrame title="Fit a line to the points" onReset={reset} message={shown.message}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-data`}>Data</label>
          <select id={`${id}-data`} value={sourceValue} onChange={(event) => pickSource(event.target.value)}>
            {SOURCE_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </span>
        {isMadeUp && (
          <button type="button" onClick={() => dispatch({ type: 'newRandomData' })}>
            New random data
          </button>
        )}
      </div>
      {isCsvOpen && <CsvUpload onData={onCsvData} onClear={onCsvClear} />}

      <Plot2D
        xDomain={state.xDomain}
        yDomain={state.yDomain}
        xLabel={state.xLabel}
        yLabel={state.yLabel}
        ariaLabel={`Graph of ${state.yLabel} against ${state.xLabel}, with the fitted line`}
        points={shown.points}
        lines={lines}
        showErrorsFor={state.showErrors ? 'model' : undefined}
        onAddPoint={(p) => dispatch({ type: 'addPoint', p })}
        onMovePoint={(index, p) => dispatch({ type: 'movePoint', index, p })}
      />

      <Playback
        length={shown.lastStep + 1}
        index={shown.stepIndex}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={readout}
      />

      <div className="playground-controls">
        <Slider
          id="lr-slider"
          label="Learning rate"
          value={state.learningRate}
          min={0.001}
          max={0.15}
          step={0.001}
          defaultValue={DEFAULTS.learningRate}
          format={(v) => v.toFixed(3)}
          onChange={(v) => dispatch({ type: 'setLearningRate', v })}
        />
        <Slider
          id="steps-slider"
          label="Number of steps"
          value={state.steps}
          min={1}
          max={500}
          step={1}
          defaultValue={DEFAULTS.steps}
          onChange={(v) => dispatch({ type: 'setSteps', v })}
        />
        <Slider
          id="n-slider"
          label="Number of points"
          value={state.n}
          min={5}
          max={100}
          step={1}
          defaultValue={DEFAULTS.n}
          onChange={(n) => dispatch({ type: 'setN', n })}
          disabled={!isMadeUp}
          hint={isMadeUp ? undefined : ONLY_MADE_UP_HINT}
        />
        <Slider
          id="noise-slider"
          label="Noise (how scattered the points are)"
          value={state.noise}
          min={0}
          max={15}
          step={0.5}
          defaultValue={DEFAULTS.noise}
          onChange={(noise) => dispatch({ type: 'setNoise', noise })}
          disabled={!isMadeUp}
          hint={isMadeUp ? undefined : ONLY_MADE_UP_HINT}
        />
      </div>

      <div className="playground-row">
        <label>
          <input type="checkbox" checked={state.showErrors} onChange={() => dispatch({ type: 'toggle', key: 'showErrors' })} />
          Show the errors
        </label>
        <label>
          <input type="checkbox" checked={state.showBest} onChange={() => dispatch({ type: 'toggle', key: 'showBest' })} />
          Show the best possible line
        </label>
        <label>
          <input type="checkbox" checked={state.scaleInputs} onChange={() => dispatch({ type: 'toggle', key: 'scaleInputs' })} />
          Scale the inputs
        </label>
      </div>

      <h4>The loss in 3D</h4>
      <p className="playground-note">
        Every spot on the floor is one possible line: a slope w and an intercept b. The height is the loss of that line.
        The orange path shows the steps taken so far. Drag the graph to turn it.
      </p>
      {shown.surface ? (
        <Surface3D
          x={shown.surface.w}
          y={shown.surface.b}
          z={shown.surface.z}
          path={shown.surface.path}
          marker={shown.surface.marker ?? undefined}
          xLabel="slope w"
          yLabel="intercept b"
          zLabel="loss"
          ariaLabel="3D graph of the loss for every slope and intercept, with the path of gradient descent"
          fallbackSrc="/fallback/linear-regression-loss.png"
          fallbackAlt="A bowl-shaped surface. An orange path runs from the rim down to the lowest point."
        />
      ) : (
        <p className="playground-note">The 3D graph appears when there is a line to fit.</p>
      )}
      {shown.spaceNote && <p className="playground-note">{shown.spaceNote}</p>}
    </PlaygroundFrame>
  );
}

export const LinearRegressionPlayground = withPlaygroundBoundary(LinearRegressionPlaygroundView);
