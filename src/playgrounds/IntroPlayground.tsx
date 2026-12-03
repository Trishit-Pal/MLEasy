import { useId, useMemo, useReducer } from 'react';
import { short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D, type PlotLine, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { INITIAL, X_DOMAIN, Y_DOMAIN, reduce, view, type Mode } from './introState';
import { parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const GROUP_NAMES = ['group A (blue circles)', 'group B (orange squares)'];
const MODE_TEXT: Record<Mode, { label: string; note: string }> = {
  number: {
    label: 'Predict a number (regression)',
    note: 'Every dot is one example: an input x and its answer y. The model learns a line from the dots. Then it can give an answer for an input it has never seen.',
  },
  group: {
    label: 'Choose a group (classification)',
    note: 'Every example belongs to group A or to group B. The model learns where each group lives. The pale colours show which group it would choose for a point anywhere on the graph.',
  },
  clusters: {
    label: 'Find groups (clustering)',
    note: 'These examples have no answers at all. The model looks for groups by itself. The colours are the groups it has found.',
  },
};

/** One graph, three kinds of machine learning. */
function IntroPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
  const { mode } = state;

  const points: PlotPoint[] = [...shown.points];
  const lines: PlotLine[] = [];
  let movable: number[] = [];

  if (mode === 'number' && shown.line && shown.prediction !== null) {
    lines.push({ id: 'model', ...shown.line, style: 'model', label: 'The line the model learned from the dots' });
    points.push({ x: state.probe.x, y: shown.prediction, series: 3, shape: 'diamond' }); // the answer for the new input
  }
  if (mode === 'group') {
    shown.means.forEach((mean, group) => points.push({ ...mean, series: group, shape: 'cross' }));
    movable = [points.length];
    points.push({ ...state.probe, series: 3, shape: 'diamond' }); // the test point, which can be dragged
  }
  if (mode === 'clusters') shown.centres.forEach((centre, group) => points.push({ ...centre, series: group, shape: 'cross' }));

  const hints: Record<Mode, string> = {
    number: 'Click on the graph to add an example. The pink diamond is the model\'s answer for the new input.',
    group: 'Drag the pink diamond: it is a new point to be sorted. Click on the graph to add an example. The crosses are the centres of the two groups.',
    clusters: 'Click on the graph to add a point. The crosses are the centres of the groups that the model has found.',
  };

  return (
    <PlaygroundFrame title="Three kinds of learning" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-mode`}>Task</label>
          <select id={`${id}-mode`} value={mode} onChange={(event) => { const next = parseOptionKey(event.target.value, MODE_TEXT); if (next) dispatch({ type: 'setMode', mode: next }); }}>
            {Object.entries(MODE_TEXT).map(([key, text]) => (
              <option key={key} value={key}>
                {text.label}
              </option>
            ))}
          </select>
        </span>
        {mode === 'group' && (
          <span className="field">
            <label htmlFor={`${id}-add`}>A click adds a point to</label>
            <select id={`${id}-add`} value={state.addGroup} onChange={(event) => dispatch({ type: 'setAddGroup', group: Number(event.target.value) })}>
              <option value={0}>{GROUP_NAMES[0]}</option>
              <option value={1}>{GROUP_NAMES[1]}</option>
            </select>
          </span>
        )}
      </div>
      <p className="playground-note">{MODE_TEXT[mode].note}</p>

      <div className="plot-square">
        <Plot2D
          xDomain={X_DOMAIN}
          yDomain={Y_DOMAIN}
          xLabel={mode === 'number' ? 'x (the input)' : 'first input'}
          yLabel={mode === 'number' ? 'y (the answer)' : 'second input'}
          ariaLabel={`Examples for the task "${MODE_TEXT[mode].label}", with what the model has learned`}
          points={points}
          lines={lines}
          heatmap={shown.regions ?? undefined}
          movable={movable}
          hint={hints[mode]}
          onAddPoint={(p) => dispatch({ type: 'addPoint', p })}
          onMovePoint={mode === 'group' ? (_, p) => dispatch({ type: 'moveProbe', p }) : undefined}
        />
      </div>

      {mode === 'number' && (
        <>
          <p className="playground-readout" role="status">
            {shown.prediction === null
              ? 'The model needs at least two different examples.'
              : `For the new input x = ${short(state.probe.x)}, the model predicts y = ${short(shown.prediction)}.`}
          </p>
          <div className="playground-controls">
            <Slider
              id="input-slider"
              label="New input x"
              value={state.probe.x}
              min={X_DOMAIN[0]}
              max={X_DOMAIN[1]}
              step={0.1}
              defaultValue={INITIAL.probe.x}
              format={(value) => value.toFixed(1)}
              onChange={(x) => dispatch({ type: 'moveProbe', p: { x, y: state.probe.y } })}
            />
          </div>
        </>
      )}

      {mode === 'group' && (
        <p className="playground-readout" role="status">
          {shown.predictedGroup === null
            ? 'The model needs examples of both groups.'
            : `The new point at (${short(state.probe.x)}, ${short(state.probe.y)}) is closest to the centre of ${GROUP_NAMES[shown.predictedGroup]}. The model puts it in that group.`}
        </p>
      )}

      {mode === 'clusters' && (
        <>
          <Playback
            length={shown.lastStep + 1}
            index={shown.step}
            onIndex={(step) => dispatch({ type: 'setStep', step })}
            stepLabel={(step) => `Step ${step} of ${shown.lastStep}${step === shown.lastStep ? ' · the groups no longer change' : ''}`}
          />
          <div className="playground-controls">
            <Slider
              id="groups-slider"
              label="Number of groups to look for"
              value={state.k}
              min={2}
              max={4}
              step={1}
              defaultValue={INITIAL.k}
              onChange={(k) => dispatch({ type: 'setK', k })}
            />
          </div>
        </>
      )}
    </PlaygroundFrame>
  );
}

export const IntroPlayground = withPlaygroundBoundary(IntroPlaygroundView);
