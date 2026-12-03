import { useId, useMemo, useReducer } from 'react';
import { BackpropDiagram } from '../components/plot/BackpropDiagram';
import { NO_VALUE, orDash, short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { useResetKey } from '../components/plot/useResetKey';
import { INITIAL, INPUT_RANGE, LEARNING_RATE_RANGE, NUDGE, PARAM_NAMES, PARAM_RANGE, STAGES, reduce, view, type Hidden } from './backpropState';
import { parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const ACTIVATION_LABELS: Record<Hidden, string> = { relu: 'ReLU', sigmoid: 'Sigmoid', tanh: 'Tanh' };
const STAGE_TEXT = [
  'The example goes through the network from left to right. Every neuron calculates its sum z and its output a.',
  'The chance at the output is compared with the right answer.',
  'The error goes back from right to left. Every neuron gets an error signal δ, and every weight gets its gradient.',
  'Every number moves a small step against its gradient.',
];
const six = (value: number) => orDash(value, (v) => v.toFixed(6));

/** One training step of a small network in four stages, with every number on the screen. */
function BackpropPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  const shown = useMemo(() => view(state), [state]);
  const [hidden1, hidden2, output] = shown.neurons;

  return (
    <PlaygroundFrame title="One training step, number by number" onReset={reset} message={null}>
      <Playback
        key={`playback-${resets}`}
        length={STAGES.length}
        index={shown.stage}
        onIndex={(stage) => dispatch({ type: 'setStage', stage })}
        stepLabel={(stage) => `${STAGES[stage]} · ${STAGE_TEXT[stage]}`}
      />

      <BackpropDiagram
        x={state.x}
        params={state.params}
        hidden={[hidden1, hidden2]}
        output={output}
        showBackward={shown.visible.backward}
        ariaLabel="The network as a picture: two inputs, two hidden neurons and one output neuron. The weights stand on the lines. Each box shows the sum, the output and, from the backward pass on, the error signal of its neuron."
      />

      <p className="playground-readout" role="status">
        {shown.calc.map((line, i) => (
          <span key={i}>
            {line}
            <br />
          </span>
        ))}
        {shown.visible.loss && shown.stage !== 1 && <>Loss = {short(shown.loss)}</>}
      </p>
      {shown.notes.map((note) => (
        <p className="playground-note" key={note}>
          {note}
        </p>
      ))}

      {shown.stage === 3 && (
        <div className="playground-row">
          <button type="button" onClick={() => dispatch({ type: 'takeStep' })}>
            Take this step
          </button>
          <span className="playground-note">The new numbers replace the old ones, and the forward pass starts again. Steps taken: {shown.stepsTaken}</span>
        </div>
      )}
      {shown.stage !== 3 && shown.stepsTaken > 0 && <p className="playground-note">Steps taken: {shown.stepsTaken}</p>}

      <h4>The nine numbers that the network learns</h4>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Name</th>
              <th scope="col">What it is</th>
              <th scope="col">Value</th>
              <th scope="col">Gradient</th>
              <th scope="col">New value</th>
            </tr>
          </thead>
          <tbody>
            {shown.params.map((param) => (
              <tr key={param.name}>
                <th scope="row">{param.name}</th>
                <td>{param.what}</td>
                <td>{short(param.value)}</td>
                <td>{shown.visible.backward ? short(param.gradient) : NO_VALUE}</td>
                <td>{shown.visible.update ? short(param.updated) : NO_VALUE}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {shown.stepsTaken > 0 && (
        <>
          <h4>The loss after every step that you took</h4>
          <div className="plot-small">
            <Plot2D
              xDomain={[shown.lossHistory[0].x, Math.max(shown.lossHistory[0].x + 1, shown.stepsTaken)]}
              yDomain={[0, Math.max(0.1, ...shown.lossHistory.map((p) => p.y)) * 1.1]}
              xLabel="steps taken"
              yLabel="loss"
              ariaLabel="The loss of the one training example after every step that was taken"
              paths={[{ id: 'loss', points: shown.lossHistory, series: 0, label: 'Loss for this one example', headIndex: shown.lossHistory.length - 1 }]}
            />
          </div>
        </>
      )}

      <h4>Check one gradient with a small nudge</h4>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-check`}>Number to nudge</label>
          <select id={`${id}-check`} value={state.checkIndex} onChange={(event) => dispatch({ type: 'setCheck', index: Number(event.target.value) })}>
            {PARAM_NAMES.map((param, index) => (
              <option key={param.name} value={index}>
                {param.name} ({param.what})
              </option>
            ))}
          </select>
        </span>
      </div>
      <p className="playground-readout" role="status">
        Loss with {shown.check.name} a little bigger (+{NUDGE}): {six(shown.check.lossUp)}
        <br />
        Loss with {shown.check.name} a little smaller (−{NUDGE}): {six(shown.check.lossDown)}
        <br />
        Slope by nudging = difference ÷ {2 * NUDGE} = <strong>{short(shown.check.slope)}</strong>
        <br />
        Gradient from the backward pass = <strong>{short(shown.check.gradient)}</strong> · {shown.check.agrees ? 'The two agree.' : 'The two do not agree.'}
      </p>
      {shown.check.note && <p className="playground-note">{shown.check.note}</p>}

      <h4>Change the example and the numbers</h4>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-answer`}>Right answer</label>
          <select id={`${id}-answer`} value={state.label} onChange={(event) => dispatch({ type: 'setLabel', label: event.target.value === '1' ? 1 : 0 })}>
            <option value="1">1</option>
            <option value="0">0</option>
          </select>
        </span>
        <span className="field">
          <label htmlFor={`${id}-activation`}>Activation function of the hidden neurons</label>
          <select id={`${id}-activation`} value={state.activation} onChange={(event) => { const activation = parseOptionKey(event.target.value, ACTIVATION_LABELS); if (activation) dispatch({ type: 'setActivation', activation }); }}>
            {(Object.keys(ACTIVATION_LABELS) as Hidden[]).map((choice) => (
              <option key={choice} value={choice}>
                {ACTIVATION_LABELS[choice]}
              </option>
            ))}
          </select>
        </span>
      </div>
      <div className="playground-controls">
        <Slider
          id="backprop-rate-slider"
          label="Learning rate"
          value={state.learningRate}
          min={LEARNING_RATE_RANGE[0]}
          max={LEARNING_RATE_RANGE[1]}
          step={0.01}
          defaultValue={INITIAL.learningRate}
          format={short}
          onChange={(learningRate) => dispatch({ type: 'setLearningRate', learningRate })}
        />
        {[0, 1].map((index) => (
          <Slider
            key={`input-${index}`}
            id={`backprop-input-${index + 1}-slider`}
            label={`Input x${index === 0 ? '₁' : '₂'}`}
            value={state.x[index]}
            min={INPUT_RANGE[0]}
            max={INPUT_RANGE[1]}
            step={0.1}
            defaultValue={INITIAL.x[index]}
            format={short}
            onChange={(value) => dispatch({ type: 'setInput', index, value })}
          />
        ))}
        {PARAM_NAMES.map((param, index) => (
          <Slider
            key={param.name}
            id={`backprop-param-${index}-slider`}
            label={`${param.name}: ${param.what}`}
            value={state.params[index]}
            min={PARAM_RANGE[0]}
            max={PARAM_RANGE[1]}
            step={0.1}
            defaultValue={INITIAL.params[index]}
            format={short}
            onChange={(value) => dispatch({ type: 'setParam', index, value })}
          />
        ))}
      </div>
    </PlaygroundFrame>
  );
}

export const BackpropPlayground = withPlaygroundBoundary(BackpropPlaygroundView);
