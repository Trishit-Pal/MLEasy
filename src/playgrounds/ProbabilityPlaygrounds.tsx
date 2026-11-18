import { useId, useMemo, useReducer } from 'react';
import { short } from '../components/plot/format';
import { Plot2D, type PlotLine, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import {
  BELL_INITIAL,
  BELL_X,
  CHANCE_INITIAL,
  MAX_THROWS,
  MEAN_RANGE,
  SD_RANGE,
  bellView,
  chanceView,
  reduceBell,
  reduceChance,
  type ChanceKind,
} from './probabilityState';

const percent = (share: number) => `${(share * 100).toFixed(1)}%`;

/** Throw a coin or a die many times and watch the share settle near the true chance. */
export function ChancePlayground() {
  const id = useId();
  const [state, dispatch] = useReducer(reduceChance, CHANCE_INITIAL);
  const shown = useMemo(() => chanceView(state), [state]);

  const share: PlotPath[] = [{ id: 'share', points: shown.running, series: 0, label: `Share of throws that gave ${shown.targetName}, so far` }];
  const truth: PlotLine[] = [{ id: 'truth', w: 0, b: shown.truth, style: 'best', label: `The true chance of ${shown.targetName}: ${short(shown.truth)}` }];

  return (
    <PlaygroundFrame title="Throw it many times" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-kind`}>Throw</label>
          <select id={`${id}-kind`} value={state.kind} onChange={(event) => dispatch({ type: 'setKind', kind: event.target.value as ChanceKind })}>
            <option value="coin">a coin (watch for heads)</option>
            <option value="die">a die (watch for a six)</option>
          </select>
        </span>
        <button type="button" onClick={() => dispatch({ type: 'again' })}>
          Throw again
        </button>
      </div>

      <div className="plot-medium">
        <Plot2D
          xDomain={[0, Math.max(2, state.throws)]}
          yDomain={[0, 1]}
          xLabel="number of throws"
          yLabel={`share that gave ${shown.targetName}`}
          ariaLabel={`How the share of throws that gave ${shown.targetName} changes as more throws are made`}
          paths={share}
          lines={truth}
        />
      </div>

      <p className="playground-readout" role="status">
        {shown.hits} of {state.throws} throws gave {shown.targetName}. Share = {short(shown.shareNow)}. True chance = {short(shown.truth)}.
      </p>

      <div className="table-scroll">
        <table className="optimizer-table">
          <thead>
            <tr>
              <th scope="col">Outcome</th>
              {shown.counts.map((item) => (
                <th key={item.label} scope="col">
                  {item.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Times it came up</th>
              {shown.counts.map((item) => (
                <td key={item.label}>{item.count}</td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>

      <div className="playground-controls">
        <Slider
          id="throws-slider"
          label="Number of throws"
          value={state.throws}
          min={10}
          max={MAX_THROWS}
          step={10}
          defaultValue={CHANCE_INITIAL.throws}
          onChange={(throws) => dispatch({ type: 'setThrows', throws })}
        />
      </div>
    </PlaygroundFrame>
  );
}

/** Change the mean and the spread of a bell curve, and measure the chance of landing between two bounds. */
export function BellPlayground() {
  const [state, dispatch] = useReducer(reduceBell, BELL_INITIAL);
  const shown = useMemo(() => bellView(state), [state]);

  const peak = Math.max(...shown.curve.map((p) => p.y), ...shown.histogram.map((bar) => bar.height));
  const curve: PlotPath[] = [{ id: 'curve', points: shown.curve, series: 0, label: 'The bell curve' }];
  const bounds: PlotPoint[] = [
    { x: state.a, y: 0, series: 3, shape: 'diamond' },
    { x: state.b, y: 0, series: 3, shape: 'diamond' },
  ];
  const setSpreads = (count: number) => {
    dispatch({ type: 'setA', a: state.mean - count * state.sd });
    dispatch({ type: 'setB', b: state.mean + count * state.sd });
  };
  const inRange = shown.sampleShare === null ? null : Math.round(shown.sampleShare * state.samples);

  return (
    <PlaygroundFrame title="The bell curve" onReset={() => dispatch({ type: 'reset' })}>
      <Plot2D
        xDomain={BELL_X}
        yDomain={[0, Math.max(0.5, peak * 1.1)]}
        xLabel="value"
        yLabel="how common a value is"
        ariaLabel="A bell curve with a shaded area between two bounds"
        paths={curve}
        bars={[...shown.histogram, ...shown.area]}
        points={bounds}
        hint="The two diamonds are the bounds. Drag them left and right, or use the sliders. The shaded area is the chance of a value between them."
        onMovePoint={(index, p) => dispatch(index === 0 ? { type: 'setA', a: p.x } : { type: 'setB', b: p.x })}
      />

      <p className="playground-readout" role="status">
        Chance of a value between {short(shown.low)} and {short(shown.high)} = {percent(shown.probability)}
        {inRange !== null && (
          <>
            <br />
            {inRange} of the {state.samples} random values ({percent(shown.sampleShare ?? 0)}) fell between the bounds.
          </>
        )}
      </p>

      <div className="playground-row">
        <span>Set the bounds to the mean plus and minus:</span>
        <button type="button" onClick={() => setSpreads(1)}>
          1 spread
        </button>
        <button type="button" onClick={() => setSpreads(2)}>
          2 spreads
        </button>
        <button type="button" onClick={() => setSpreads(3)}>
          3 spreads
        </button>
      </div>

      <div className="playground-controls">
        <Slider
          id="mean-slider"
          label="Mean (the middle)"
          value={state.mean}
          min={MEAN_RANGE[0]}
          max={MEAN_RANGE[1]}
          step={0.1}
          defaultValue={BELL_INITIAL.mean}
          format={(value) => value.toFixed(1)}
          onChange={(mean) => dispatch({ type: 'setMean', mean })}
        />
        <Slider
          id="spread-slider"
          label="Spread (standard deviation)"
          value={state.sd}
          min={SD_RANGE[0]}
          max={SD_RANGE[1]}
          step={0.1}
          defaultValue={BELL_INITIAL.sd}
          format={(value) => value.toFixed(1)}
          onChange={(sd) => dispatch({ type: 'setSd', sd })}
        />
        <Slider
          id="low-slider"
          label="First bound"
          value={state.a}
          min={BELL_X[0]}
          max={BELL_X[1]}
          step={0.1}
          defaultValue={BELL_INITIAL.a}
          format={(value) => value.toFixed(1)}
          onChange={(a) => dispatch({ type: 'setA', a })}
        />
        <Slider
          id="high-slider"
          label="Second bound"
          value={state.b}
          min={BELL_X[0]}
          max={BELL_X[1]}
          step={0.1}
          defaultValue={BELL_INITIAL.b}
          format={(value) => value.toFixed(1)}
          onChange={(b) => dispatch({ type: 'setB', b })}
        />
        <Slider
          id="samples-slider"
          label="Random values drawn from the curve"
          value={state.samples}
          min={0}
          max={2000}
          step={100}
          defaultValue={BELL_INITIAL.samples}
          onChange={(samples) => dispatch({ type: 'setSamples', samples })}
          hint="The pale bars show how many of these values landed in each half-unit."
        />
      </div>
      {state.samples > 0 && (
        <div className="playground-row">
          <button type="button" onClick={() => dispatch({ type: 'newSamples' })}>
            Draw new random values
          </button>
        </div>
      )}
    </PlaygroundFrame>
  );
}
