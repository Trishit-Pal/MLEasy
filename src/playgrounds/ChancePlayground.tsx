import { useId, useMemo, useReducer } from 'react';
import { short } from '../components/plot/format';
import { Plot2D, type PlotLine, type PlotPath } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { INITIAL, MAX_THROWS, reduce, view } from './chanceState';
import { parseOption } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

/** Throw a coin or a die many times and watch the share settle near the true chance. */
function ChancePlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);

  const share: PlotPath[] = [{ id: 'share', points: shown.running, series: 0, label: `Share of throws that gave ${shown.targetName}, so far` }];
  const truth: PlotLine[] = [{ id: 'truth', w: 0, b: shown.truth, style: 'best', label: `The true chance of ${shown.targetName}: ${short(shown.truth)}` }];

  return (
    <PlaygroundFrame title="Throw it many times" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-kind`}>Throw</label>
          <select id={`${id}-kind`} value={state.kind} onChange={(event) => { const kind = parseOption(event.target.value, ['coin', 'die'] as const); if (kind) dispatch({ type: 'setKind', kind }); }}>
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
          defaultValue={INITIAL.throws}
          onChange={(throws) => dispatch({ type: 'setThrows', throws })}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const ChancePlayground = withPlaygroundBoundary(ChancePlaygroundView);
