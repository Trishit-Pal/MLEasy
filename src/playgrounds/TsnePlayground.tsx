import { useId, useMemo, useReducer } from 'react';
import { percentRoundedTo1, short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { INITIAL, MANY_DATASETS, PERPLEXITY_RANGE, computePca, computeRun, reduce, view, type ManyDatasetId } from './tsneState';
import { parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const LOOK_NAMES = ['blue circles', 'orange squares', 'green triangles', 'pink diamonds', 'yellow triangles that point down', 'grey stars'];

/** t-SNE forming a flat picture of data with many inputs, with the flat picture of PCA beside it. */
function TsnePlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // The run is only calculated again when the data, the perplexity or the start changes, not on every playback frame.
  const frames = useMemo(() => computeRun(state), [state.dataset, state.perplexity, state.seed]);
  const flat = useMemo(() => computePca(state), [state.dataset]);
  const shown = useMemo(() => view(state, frames, flat), [state, frames, flat]);

  return (
    <PlaygroundFrame title="A flat picture of data with many inputs" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-data`}>Data</label>
          <select id={`${id}-data`} value={state.dataset} onChange={(event) => { const dataset = parseOptionKey(event.target.value, MANY_DATASETS); if (dataset) dispatch({ type: 'setDataset', dataset }); }}>
            {(Object.keys(MANY_DATASETS) as ManyDatasetId[]).map((key) => (
              <option key={key} value={key}>
                {MANY_DATASETS[key].label}
              </option>
            ))}
          </select>
        </span>
      </div>
      <p className="playground-note">
        Every point is one row with {shown.inputs} inputs. The colours show the known groups ({shown.groupNames.map((name, i) => `${LOOK_NAMES[i]}: ${name}`).join(', ')}
        ). They are only drawn for you: the method never sees them.
      </p>

      <h4>The picture of t-SNE</h4>
      <div className="plot-square">
        <Plot2D
          xDomain={shown.domain}
          yDomain={shown.domain}
          xLabel="(the axes of this picture have no meaning)"
          yLabel=""
          ariaLabel="The flat picture that t-SNE makes: one point for every row, coloured by its known group"
          points={shown.points}
        />
      </div>

      <Playback
        length={shown.lastStep + 1}
        index={shown.step}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={() => `Iteration ${shown.iteration} of 500 · ${shown.stepText}`}
      />

      <p className="playground-readout" role="status">
        Neighbour score of this picture: <strong>{shown.trust.toFixed(2)}</strong> (1 = perfect, about 0.5 = random places) · cost: {short(shown.cost)}
        <br />
        Neighbour score of the PCA picture below: {shown.pcaTrust.toFixed(2)} (its two directions hold {percentRoundedTo1(shown.pcaShare)} of the spread)
      </p>

      <div className="playground-controls">
        <Slider
          id="perplexity-slider"
          label="Perplexity (about how many neighbours each point looks at)"
          value={state.perplexity}
          min={PERPLEXITY_RANGE[0]}
          max={PERPLEXITY_RANGE[1]}
          step={1}
          defaultValue={INITIAL.perplexity}
          onChange={(perplexity) => dispatch({ type: 'setPerplexity', perplexity })}
        />
      </div>
      <div className="playground-row">
        <button type="button" onClick={() => dispatch({ type: 'newStart' })}>
          New random start
        </button>
      </div>

      <h4>The picture of PCA, for the same rows</h4>
      <div className="plot-square">
        <Plot2D
          xDomain={shown.pcaDomain}
          yDomain={shown.pcaDomain}
          xLabel="place along the 1st direction of PCA"
          yLabel="place along the 2nd direction"
          ariaLabel="The flat picture that PCA makes of the same rows, coloured by the known groups"
          points={shown.pcaPoints}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const TsnePlayground = withPlaygroundBoundary(TsnePlaygroundView);
