import { useMemo, useReducer } from 'react';
import { plural, short } from '../components/plot/format';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { BINS_RANGE, INITIAL, reduce, view } from './binsState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

/** The search for the best first question: every gap between two points (exact), or only the borders of a few bins. */
function BinsPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);

  return (
    <PlaygroundFrame title="Searching the best question with bins" onReset={() => dispatch({ type: 'reset' })}>
      <p className="playground-note">
        The first tree must choose its first question: "is x at most …?". The thin line shows the gain for every gap between two of the 30
        training points. The bars are the places that the search with bins really tries. The bright bar is the best of them.
      </p>
      <div className="plot-small">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={[0, shown.gainTop]}
          xLabel="place of the question (x at most …)"
          yLabel="gain"
          ariaLabel="The gain of the first question at every possible place, and bars at the places that the search with bins tries"
          bars={shown.bars}
          paths={[{ id: 'exact', points: shown.curve, series: 5, label: 'The gain at every gap between two points (the exact search)', thin: true }]}
        />
      </div>
      <p className="playground-readout" role="status">
        {plural(state.bins, 'bin', 'bins')}: {plural(shown.tried, 'place is', 'places are')} tried instead of {shown.exactTried}.
        <br />
        Best place found: x ≤ {short(shown.best.threshold)} (gain {short(shown.best.gain)})
        <br />
        The exact search finds: x ≤ {short(shown.exactBest.threshold)} (gain {short(shown.exactBest.gain)})
      </p>
      <div className="playground-controls">
        <Slider
          id="bins-slider"
          label="Number of bins"
          value={state.bins}
          min={BINS_RANGE[0]}
          max={BINS_RANGE[1]}
          step={1}
          defaultValue={INITIAL.bins}
          onChange={(bins) => dispatch({ type: 'setBins', bins })}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const BinsPlayground = withPlaygroundBoundary(BinsPlaygroundView);
