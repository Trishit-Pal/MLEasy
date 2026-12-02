import { useMemo, useReducer } from 'react';
import { percentTo1, short } from '../components/plot/format';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { INITIAL, SCORE_RANGE, reduce, view } from './scoresState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const SCORE_NAMES = ['group A', 'group B', 'group C'];

/** Three scores, and the three chances that softmax makes from them. */
function ScoresPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
  const total = shown.powers.reduce((sum, value) => sum + value, 0);

  return (
    <PlaygroundFrame title="From scores to chances" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-controls">
        {state.scores.map((score, index) => (
          <Slider
            key={index}
            id={`score-slider-${index}`}
            label={`Score of ${SCORE_NAMES[index]}`}
            value={score}
            min={SCORE_RANGE[0]}
            max={SCORE_RANGE[1]}
            step={0.1}
            defaultValue={INITIAL.scores[index]}
            format={(value) => value.toFixed(1)}
            onChange={(value) => dispatch({ type: 'setScore', index, value })}
          />
        ))}
      </div>

      <div className="table-scroll">
        <table className="optimizer-table">
          <thead>
            <tr>
              <th scope="col">Group</th>
              <th scope="col">Score z</th>
              <th scope="col">e to the power of z</th>
              <th scope="col">Chance = that number ÷ {short(total)}</th>
            </tr>
          </thead>
          <tbody>
            {state.scores.map((score, index) => (
              <tr key={index} className={`series-${index}`}>
                <th scope="row">
                  {SCORE_NAMES[index]}
                  {index === shown.winner && shown.chances.filter((chance) => chance === shown.chances[shown.winner]).length === 1 ? ' (highest)' : ''}
                </th>
                <td>{score.toFixed(1)}</td>
                <td>{short(shown.powers[index])}</td>
                <td>
                  <strong>{percentTo1(shown.chances[index])}</strong>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="plot-small">
        <Plot2D
          xDomain={[-0.6, 2.6]}
          yDomain={[0, 1.05]}
          xLabel="group (0 = A, 1 = B, 2 = C)"
          yLabel="chance"
          ariaLabel="The chance of each of the three groups, drawn as bars that together add up to 1"
          bars={shown.bars}
        />
      </div>
      <p className="playground-note">The three chances always add up to 100%.</p>
    </PlaygroundFrame>
  );
}

export const ScoresPlayground = withPlaygroundBoundary(ScoresPlaygroundView);
