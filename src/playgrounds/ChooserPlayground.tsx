import { useId, useReducer } from 'react';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { INITIAL, reduce, view } from './chooserState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

/** A few questions about your data, and two or three lessons to read next. */
function ChooserPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const { questions, suggestions } = view(state);

  return (
    <PlaygroundFrame title="Which algorithm for my data?" onReset={() => dispatch({ type: 'reset' })}>
      {questions.map((question) => (
        <fieldset key={question.id} className="chooser-question">
          <legend>{question.text}</legend>
          {question.options.map((option) => (
            <label key={option.value}>
              <input
                type="radio"
                name={`${id}-${question.id}`}
                value={option.value}
                checked={state[question.id] === option.value}
                onChange={() => dispatch({ type: 'answer', question: question.id, value: option.value })}
              />
              {option.label}
            </label>
          ))}
        </fieldset>
      ))}
      <h4>Lessons to read</h4>
      <ol className="chooser-suggestions" aria-live="polite">
        {suggestions.map((s) => (
          <li key={s.slug}>
            <a href={`/topics/${s.slug}/`}>{s.title}</a>
            <span className="chooser-reason">{s.reason}</span>
          </li>
        ))}
      </ol>
    </PlaygroundFrame>
  );
}

export const ChooserPlayground = withPlaygroundBoundary(ChooserPlaygroundView);
