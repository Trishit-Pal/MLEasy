import { useState } from 'react';
import { PlaygroundErrorBoundary } from './PlaygroundErrorBoundary';
import { displayOrder } from './quizOrder';

export type QuizQuestion = { q: string; options: string[]; answer: number; why: string };

function Question({ question }: { question: QuizQuestion }) {
  const [picked, setPicked] = useState<number | null>(null);
  const isAnswered = picked !== null;
  const isRight = picked === question.answer;

  function stateOf(index: number): 'right' | 'wrong' | undefined {
    if (!isAnswered) return undefined;
    if (index === question.answer) return 'right';
    if (index === picked) return 'wrong';
    return undefined;
  }

  return (
    <li>
      <p className="quiz-q">{question.q}</p>
      <div className="quiz-options">
        {/* the options are shown in a fixed shuffled order; `index` is still the option's number in the lesson file */}
        {displayOrder(question).map((index) => (
          <button key={index} type="button" disabled={isAnswered} data-state={stateOf(index)} onClick={() => setPicked(index)}>
            {stateOf(index) === 'right' ? '✓ ' : stateOf(index) === 'wrong' ? '✗ ' : ''}
            {question.options[index]}
          </button>
        ))}
      </div>
      <p className="quiz-why" role="status">
        {isAnswered && (
          <>
            <strong data-result={isRight ? 'right' : 'wrong'}>{isRight ? 'Correct.' : 'Not quite.'}</strong> {question.why}{' '}
            <button type="button" onClick={() => setPicked(null)}>
              Try again
            </button>
          </>
        )}
      </p>
    </li>
  );
}

function QuizList({ questions }: { questions: QuizQuestion[] }) {
  return (
    <ol className="quiz">
      {questions.map((question, index) => (
        <Question key={index} question={question} />
      ))}
    </ol>
  );
}

export function Quiz({ questions }: { questions: QuizQuestion[] }) {
  return (
    <PlaygroundErrorBoundary resetLabel="Reset quiz">
      <QuizList questions={questions} />
    </PlaygroundErrorBoundary>
  );
}
