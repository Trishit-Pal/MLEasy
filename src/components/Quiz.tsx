import { useState } from 'react';
import { saveLessonQuizResult } from '../data/quizStore';
import { PlaygroundErrorBoundary } from './PlaygroundErrorBoundary';
import { displayOrder } from './quizOrder';

export type QuizQuestion = { q: string; options: string[]; answer: number; why: string };

function Question({
  question,
  picked,
  onPick,
}: {
  question: QuizQuestion;
  picked: number | null;
  onPick(choice: number | null): void;
}) {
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
          <button key={index} type="button" disabled={isAnswered} data-state={stateOf(index)} onClick={() => onPick(index)}>
            {stateOf(index) === 'right' ? '✓ ' : stateOf(index) === 'wrong' ? '✗ ' : ''}
            {question.options[index]}
          </button>
        ))}
      </div>
      <p className="quiz-why" role="status">
        {isAnswered && (
          <>
            <strong data-result={isRight ? 'right' : 'wrong'}>{isRight ? 'Correct.' : 'Not quite.'}</strong> {question.why}{' '}
            <button type="button" onClick={() => onPick(null)}>
              Try again
            </button>
          </>
        )}
      </p>
    </li>
  );
}

function QuizList({ questions, slug }: { questions: QuizQuestion[]; slug?: string }) {
  const [picks, setPicks] = useState<(number | null)[]>(() => questions.map(() => null));

  const answeredCount = picks.filter((p) => p !== null).length;
  const rightCount = picks.reduce<number>(
    (acc, p, idx) => (p !== null && p === questions[idx]?.answer ? acc + 1 : acc),
    0,
  );
  const missedIndexes = picks.reduce<number[]>((acc, p, idx) => {
    if (p !== null && p !== questions[idx]?.answer) acc.push(idx);
    return acc;
  }, []);

  function updatePicks(next: (number | null)[]) {
    setPicks(next);
    if (!slug) return;
    const nextAnswered = next.filter((p) => p !== null).length;
    if (nextAnswered === 0) return;
    const nextRight = next.reduce<number>(
      (acc, p, idx) => (p !== null && p === questions[idx]?.answer ? acc + 1 : acc),
      0,
    );
    const nextMissed = next.reduce<number[]>((acc, p, idx) => {
      if (p !== null && p !== questions[idx]?.answer) acc.push(idx);
      return acc;
    }, []);
    saveLessonQuizResult(slug, nextRight, questions.length, nextMissed);
  }

  function handlePick(index: number, choice: number | null) {
    const next = picks.map((p, i) => (i === index ? choice : p));
    updatePicks(next);
  }

  function handleRetryMissed() {
    const missedSet = new Set(missedIndexes);
    const next = picks.map((p, i) => (missedSet.has(i) ? null : p));
    updatePicks(next);
  }

  function handleReset() {
    setPicks(questions.map(() => null));
  }

  return (
    <div className="quiz-wrap">
      <div className="quiz-summary">
        <p className="quiz-score" role="status" aria-live="polite">
          Answered {answeredCount} of {questions.length} · {rightCount} right
        </p>
        <div className="quiz-summary-actions">
          {missedIndexes.length > 0 && (
            <button type="button" onClick={handleRetryMissed}>
              Retry missed ({missedIndexes.length})
            </button>
          )}
          {answeredCount > 0 && (
            <button type="button" onClick={handleReset}>
              Reset quiz
            </button>
          )}
        </div>
      </div>
      <ol className="quiz">
        {questions.map((question, index) => (
          <Question
            key={index}
            question={question}
            picked={picks[index] ?? null}
            onPick={(choice) => handlePick(index, choice)}
          />
        ))}
      </ol>
    </div>
  );
}

export function Quiz({ questions, slug }: { questions: QuizQuestion[]; slug?: string }) {
  return (
    <PlaygroundErrorBoundary resetLabel="Reset quiz">
      <QuizList questions={questions} slug={slug} />
    </PlaygroundErrorBoundary>
  );
}
