import { useEffect, useState } from 'react';
import {
  readQuizStore,
  removeLessonQuizResult,
  saveLessonQuizResult,
  type LessonQuizRecord,
} from '../data/quizStore';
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
  const [savedRecord, setSavedRecord] = useState<LessonQuizRecord | null>(null);

  useEffect(() => {
    setPicks((prev) => (prev.length === questions.length ? prev : questions.map(() => null)));
  }, [questions.length]);

  useEffect(() => {
    if (!slug) return;
    const valid = new Set([slug]);
    const expected = new Map([[slug, questions.length]]);
    const { store } = readQuizStore(valid, expected);
    setSavedRecord(store[slug] ?? null);
  }, [slug, questions.length]);

  const answeredCount = picks.filter((p) => p !== null).length;
  const rightCount = picks.reduce<number>(
    (acc, p, idx) => (p !== null && p === questions[idx]?.answer ? acc + 1 : acc),
    0,
  );
  const missedIndexes = picks.reduce<number[]>((acc, p, idx) => {
    if (p !== null && p !== questions[idx]?.answer) acc.push(idx);
    return acc;
  }, []);

  function persistPickOutcome(next: (number | null)[]) {
    if (!slug) return;
    const total = questions.length;
    const nextAnswered = next.filter((p) => p !== null).length;
    if (nextAnswered === 0) return;

    const valid = new Set([slug]);
    const expected = new Map([[slug, total]]);
    const existing = readQuizStore(valid, expected).store[slug] ?? savedRecord;
    const existingAnswered = existing ? (existing.answered ?? existing.total) : 0;

    // If a prior full attempt exists and the learner only re-answered a subset on revisit,
    // merge per-question outcomes so a prior 5/5 is not downgraded to 1/5 by a quick check.
    if (existing && existingAnswered >= total && nextAnswered < total) {
      const missedSet = new Set(existing.missed);
      for (let i = 0; i < total; i++) {
        const pick = next[i];
        if (pick === null || pick === undefined) continue;
        if (pick === questions[i]?.answer) missedSet.delete(i);
        else missedSet.add(i);
      }
      const mergedMissed = [...missedSet].sort((a, b) => a - b);
      const mergedRight = Math.max(0, total - mergedMissed.length);
      saveLessonQuizResult(slug, mergedRight, total, mergedMissed, total);
      setSavedRecord({ right: mergedRight, total, missed: mergedMissed });
      return;
    }

    // Preserve any still-unanswered missed indexes from earlier in the attempt (e.g. after "Retry missed").
    const carryMissed = new Set<number>();
    if (existing) {
      for (const idx of existing.missed) {
        if (next[idx] === null) carryMissed.add(idx);
      }
    }
    const nextRight = next.reduce<number>(
      (acc, p, idx) => (p !== null && p === questions[idx]?.answer ? acc + 1 : acc),
      0,
    );
    const nextMissedSet = new Set<number>(carryMissed);
    next.forEach((p, idx) => {
      if (p !== null && p !== questions[idx]?.answer) nextMissedSet.add(idx);
    });
    const mergedMissed = [...nextMissedSet].sort((a, b) => a - b);
    const effectiveAnswered = Math.min(total, Math.max(nextAnswered + carryMissed.size, nextRight + mergedMissed.length));
    saveLessonQuizResult(slug, nextRight, total, mergedMissed, effectiveAnswered);
    setSavedRecord(
      effectiveAnswered < total
        ? { right: nextRight, total, missed: mergedMissed, answered: effectiveAnswered }
        : { right: nextRight, total, missed: mergedMissed },
    );
  }

  function handlePick(index: number, choice: number | null) {
    const next = picks.map((p, i) => (i === index ? choice : p));
    setPicks(next);
    // Clearing a single question via "Try again" only resets UI selection; storage updates once a replacement answer is chosen.
    if (choice !== null) {
      persistPickOutcome(next);
    }
  }

  function handleRetryMissed() {
    const missedSet = new Set(missedIndexes);
    // Clear missed picks in UI only; keep them recorded in localStorage until re-answered.
    setPicks(picks.map((p, i) => (missedSet.has(i) ? null : p)));
  }

  function handleReset() {
    setPicks(questions.map(() => null));
    setSavedRecord(null);
    if (slug) removeLessonQuizResult(slug);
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
          {(answeredCount > 0 || savedRecord !== null) && (
            <button type="button" onClick={handleReset}>
              Reset quiz
            </button>
          )}
        </div>
      </div>
      <ol className="quiz">
        {questions.map((question, index) => (
          <Question
            key={`${index}-${question.q}`}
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
