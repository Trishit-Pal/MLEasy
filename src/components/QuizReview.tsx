import { useEffect, useMemo, useState } from 'react';
import {
  clearQuizStore,
  readQuizStore,
  writeQuizStore,
  type QuizStore,
} from '../data/quizStore';
import { PlaygroundErrorBoundary } from './PlaygroundErrorBoundary';
import type { QuizQuestion } from './Quiz';
import { displayOrder } from './quizOrder';

export type ReviewLesson = {
  slug: string;
  title: string;
  sectionId: string;
  sectionTitle: string;
  questions: QuizQuestion[];
};

type StatusFilter = 'all' | 'missed' | 'unattempted' | 'perfect';

function MissedQuestionCard({
  lesson,
  questionIndex,
  question,
  onResolved,
}: {
  lesson: ReviewLesson;
  questionIndex: number;
  question: QuizQuestion;
  onResolved(isRight: boolean): void;
}) {
  const [picked, setPicked] = useState<number | null>(null);
  const isAnswered = picked !== null;
  const isRight = picked === question.answer;

  function stateOf(index: number): 'right' | 'wrong' | undefined {
    if (!isAnswered) return undefined;
    if (index === question.answer) return 'right';
    if (index === picked) return 'wrong';
    return undefined;
  }

  function handleSelect(choice: number) {
    setPicked(choice);
    onResolved(choice === question.answer);
  }

  return (
    <li className="review-question-card">
      <p className="review-question-meta">
        <a href={`/topics/${lesson.slug}/#quiz`}>{lesson.title}</a> · Question {questionIndex + 1}
      </p>
      <p className="quiz-q">{question.q}</p>
      <div className="quiz-options">
        {displayOrder(question).map((index) => (
          <button
            key={index}
            type="button"
            disabled={isAnswered}
            data-state={stateOf(index)}
            onClick={() => handleSelect(index)}
          >
            {stateOf(index) === 'right' ? '✓ ' : stateOf(index) === 'wrong' ? '✗ ' : ''}
            {question.options[index]}
          </button>
        ))}
      </div>
      <p className="quiz-why" role="status">
        {isAnswered && (
          <>
            <strong data-result={isRight ? 'right' : 'wrong'}>{isRight ? 'Correct.' : 'Not quite.'}</strong>{' '}
            {question.why}{' '}
            {!isRight && (
              <button type="button" onClick={() => setPicked(null)}>
                Try again
              </button>
            )}
          </>
        )}
      </p>
    </li>
  );
}

function QuizReviewInner({
  lessons,
  sections,
}: {
  lessons: ReviewLesson[];
  sections: { id: string; title: string }[];
}) {
  const validSlugs = useMemo(() => new Set(lessons.map((l) => l.slug)), [lessons]);
  const [store, setStore] = useState<QuizStore>({});
  const [storageBlocked, setStorageBlocked] = useState(false);
  const [sectionFilter, setSectionFilter] = useState('all');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');
  const [query, setQuery] = useState('');
  const [confirmClear, setConfirmClear] = useState(false);
  const [practiceSlug, setPracticeSlug] = useState<string | null>(null);

  useEffect(() => {
    const result = readQuizStore(validSlugs);
    setStore(result.store);
    setStorageBlocked(result.storageBlocked);
  }, [validSlugs]);

  const totals = useMemo(() => {
    let attemptedLessons = 0;
    let totalRight = 0;
    let totalMissed = 0;
    for (const lesson of lessons) {
      const rec = store[lesson.slug];
      if (!rec) continue;
      attemptedLessons += 1;
      totalRight += rec.right;
      totalMissed += rec.missed.length;
    }
    return {
      attemptedLessons,
      totalLessons: lessons.length,
      totalRight,
      totalQuestions: lessons.reduce((acc, l) => acc + l.questions.length, 0),
      totalMissed,
    };
  }, [lessons, store]);

  const filteredLessons = useMemo(() => {
    const q = query.trim().toLowerCase();
    return lessons.filter((lesson) => {
      if (sectionFilter !== 'all' && lesson.sectionId !== sectionFilter) return false;
      const rec = store[lesson.slug];
      if (statusFilter === 'missed' && (!rec || rec.missed.length === 0)) return false;
      if (statusFilter === 'unattempted' && rec) return false;
      if (statusFilter === 'perfect' && (!rec || rec.right !== rec.total || rec.missed.length > 0)) return false;
      if (q && !`${lesson.title} ${lesson.sectionTitle}`.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [lessons, sectionFilter, statusFilter, query, store]);

  const missedQueue = useMemo(() => {
    const items: { lesson: ReviewLesson; questionIndex: number; question: QuizQuestion }[] = [];
    for (const lesson of filteredLessons) {
      if (practiceSlug && lesson.slug !== practiceSlug) continue;
      const rec = store[lesson.slug];
      if (!rec) continue;
      for (const idx of rec.missed) {
        const question = lesson.questions[idx];
        if (question) items.push({ lesson, questionIndex: idx, question });
      }
    }
    return items;
  }, [filteredLessons, practiceSlug, store]);

  function handleResolveMissed(slug: string, questionIndex: number, isRight: boolean) {
    if (!isRight) return;
    setStore((prev) => {
      const rec = prev[slug];
      if (!rec) return prev;
      const nextMissed = rec.missed.filter((i) => i !== questionIndex);
      const nextRight = Math.min(rec.total, rec.right + (nextMissed.length < rec.missed.length ? 1 : 0));
      const next: QuizStore = {
        ...prev,
        [slug]: { right: nextRight, total: rec.total, missed: nextMissed },
      };
      if (!writeQuizStore(next)) setStorageBlocked(true);
      return next;
    });
  }

  function handleClearHistory() {
    if (!clearQuizStore()) setStorageBlocked(true);
    setStore({});
    setConfirmClear(false);
    setPracticeSlug(null);
  }

  return (
    <div className="review-hub">
      {storageBlocked && (
        <p className="checklist-note" role="status">
          Browser storage is blocked in this window. Quiz progress works during this visit but cannot be saved after you close the tab.
        </p>
      )}

      <div className="metric-tiles" role="group" aria-label="Quiz progress summary">
        <div className="metric-tile">
          <span className="metric-name">Lessons quizzed</span>
          <span className="metric-value">
            {totals.attemptedLessons} / {totals.totalLessons}
          </span>
          <span className="metric-meaning">Saved only in this browser</span>
        </div>
        <div className="metric-tile">
          <span className="metric-name">Questions right</span>
          <span className="metric-value">
            {totals.totalRight} / {totals.totalQuestions}
          </span>
          <span className="metric-meaning">Latest score across attempted quizzes</span>
        </div>
        <div className="metric-tile">
          <span className="metric-name">Missed to review</span>
          <span className="metric-value">{totals.totalMissed}</span>
          <span className="metric-meaning">Wrong answers queued for practice below</span>
        </div>
      </div>

      <div className="review-controls" role="search" aria-label="Filter quiz review">
        <label htmlFor="review-query">Filter</label>
        <input
          id="review-query"
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Filter by lesson or section..."
        />
        <label htmlFor="review-section">Section</label>
        <select id="review-section" value={sectionFilter} onChange={(e) => setSectionFilter(e.target.value)}>
          <option value="all">All sections</option>
          {sections.map((s) => (
            <option key={s.id} value={s.id}>
              {s.title}
            </option>
          ))}
        </select>
        <label htmlFor="review-status">Status</label>
        <select
          id="review-status"
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value as StatusFilter)}
        >
          <option value="all">All lessons</option>
          <option value="missed">Needs review (missed)</option>
          <option value="unattempted">Not started</option>
          <option value="perfect">Perfect 5/5</option>
        </select>

        {!confirmClear ? (
          <button
            type="button"
            disabled={totals.attemptedLessons === 0}
            onClick={() => setConfirmClear(true)}
          >
            Clear quiz history
          </button>
        ) : (
          <span className="checklist-confirm-group" role="group" aria-label="Confirm clearing quiz history">
            <span>Clear {totals.attemptedLessons} saved quizzes?</span>
            <button type="button" onClick={handleClearHistory}>
              Yes, clear all
            </button>
            <button type="button" onClick={() => setConfirmClear(false)}>
              Cancel
            </button>
          </span>
        )}
      </div>

      <section aria-labelledby="missed-practice-heading">
        <h2 id="missed-practice-heading">Missed questions to practice</h2>
        {practiceSlug && (
          <p className="review-filter-note">
            Practicing missed questions from one lesson.{' '}
            <button type="button" onClick={() => setPracticeSlug(null)}>
              Show all missed questions
            </button>
          </p>
        )}
        {missedQueue.length === 0 ? (
          <p className="review-empty">
            {totals.attemptedLessons === 0
              ? 'No quiz answers saved yet. Open any lesson below and try its 5-question quiz to start tracking.'
              : 'No missed questions match the current filter.'}
          </p>
        ) : (
          <ol className="quiz review-missed-list">
            {missedQueue.map(({ lesson, questionIndex, question }) => (
              <MissedQuestionCard
                key={`${lesson.slug}-${questionIndex}`}
                lesson={lesson}
                questionIndex={questionIndex}
                question={question}
                onResolved={(ok) => handleResolveMissed(lesson.slug, questionIndex, ok)}
              />
            ))}
          </ol>
        )}
      </section>

      <section aria-labelledby="lesson-mastery-heading">
        <h2 id="lesson-mastery-heading">All lessons ({filteredLessons.length})</h2>
        <ul className="review-lesson-list">
          {filteredLessons.map((lesson) => {
            const rec = store[lesson.slug];
            const statusText = !rec
              ? 'Not started'
              : rec.missed.length === 0 && rec.right === rec.total
                ? `${rec.right}/${rec.total} perfect`
                : `${rec.right}/${rec.total} · ${rec.missed.length} missed`;
            return (
              <li key={lesson.slug} className="review-lesson-row" data-lesson={lesson.slug}>
                <div className="review-lesson-info">
                  <a href={`/topics/${lesson.slug}/#quiz`}>{lesson.title}</a>
                  <span className="review-lesson-section">{lesson.sectionTitle}</span>
                </div>
                <div className="review-lesson-actions">
                  <span className="review-badge" data-state={!rec ? 'idle' : rec.missed.length > 0 ? 'missed' : 'done'}>
                    {statusText}
                  </span>
                  {rec && rec.missed.length > 0 && (
                    <button type="button" onClick={() => setPracticeSlug(lesson.slug)}>
                      Practice missed
                    </button>
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      </section>
    </div>
  );
}

export function QuizReview(props: {
  lessons: ReviewLesson[];
  sections: { id: string; title: string }[];
}) {
  return (
    <PlaygroundErrorBoundary resetLabel="Reload quiz review">
      <QuizReviewInner {...props} />
    </PlaygroundErrorBoundary>
  );
}
