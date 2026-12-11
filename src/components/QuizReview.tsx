import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import { allChecklistTopics } from '../data/checklist';
import {
  QUIZ_STORAGE_KEY,
  clearQuizStore,
  readQuizStore,
  writeQuizStore,
  type QuizStore,
} from '../data/quizStore';
import {
  MAX_BACKUP_CHARS,
  buildStudyBackupJson,
  parseStudyBackup,
  restoreStudyBackup,
} from '../data/studyProgress';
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

function makeResolvedKey(slug: string, questionIndex: number): string {
  return `${slug}::${questionIndex}`;
}

function QuizReviewInner({
  lessons,
  sections,
}: {
  lessons: ReviewLesson[];
  sections: { id: string; title: string }[];
}) {
  const validSlugs = useMemo(() => new Set(lessons.map((l) => l.slug)), [lessons]);
  const expectedTotals = useMemo(() => new Map(lessons.map((l) => [l.slug, l.questions.length])), [lessons]);
  const knownChecklistIds = useMemo(() => new Set(allChecklistTopics().map((t) => t.id)), []);
  const importInputRef = useRef<HTMLInputElement>(null);
  const [store, setStore] = useState<QuizStore>({});
  const [storageBlocked, setStorageBlocked] = useState(false);
  const [sectionFilter, setSectionFilter] = useState('all');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');
  const [query, setQuery] = useState('');
  const [confirmClear, setConfirmClear] = useState(false);
  const [practiceSlug, setPracticeSlug] = useState<string | null>(null);
  const [resolvedKeys, setResolvedKeys] = useState<string[]>([]);
  const [backupMessage, setBackupMessage] = useState<{ tone: 'info' | 'warning'; text: string } | null>(null);

  const syncStore = useCallback(() => {
    const result = readQuizStore(validSlugs, expectedTotals);
    setStore(result.store);
    setStorageBlocked(result.storageBlocked);
  }, [validSlugs, expectedTotals]);

  useEffect(() => {
    syncStore();
    const onStorage = (event: StorageEvent) => {
      if (event.key === null || event.key === QUIZ_STORAGE_KEY) syncStore();
    };
    const onPageShow = (event: PageTransitionEvent) => {
      if (event.persisted) syncStore();
    };
    window.addEventListener('storage', onStorage);
    window.addEventListener('pageshow', onPageShow);
    return () => {
      window.removeEventListener('storage', onStorage);
      window.removeEventListener('pageshow', onPageShow);
    };
  }, [syncStore]);

  const totals = useMemo(() => {
    let attemptedLessons = 0;
    let totalRight = 0;
    let totalMissed = 0;
    for (const lesson of lessons) {
      const rec = store[lesson.slug];
      if (!rec) continue;
      attemptedLessons += 1;
      totalRight += Math.min(rec.right, lesson.questions.length);
      totalMissed += rec.missed.filter((idx) => idx >= 0 && idx < lesson.questions.length).length;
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
      const answered = rec ? (rec.answered ?? rec.total) : 0;
      const isComplete = Boolean(rec && answered >= rec.total);
      const isPerfect = Boolean(rec && isComplete && rec.right === rec.total && rec.missed.length === 0);
      if (statusFilter === 'missed' && (!rec || rec.missed.length === 0)) return false;
      if (statusFilter === 'unattempted' && rec) return false;
      if (statusFilter === 'perfect' && !isPerfect) return false;
      if (q && !`${lesson.title} ${lesson.sectionTitle}`.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [lessons, sectionFilter, statusFilter, query, store]);

  const resolvedSet = useMemo(() => new Set(resolvedKeys), [resolvedKeys]);

  const missedQueue = useMemo(() => {
    const items: { lesson: ReviewLesson; questionIndex: number; question: QuizQuestion }[] = [];
    for (const lesson of filteredLessons) {
      if (practiceSlug && lesson.slug !== practiceSlug) continue;
      const rec = store[lesson.slug];
      const indexSet = new Set<number>(rec?.missed ?? []);
      for (let idx = 0; idx < lesson.questions.length; idx++) {
        if (resolvedSet.has(makeResolvedKey(lesson.slug, idx))) indexSet.add(idx);
      }
      const sortedIndexes = [...indexSet].sort((a, b) => a - b);
      for (const idx of sortedIndexes) {
        const question = lesson.questions[idx];
        if (question) items.push({ lesson, questionIndex: idx, question });
      }
    }
    return items;
  }, [filteredLessons, practiceSlug, resolvedSet, store]);

  function handleResolveMissed(slug: string, questionIndex: number, isRight: boolean) {
    if (!isRight) return;
    const key = makeResolvedKey(slug, questionIndex);
    setResolvedKeys((prev) => (prev.includes(key) ? prev : [...prev, key]));

    const fresh = readQuizStore(validSlugs, expectedTotals);
    const baseStore = fresh.storageBlocked ? store : fresh.store;
    const rec = baseStore[slug];
    if (!rec) return;

    const nextMissed = rec.missed.filter((i) => i !== questionIndex);
    const gained = nextMissed.length < rec.missed.length ? 1 : 0;
    const nextRight = Math.min(rec.total, rec.right + gained);
    const answered = rec.answered !== undefined ? Math.min(rec.total, Math.max(rec.answered, nextRight + nextMissed.length)) : rec.total;
    const updatedRecord =
      answered < rec.total
        ? { right: nextRight, total: rec.total, missed: nextMissed, answered }
        : { right: nextRight, total: rec.total, missed: nextMissed };
    const next: QuizStore = {
      ...baseStore,
      [slug]: updatedRecord,
    };
    if (!writeQuizStore(next)) setStorageBlocked(true);
    setStore(next);
  }

  function handleClearHistory() {
    if (!clearQuizStore()) setStorageBlocked(true);
    setStore({});
    setResolvedKeys([]);
    setConfirmClear(false);
    setPracticeSlug(null);
  }

  function handleExportBackup() {
    const json = buildStudyBackupJson({
      validQuizSlugs: validSlugs,
      expectedTotals,
      knownChecklistIds,
    });
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'mleasy-progress.json';
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    setBackupMessage({ tone: 'info', text: 'Downloaded mleasy-progress.json (quiz scores, checklist ticks, and last lesson).' });
  }

  async function handleImportBackup(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    if (file.size > MAX_BACKUP_CHARS) {
      setBackupMessage({ tone: 'warning', text: 'Backup file exceeds the 64 KB size limit.' });
      return;
    }
    let text: string;
    try {
      text = await file.text();
    } catch {
      setBackupMessage({ tone: 'warning', text: 'Could not read the selected backup file.' });
      return;
    }
    const parsed = parseStudyBackup(text, {
      validQuizSlugs: validSlugs,
      expectedTotals,
      knownChecklistIds,
    });
    if (!parsed.ok) {
      setBackupMessage({ tone: 'warning', text: parsed.error });
      return;
    }
    const saved = restoreStudyBackup(parsed);
    if (!saved) setStorageBlocked(true);
    setStore(parsed.quiz);
    setResolvedKeys([]);
    setPracticeSlug(null);
    const quizCount = Object.keys(parsed.quiz).length;
    setBackupMessage({
      tone: 'info',
      text: `Restored ${quizCount} ${quizCount === 1 ? 'quiz' : 'quizzes'} and ${parsed.checklist.length} checklist ${parsed.checklist.length === 1 ? 'item' : 'items'}.`,
    });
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
          <span className="metric-meaning">Correct answers across all {totals.totalQuestions} questions</span>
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
        <select
          id="review-section"
          value={sectionFilter}
          onChange={(e) => {
            setSectionFilter(e.target.value);
            setResolvedKeys([]);
          }}
        >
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
          onChange={(e) => {
            setStatusFilter(e.target.value as StatusFilter);
            setResolvedKeys([]);
          }}
        >
          <option value="all">All lessons</option>
          <option value="missed">Needs review (missed)</option>
          <option value="unattempted">Not started</option>
          <option value="perfect">Perfect score</option>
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

      <div className="review-backup-bar" role="region" aria-label="Offline progress backup">
        <span className="review-backup-label">Offline backup:</span>
        <button type="button" onClick={handleExportBackup}>
          Export progress (.json)
        </button>
        <button type="button" onClick={() => importInputRef.current?.click()}>
          Import progress (.json)
        </button>
        <input
          ref={importInputRef}
          type="file"
          accept=".json,application/json"
          onChange={handleImportBackup}
          aria-label="Import progress JSON file"
          hidden
        />
        {backupMessage && (
          <span className="review-backup-status" role="status" data-tone={backupMessage.tone}>
            {backupMessage.text}
          </span>
        )}
      </div>

      <section aria-labelledby="missed-practice-heading">
        <h2 id="missed-practice-heading">Missed questions to practice</h2>
        {practiceSlug && (
          <p className="review-filter-note">
            Practicing missed questions from one lesson.{' '}
            <button
              type="button"
              onClick={() => {
                setPracticeSlug(null);
                setResolvedKeys([]);
              }}
            >
              Show all missed questions
            </button>
          </p>
        )}
        {resolvedKeys.length > 0 && (
          <p className="review-filter-note" role="status">
            {resolvedKeys.length} {resolvedKeys.length === 1 ? 'question' : 'questions'} resolved in this session.{' '}
            <button type="button" onClick={() => setResolvedKeys([])}>
              Hide resolved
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
            const answered = rec ? (rec.answered ?? rec.total) : 0;
            const isComplete = Boolean(rec && answered >= rec.total);
            const isPerfect = Boolean(rec && isComplete && rec.right === rec.total && rec.missed.length === 0);
            const statusText = !rec
              ? 'Not started'
              : isPerfect
                ? `${rec.right}/${rec.total} perfect`
                : !isComplete && rec.missed.length === 0
                  ? `${rec.right}/${rec.total} (${answered} answered)`
                  : `${rec.right}/${rec.total} · ${rec.missed.length} missed`;
            const badgeState = !rec ? 'idle' : rec.missed.length > 0 ? 'missed' : isPerfect ? 'done' : 'idle';
            return (
              <li key={lesson.slug} className="review-lesson-row" data-lesson={lesson.slug}>
                <div className="review-lesson-info">
                  <a href={`/topics/${lesson.slug}/#quiz`}>{lesson.title}</a>
                  <span className="review-lesson-section">{lesson.sectionTitle}</span>
                </div>
                <div className="review-lesson-actions">
                  <span className="review-badge" data-state={badgeState}>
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
