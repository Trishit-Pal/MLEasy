import { MAX_TICKS_CHARS, TICKS_KEY, parseTicks } from './checklistTicks';
import {
  PROGRESS_CHANGE_EVENT,
  QUIZ_STORAGE_KEY,
  parseQuizStore,
  readQuizStore,
  writeQuizStore,
  type LessonQuizRecord,
  type QuizStore,
} from './quizStore';

export const LAST_LESSON_KEY = 'mleasy-last-lesson';
/** Maximum allowed backup payload size in both UTF-8 bytes and UTF-16 characters (64 KB). */
export const MAX_BACKUP_CHARS = 65_536;
const MAX_LAST_LESSON_CHARS = 512;
const SLUG_RE = /^[a-z0-9-]+\/[a-z0-9-]+$/;

export type LastLessonRecord = {
  slug: string;
  title: string;
  visitedAt: string;
};

export type StudyBackupPayload = {
  version: 1;
  exportedAt: string;
  quiz: QuizStore;
  checklist: string[];
  lastLesson: LastLessonRecord | null;
};

export function isLessonPerfected(record: LessonQuizRecord | undefined): boolean {
  if (!record) return false;
  const answered = record.answered ?? record.total;
  return answered >= record.total && record.right === record.total && record.missed.length === 0;
}

export function parseLastLesson(raw: string | null, validSlugs?: ReadonlySet<string>): LastLessonRecord | null {
  if (!raw || raw.length > MAX_LAST_LESSON_CHARS) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
  const obj = parsed as Record<string, unknown>;
  const slug = typeof obj.slug === 'string' && SLUG_RE.test(obj.slug) ? obj.slug : null;
  const title = typeof obj.title === 'string' ? obj.title.trim().slice(0, 120) : '';
  const visitedAt = typeof obj.visitedAt === 'string' ? obj.visitedAt.slice(0, 40) : '';
  if (!slug || !title) return null;
  if (validSlugs && !validSlugs.has(slug)) return null;
  return { slug, title, visitedAt };
}

export function readLastLesson(validSlugs?: ReadonlySet<string>): LastLessonRecord | null {
  try {
    return parseLastLesson(window.localStorage.getItem(LAST_LESSON_KEY), validSlugs);
  } catch {
    return null;
  }
}

export function saveLastLesson(slug: string, title: string): boolean {
  if (!SLUG_RE.test(slug)) return false;
  const cleanTitle = title.trim().slice(0, 120);
  if (!cleanTitle) return false;
  const payload: LastLessonRecord = {
    slug,
    title: cleanTitle,
    visitedAt: new Date().toISOString(),
  };
  try {
    window.localStorage.setItem(LAST_LESSON_KEY, JSON.stringify(payload));
    return true;
  } catch {
    return false;
  }
}

export function readChecklistTicks(knownIds: ReadonlySet<string>): string[] {
  try {
    const raw = window.localStorage.getItem(TICKS_KEY);
    return parseTicks(raw, knownIds);
  } catch {
    return [];
  }
}

export function writeChecklistTicks(ids: string[]): boolean {
  try {
    const encoded = JSON.stringify(ids);
    if (encoded.length > MAX_TICKS_CHARS) return false;
    window.localStorage.setItem(TICKS_KEY, encoded);
    return true;
  } catch {
    return false;
  }
}

export function buildStudyBackupJson(options: {
  validQuizSlugs?: ReadonlySet<string>;
  expectedTotals?: ReadonlyMap<string, number>;
  knownChecklistIds?: ReadonlySet<string>;
}): string {
  const { store } = readQuizStore(options.validQuizSlugs, options.expectedTotals);
  const checklist = options.knownChecklistIds ? readChecklistTicks(options.knownChecklistIds) : [];
  const lastLesson = readLastLesson(options.validQuizSlugs);
  const payload: StudyBackupPayload = {
    version: 1,
    exportedAt: new Date().toISOString(),
    quiz: store,
    checklist,
    lastLesson,
  };
  return JSON.stringify(payload, null, 2);
}

export type ParseBackupResult =
  | { ok: true; quiz: QuizStore; checklist: string[]; lastLesson: LastLessonRecord | null }
  | { ok: false; error: string };

export function parseStudyBackup(
  raw: string,
  options: {
    validQuizSlugs: ReadonlySet<string>;
    expectedTotals?: ReadonlyMap<string, number>;
    knownChecklistIds: ReadonlySet<string>;
  },
): ParseBackupResult {
  if (!raw || raw.length > MAX_BACKUP_CHARS || new TextEncoder().encode(raw).length > MAX_BACKUP_CHARS) {
    return { ok: false, error: 'Backup file is empty or exceeds the 64 KB size limit.' };
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return { ok: false, error: 'Backup file is not valid JSON.' };
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return { ok: false, error: 'Backup file must contain a JSON object.' };
  }
  const obj = parsed as Record<string, unknown>;
  if (obj.version !== 1) {
    return { ok: false, error: 'Unsupported backup format version.' };
  }

  const quizRaw = obj.quiz && typeof obj.quiz === 'object' && !Array.isArray(obj.quiz) ? JSON.stringify(obj.quiz) : null;
  const checklistRaw = Array.isArray(obj.checklist) ? JSON.stringify(obj.checklist) : null;
  const lastLessonRaw =
    obj.lastLesson && typeof obj.lastLesson === 'object' && !Array.isArray(obj.lastLesson)
      ? JSON.stringify(obj.lastLesson)
      : null;

  const quiz = parseQuizStore(quizRaw, options.validQuizSlugs, options.expectedTotals);
  const checklist = parseTicks(checklistRaw, options.knownChecklistIds);
  const lastLesson = parseLastLesson(lastLessonRaw, options.validQuizSlugs);
  return { ok: true, quiz, checklist, lastLesson };
}

export function restoreStudyBackup(data: {
  quiz: QuizStore;
  checklist: string[];
  lastLesson: LastLessonRecord | null;
}): boolean {
  const okQuiz = writeQuizStore(data.quiz);
  const okTicks = writeChecklistTicks(data.checklist);
  let okLast = true;
  try {
    if (data.lastLesson) {
      window.localStorage.setItem(LAST_LESSON_KEY, JSON.stringify(data.lastLesson));
    } else {
      window.localStorage.removeItem(LAST_LESSON_KEY);
    }
  } catch {
    okLast = false;
  }
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new Event(PROGRESS_CHANGE_EVENT));
  }
  return okQuiz && okTicks && okLast;
}

export { PROGRESS_CHANGE_EVENT, QUIZ_STORAGE_KEY, TICKS_KEY };
