export const QUIZ_STORAGE_KEY = 'mleasy-quiz';
export const PROGRESS_CHANGE_EVENT = 'mleasy-progress-change';

function notifyProgressChange(): void {
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new Event(PROGRESS_CHANGE_EVENT));
  }
}

export type LessonQuizRecord = {
  right: number;
  total: number;
  missed: number[];
  /** Number of questions answered in this attempt when fewer than `total`. Omitted when all `total` are answered. */
  answered?: number;
};

export type QuizStore = Record<string, LessonQuizRecord>;

export const MAX_STORAGE_CHARS = 65_536;
const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

/** Safely parses raw localStorage JSON into a clean QuizStore, dropping corrupt, oversized, or mismatched entries. */
export function parseQuizStore(
  raw: string | null,
  validSlugs?: ReadonlySet<string>,
  expectedTotals?: ReadonlyMap<string, number>,
): QuizStore {
  if (!raw || raw.length > MAX_STORAGE_CHARS) return {};
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return {};
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};

  const out: QuizStore = {};
  for (const [slug, entry] of Object.entries(parsed as Record<string, unknown>)) {
    if (FORBIDDEN_KEYS.has(slug) || !Object.prototype.hasOwnProperty.call(parsed, slug)) continue;
    if (validSlugs && !validSlugs.has(slug)) continue;
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) continue;
    const obj = entry as Record<string, unknown>;
    const total = typeof obj.total === 'number' && Number.isInteger(obj.total) && obj.total > 0 ? obj.total : null;
    const right = typeof obj.right === 'number' && Number.isInteger(obj.right) && obj.right >= 0 ? obj.right : null;
    if (total === null || right === null || right > total) continue;
    if (expectedTotals && expectedTotals.has(slug) && expectedTotals.get(slug) !== total) continue;

    const rawMissed = Array.isArray(obj.missed) ? obj.missed : [];
    const seen = new Set<number>();
    const missed: number[] = [];
    for (const idx of rawMissed) {
      if (typeof idx === 'number' && Number.isInteger(idx) && idx >= 0 && idx < total && !seen.has(idx)) {
        seen.add(idx);
        missed.push(idx);
      }
    }
    missed.sort((a, b) => a - b);

    const rawAnswered = obj.answered;
    const answered =
      typeof rawAnswered === 'number' && Number.isInteger(rawAnswered) && rawAnswered >= 1 && rawAnswered <= total
        ? rawAnswered
        : total;
    if (right + missed.length > answered) continue;

    out[slug] = answered < total ? { right, total, missed, answered } : { right, total, missed };
  }
  return out;
}

export function readQuizStore(
  validSlugs?: ReadonlySet<string>,
  expectedTotals?: ReadonlyMap<string, number>,
): { store: QuizStore; storageBlocked: boolean } {
  try {
    const raw = window.localStorage.getItem(QUIZ_STORAGE_KEY);
    return { store: parseQuizStore(raw, validSlugs, expectedTotals), storageBlocked: false };
  } catch {
    return { store: {}, storageBlocked: true };
  }
}

export function writeQuizStore(store: QuizStore): boolean {
  try {
    window.localStorage.setItem(QUIZ_STORAGE_KEY, JSON.stringify(store));
    notifyProgressChange();
    return true;
  } catch {
    return false;
  }
}

export function saveLessonQuizResult(
  slug: string,
  right: number,
  total: number,
  missed: number[],
  answered = total,
): boolean {
  if (FORBIDDEN_KEYS.has(slug)) return false;
  const { store, storageBlocked } = readQuizStore();
  if (storageBlocked) return false;
  const cleanMissed = [...new Set(missed)].filter((idx) => Number.isInteger(idx) && idx >= 0 && idx < total).sort((a, b) => a - b);
  const clampedAnswered = Math.min(total, Math.max(right + cleanMissed.length, Math.round(answered)));
  const record: LessonQuizRecord =
    clampedAnswered < total
      ? { right, total, missed: cleanMissed, answered: clampedAnswered }
      : { right, total, missed: cleanMissed };
  const next: QuizStore = {
    ...store,
    [slug]: record,
  };
  return writeQuizStore(next);
}

export function removeLessonQuizResult(slug: string): boolean {
  if (FORBIDDEN_KEYS.has(slug)) return false;
  const { store, storageBlocked } = readQuizStore();
  if (storageBlocked) return false;
  if (!(slug in store)) return true;
  const next: QuizStore = { ...store };
  delete next[slug];
  return writeQuizStore(next);
}

export function clearQuizStore(): boolean {
  try {
    window.localStorage.removeItem(QUIZ_STORAGE_KEY);
    notifyProgressChange();
    return true;
  } catch {
    return false;
  }
}
