export const QUIZ_STORAGE_KEY = 'mleasy-quiz';

export type LessonQuizRecord = {
  right: number;
  total: number;
  missed: number[];
};

export type QuizStore = Record<string, LessonQuizRecord>;

/** Safely parses raw localStorage JSON into a clean QuizStore, dropping corrupt entries or unknown slugs. */
export function parseQuizStore(raw: string | null, validSlugs?: ReadonlySet<string>): QuizStore {
  if (!raw) return {};
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return {};
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};

  const out: QuizStore = {};
  for (const [slug, entry] of Object.entries(parsed as Record<string, unknown>)) {
    if (validSlugs && !validSlugs.has(slug)) continue;
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) continue;
    const obj = entry as Record<string, unknown>;
    const total = typeof obj.total === 'number' && Number.isInteger(obj.total) && obj.total > 0 ? obj.total : null;
    const right = typeof obj.right === 'number' && Number.isInteger(obj.right) && obj.right >= 0 ? obj.right : null;
    if (total === null || right === null || right > total) continue;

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
    out[slug] = { right, total, missed };
  }
  return out;
}

export function readQuizStore(validSlugs?: ReadonlySet<string>): { store: QuizStore; storageBlocked: boolean } {
  try {
    const raw = window.localStorage.getItem(QUIZ_STORAGE_KEY);
    return { store: parseQuizStore(raw, validSlugs), storageBlocked: false };
  } catch {
    return { store: {}, storageBlocked: true };
  }
}

export function writeQuizStore(store: QuizStore): boolean {
  try {
    window.localStorage.setItem(QUIZ_STORAGE_KEY, JSON.stringify(store));
    return true;
  } catch {
    return false;
  }
}

export function saveLessonQuizResult(slug: string, right: number, total: number, missed: number[]): boolean {
  const { store, storageBlocked } = readQuizStore();
  if (storageBlocked) return false;
  const next: QuizStore = {
    ...store,
    [slug]: { right, total, missed: [...new Set(missed)].sort((a, b) => a - b) },
  };
  return writeQuizStore(next);
}

export function clearQuizStore(): boolean {
  try {
    window.localStorage.removeItem(QUIZ_STORAGE_KEY);
    return true;
  } catch {
    return false;
  }
}
