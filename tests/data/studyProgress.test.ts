import { describe, expect, it } from 'vitest';
import {
  MAX_BACKUP_CHARS,
  isLessonPerfected,
  parseLastLesson,
  parseStudyBackup,
} from '../../src/data/studyProgress';

const VALID_SLUGS = new Set(['regression/linear-regression', 'experiments/ab-testing']);
const EXPECTED_TOTALS = new Map([
  ['regression/linear-regression', 5],
  ['experiments/ab-testing', 5],
]);
const KNOWN_CHECKLIST = new Set(['numpy-random', 'scipy-stats']);

describe('studyProgress helpers', () => {
  it('identifies perfected lessons strictly', () => {
    expect(isLessonPerfected(undefined)).toBe(false);
    expect(isLessonPerfected({ right: 5, total: 5, missed: [] })).toBe(true);
    expect(isLessonPerfected({ right: 4, total: 5, missed: [2] })).toBe(false);
    expect(isLessonPerfected({ right: 3, total: 5, missed: [], answered: 3 })).toBe(false);
  });

  it('validates last-lesson records and rejects bad slugs or oversized payloads', () => {
    expect(parseLastLesson(null)).toBeNull();
    expect(parseLastLesson('{bad json')).toBeNull();
    expect(
      parseLastLesson(
        JSON.stringify({ slug: '../etc/passwd', title: 'Bad', visitedAt: '2026-01-01T00:00:00Z' }),
        VALID_SLUGS,
      ),
    ).toBeNull();

    const good = parseLastLesson(
      JSON.stringify({ slug: 'experiments/ab-testing', title: 'A/B testing', visitedAt: '2026-01-01T00:00:00Z' }),
      VALID_SLUGS,
    );
    expect(good).toEqual({
      slug: 'experiments/ab-testing',
      title: 'A/B testing',
      visitedAt: '2026-01-01T00:00:00Z',
    });
  });

  it('parses valid backup JSON and strips unknown slugs, unknown checklist IDs, and prototype keys', () => {
    const raw = JSON.stringify({
      version: 1,
      exportedAt: '2026-01-01T00:00:00Z',
      quiz: {
        'regression/linear-regression': { right: 5, total: 5, missed: [] },
        'unknown/lesson': { right: 5, total: 5, missed: [] },
        __proto__: { right: 5, total: 5, missed: [] },
      },
      checklist: ['numpy-random', 'not-a-real-item', 'numpy-random'],
      lastLesson: { slug: 'experiments/ab-testing', title: 'A/B testing', visitedAt: '2026-01-01T00:00:00Z' },
    });

    const result = parseStudyBackup(raw, {
      validQuizSlugs: VALID_SLUGS,
      expectedTotals: EXPECTED_TOTALS,
      knownChecklistIds: KNOWN_CHECKLIST,
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(Object.keys(result.quiz)).toEqual(['regression/linear-regression']);
    expect(result.checklist).toEqual(['numpy-random']);
    expect(result.lastLesson?.slug).toBe('experiments/ab-testing');
  });

  it('rejects oversized, malformed, or unsupported-version backups', () => {
    const opts = {
      validQuizSlugs: VALID_SLUGS,
      expectedTotals: EXPECTED_TOTALS,
      knownChecklistIds: KNOWN_CHECKLIST,
    };
    expect(parseStudyBackup('', opts).ok).toBe(false);
    expect(parseStudyBackup('x'.repeat(MAX_BACKUP_CHARS + 1), opts).ok).toBe(false);
    expect(parseStudyBackup('not json', opts).ok).toBe(false);
    expect(parseStudyBackup(JSON.stringify({ version: 2 }), opts).ok).toBe(false);
  });
});
