import { describe, expect, it } from 'vitest';
import {
  DEFAULT_CHECKLIST_FILTER,
  isDefaultChecklistFilter,
  matchesChecklistFilter,
  type ChecklistRowCandidate,
} from '../../src/data/checklistFilter';

const SAMPLE_ROWS: ChecklistRowCandidate[] = [
  {
    searchText: 'Mean, median, mode Descriptive statistics calculate mean and median Describing data',
    checked: true,
    essential: true,
    taught: true,
    depth: 'strong',
  },
  {
    searchText: 'Kurtosis Descriptive statistics heavy tails Describing data',
    checked: false,
    essential: false,
    taught: true,
    depth: 'basic',
  },
  {
    searchText: 'Time series stationarity Autocorrelation not taught here yet',
    checked: false,
    essential: false,
    taught: false,
    depth: 'working',
  },
];

describe('checklistFilter', () => {
  it('recognises default vs active filter states', () => {
    expect(isDefaultChecklistFilter(DEFAULT_CHECKLIST_FILTER)).toBe(true);
    expect(isDefaultChecklistFilter({ ...DEFAULT_CHECKLIST_FILTER, query: '   ' })).toBe(true);
    expect(isDefaultChecklistFilter({ ...DEFAULT_CHECKLIST_FILTER, status: 'todo' })).toBe(false);
  });

  it('filters by status, priority, coverage, depth and multi-word text queries', () => {
    expect(SAMPLE_ROWS.filter((r) => matchesChecklistFilter(r, { ...DEFAULT_CHECKLIST_FILTER, status: 'done' }))).toHaveLength(1);
    expect(SAMPLE_ROWS.filter((r) => matchesChecklistFilter(r, { ...DEFAULT_CHECKLIST_FILTER, status: 'todo' }))).toHaveLength(2);
    expect(SAMPLE_ROWS.filter((r) => matchesChecklistFilter(r, { ...DEFAULT_CHECKLIST_FILTER, priority: 'essential' }))).toHaveLength(1);
    expect(SAMPLE_ROWS.filter((r) => matchesChecklistFilter(r, { ...DEFAULT_CHECKLIST_FILTER, priority: 'later' }))).toHaveLength(2);
    expect(SAMPLE_ROWS.filter((r) => matchesChecklistFilter(r, { ...DEFAULT_CHECKLIST_FILTER, coverage: 'taught' }))).toHaveLength(2);
    expect(SAMPLE_ROWS.filter((r) => matchesChecklistFilter(r, { ...DEFAULT_CHECKLIST_FILTER, depth: 'working' }))).toHaveLength(1);
    expect(
      SAMPLE_ROWS.filter((r) => matchesChecklistFilter(r, { ...DEFAULT_CHECKLIST_FILTER, query: 'heavy tails', coverage: 'taught' })),
    ).toHaveLength(1);
  });
});
