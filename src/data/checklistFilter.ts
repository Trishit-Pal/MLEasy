import type { Depth } from './checklist';
import { normalizeSearchText } from './searchIndex';

export type StatusFilter = 'all' | 'todo' | 'done';
export type PriorityFilter = 'all' | 'essential' | 'later';
export type CoverageFilter = 'all' | 'taught';
export type DepthFilter = 'all' | Depth;

export type ChecklistFilterState = {
  query: string;
  status: StatusFilter;
  priority: PriorityFilter;
  coverage: CoverageFilter;
  depth: DepthFilter;
};

export type ChecklistRowCandidate = {
  searchText: string;
  checked: boolean;
  essential: boolean;
  taught: boolean;
  depth: Depth;
};

export const DEFAULT_CHECKLIST_FILTER: ChecklistFilterState = {
  query: '',
  status: 'all',
  priority: 'all',
  coverage: 'all',
  depth: 'all',
};

export function isDefaultChecklistFilter(state: ChecklistFilterState): boolean {
  return (
    normalizeSearchText(state.query) === '' &&
    state.status === 'all' &&
    state.priority === 'all' &&
    state.coverage === 'all' &&
    state.depth === 'all'
  );
}

export function matchesChecklistFilter(row: ChecklistRowCandidate, state: ChecklistFilterState): boolean {
  if (state.status === 'todo' && row.checked) return false;
  if (state.status === 'done' && !row.checked) return false;
  if (state.priority === 'essential' && !row.essential) return false;
  if (state.priority === 'later' && row.essential) return false;
  if (state.coverage === 'taught' && !row.taught) return false;
  if (state.depth !== 'all' && row.depth !== state.depth) return false;

  const query = normalizeSearchText(state.query);
  if (!query) return true;
  const tokens = query.split(' ');
  const haystack = normalizeSearchText(row.searchText);
  const compact = haystack.replace(/-/g, '');
  return tokens.every((token) => {
    const clean = token.replace(/-/g, '');
    return haystack.includes(token) || (clean.length >= 2 && compact.includes(clean));
  });
}
