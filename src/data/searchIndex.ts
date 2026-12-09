export type SearchKind = 'lesson' | 'heading' | 'glossary' | 'checklist' | 'formula';

export type SearchItem = {
  kind: SearchKind;
  title: string;
  subtitle: string;
  url: string;
  keywords?: string;
};

const KIND_BOOST: Record<SearchKind, number> = {
  lesson: 18,
  glossary: 12,
  formula: 10,
  checklist: 8,
  heading: 4,
};

export const KIND_LABEL: Record<SearchKind, string> = {
  lesson: 'Lesson',
  heading: 'Section',
  glossary: 'Glossary',
  checklist: 'Checklist',
  formula: 'Formula',
};

/** Folds case, accents and punctuation so queries like "k-means", "r2" or "n - 1" match cleanly. */
export function normalizeSearchText(text: string): string {
  return text
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[²]/g, '2')
    .replace(/[³]/g, '3')
    .replace(/[−–—]/g, '-')
    .replace(/[^a-z0-9+.\-\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function tokenize(query: string): string[] {
  const clean = normalizeSearchText(query);
  return clean ? clean.split(' ') : [];
}

/** Scores and returns the best matching items for a user query, or [] when the query is blank. */
export function searchItems(items: readonly SearchItem[], rawQuery: string, limit = 20): SearchItem[] {
  const fullQuery = normalizeSearchText(rawQuery);
  const tokens = tokenize(rawQuery);
  if (tokens.length === 0 || limit <= 0) return [];

  const scored: { item: SearchItem; score: number; index: number }[] = [];

  for (let index = 0; index < items.length; index++) {
    const item = items[index]!;
    const title = normalizeSearchText(item.title);
    const subtitle = normalizeSearchText(item.subtitle);
    const keywords = item.keywords ? normalizeSearchText(item.keywords) : '';
    const haystack = `${title} ${subtitle} ${keywords}`;

    // Allow matching hyphenated words either with or without the hyphen ("kmeans" vs "k-means").
    const dehyphenated = haystack.replace(/-/g, '');
    const titleWords = title.split(/[\s-]+/).filter(Boolean);

    let matchedAll = true;
    let score = KIND_BOOST[item.kind];

    if (title === fullQuery) score += 200;
    else if (title.startsWith(fullQuery)) score += 120;
    else if (title.includes(fullQuery)) score += 60;

    for (const token of tokens) {
      const compactToken = token.replace(/-/g, '');
      const inHaystack = haystack.includes(token) || (compactToken.length >= 2 && dehyphenated.includes(compactToken));
      if (!inHaystack) {
        matchedAll = false;
        break;
      }
      if (titleWords.some((word) => word === token || word.replace(/-/g, '') === compactToken)) {
        score += 55;
      } else if (titleWords.some((word) => word.startsWith(token))) {
        score += 40;
      } else if (title.includes(token)) {
        score += 25;
      } else if (keywords.includes(token)) {
        score += 14;
      } else {
        score += 8;
      }
    }

    if (matchedAll) {
      scored.push({ item, score, index });
    }
  }

  scored.sort((a, b) => b.score - a.score || a.index - b.index);
  return scored.slice(0, limit).map((entry) => entry.item);
}
