export type LessonRef = { slug: string; title: string };

const TERM_TAG = /<Term\s+id=["']([^"']+)["']\s*>/g;

/** Extracts deduplicated <Term id="..."> identifiers from a lesson MDX source string in order of first use. */
export function extractTermIds(mdxBody: string): string[] {
  const seen = new Set<string>();
  const ids: string[] = [];
  for (const match of mdxBody.matchAll(TERM_TAG)) {
    const id = match[1]?.trim();
    if (id && !seen.has(id)) {
      seen.add(id);
      ids.push(id);
    }
  }
  return ids;
}

/** Maps each glossary term id to the ordered list of lessons that mark it with <Term id="...">. */
export function collectGlossaryUsage(
  lessons: readonly { slug: string; title: string; body: string }[],
): Record<string, LessonRef[]> {
  const usage: Record<string, LessonRef[]> = {};
  for (const lesson of lessons) {
    for (const id of extractTermIds(lesson.body)) {
      const list = (usage[id] ??= []);
      if (!list.some((item) => item.slug === lesson.slug)) {
        list.push({ slug: lesson.slug, title: lesson.title });
      }
    }
  }
  return usage;
}
