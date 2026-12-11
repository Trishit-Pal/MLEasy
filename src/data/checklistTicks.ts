// The ticks of the checklist page are kept in the browser only, under this key, as a JSON list of topic ids.
export const TICKS_KEY = 'mleasy-checklist';
export const MAX_TICKS_CHARS = 65_536;

/** Turns the stored text into a clean list: known ids only, each once, in stored order. Anything else gives []. */
export function parseTicks(raw: string | null, known: ReadonlySet<string>): string[] {
  if (raw === null || raw.length > MAX_TICKS_CHARS) return [];
  let value: unknown;
  try {
    value = JSON.parse(raw);
  } catch {
    return [];
  }
  if (!Array.isArray(value)) return [];
  const ids = value.filter((id): id is string => typeof id === 'string' && known.has(id));
  return [...new Set(ids)];
}
