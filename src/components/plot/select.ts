/**
 * Validates a DOM `<select>` value against an explicit list of allowed string literals at runtime,
 * removing unchecked `as` type casts while keeping handlers type-safe.
 */
export function parseOption<T extends string>(value: string, allowed: readonly T[]): T | null {
  return (allowed as readonly string[]).includes(value) ? (value as T) : null;
}

/** Validates a DOM `<select>` value against the own keys of a record lookup table. */
export function parseOptionKey<K extends string>(value: string, record: Record<K, unknown>): K | null {
  return Object.hasOwn(record, value) ? (value as K) : null;
}
