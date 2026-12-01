const TOO_SMALL_TO_SHOW = 0.0005;
const E_NOTATION_STARTS = 1e21; // from here on JavaScript would print "1.5e+21"
/** What a readout shows when there is no value. */
export const NO_VALUE = '—';

/**
 * A number with three meaningful digits: 7.98, 11.2, 0.0513, 1230.
 * Never uses "e" notation, which a beginner cannot read: tiny numbers become 0.000.
 * Something that is not a number becomes a dash.
 */
export function short(value: number): string {
  if (!Number.isFinite(value)) return NO_VALUE;
  if (value === 0) return '0';
  if (Math.abs(value) < TOO_SMALL_TO_SHOW) return '0.000';
  const rounded = Number(value.toPrecision(3));
  if (Math.abs(rounded) < E_NOTATION_STARTS) return String(rounded);
  // too big for the computer to print without e-notation: write the three digits and the zeros ourselves
  const [digits, power] = Math.abs(rounded).toExponential(2).split('e+');
  return `${rounded < 0 ? '-' : ''}${digits.replace('.', '')}${'0'.repeat(Number(power) - 2)}`;
}

/**
 * A number with two meaningful digits (or `digits` of them), written out in full however small it is:
 * 0.0000000012, 0.28, 3.8. For values where "how tiny" is the point.
 */
export function plainNumber(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return NO_VALUE;
  if (value === 0) return '0';
  const size = Math.abs(value);
  if (size >= 0.01) return short(Number(value.toPrecision(digits)));
  const decimals = Math.min(100, Math.ceil(-Math.log10(size)) + digits - 1);
  const text = value.toFixed(decimals).replace(/0+$/, ''); // 0.00010 -> 0.0001
  return text.endsWith('.') ? '0' : text; // too small to write out even with 100 decimals
}

/** The dash when there is no value (null, undefined, not finite); otherwise the value, formatted. */
export function orDash(value: number | null | undefined, format: (value: number) => string): string {
  return value === null || value === undefined || !Number.isFinite(value) ? NO_VALUE : format(value);
}

/** A number with three meaningful digits, or the dash when there is no value. */
export const shortOrDash = (value: number | null | undefined): string => orDash(value, short);

/** What a readout says, in words, where a value is not defined (it would divide by 0). */
export const NOT_DEFINED = 'not defined';

/** A number with three meaningful digits, or "not defined" in words when there is no value. */
export const shortOrNotDefined = (value: number | null | undefined): string =>
  value === null || value === undefined || !Number.isFinite(value) ? NOT_DEFINED : short(value);

/** A share as a whole percent: 0.256 -> "26%". */
export const percent = (share: number): string => `${Math.round(share * 100)}%`;

/** A share as a percent with one decimal: 0.2567 -> "25.7%". */
export const percentTo1 = (share: number): string => `${(share * 100).toFixed(1)}%`;

/**
 * Also one decimal, but rounded to a tenth of a percent first. Not the same as percentTo1:
 * for 400 of the shares 0, 0.0001, ..., 1 the last digit differs (0.0015 is "0.2%" here, "0.1%" there).
 */
export const percentRoundedTo1 = (share: number): string => `${(Math.round(share * 1000) / 10).toFixed(1)}%`;

/** A count with the right word: "1 tree", "3 trees". */
export const plural = (count: number, one: string, many: string): string => `${count} ${count === 1 ? one : many}`;
