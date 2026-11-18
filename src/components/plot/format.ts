const TOO_SMALL_TO_SHOW = 0.0005;
const E_NOTATION_STARTS = 1e21; // from here on JavaScript would print "1.5e+21"

/**
 * A number with three meaningful digits: 7.98, 11.2, 0.0513, 1230.
 * Never uses "e" notation, which a beginner cannot read: tiny numbers become 0.000.
 * Something that is not a number becomes a dash.
 */
export function short(value: number): string {
  if (!Number.isFinite(value)) return '—';
  if (value === 0) return '0';
  if (Math.abs(value) < TOO_SMALL_TO_SHOW) return '0.000';
  const rounded = Number(value.toPrecision(3));
  return Math.abs(rounded) >= E_NOTATION_STARTS ? BigInt(rounded).toString() : String(rounded);
}
