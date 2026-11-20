const TOO_SMALL_TO_SHOW = 0.0005;
const E_NOTATION_STARTS = 1e21; // from here on JavaScript would print "1.5e+21"
const NO_VALUE = '—';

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
