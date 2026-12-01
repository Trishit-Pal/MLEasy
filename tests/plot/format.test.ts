import { describe, expect, test } from 'vitest';
import { NOT_DEFINED, NO_VALUE, orDash, percent, percentRoundedTo1, percentTo1, plainNumber, plural, short, shortOrDash, shortOrNotDefined } from '../../src/components/plot/format';

describe('short numbers for readouts', () => {
  test.each([
    [7.9788, '7.98'],
    [11.166, '11.2'],
    [0.05132, '0.0513'],
    [1234.5, '1230'],
    [-3.14159, '-3.14'],
    [0, '0'],
    [25, '25'],
  ])('%d is shown as %s', (value, text) => {
    expect(short(value)).toBe(text);
  });

  test('a very small number is shown as 0.000, never in "e" notation a beginner cannot read', () => {
    expect(short(5.09e-9)).toBe('0.000');
    expect(short(-2e-7)).toBe('0.000');
    expect(short(0.00049)).toBe('0.000');
  });

  test('small numbers that still matter keep their digits', () => {
    expect(short(0.00123)).toBe('0.00123');
    expect(short(0.0005)).toBe('0.0005');
  });

  test('a very large number is written out in full', () => {
    expect(short(123456789)).toBe('123000000');
    expect(short(1.5e21)).not.toContain('e');
  });

  test('something that is not a number is shown as a dash', () => {
    expect(short(NaN)).toBe('—');
    expect(short(Infinity)).toBe('—');
  });
});

describe('plainNumber with a value too small to write out', () => {
  test('never ends in a bare decimal point', () => {
    expect(plainNumber(1e-150)).toBe('0');
    expect(plainNumber(-1e-150)).toBe('0');
    expect(plainNumber(1.2e-9)).toBe('0.0000000012');
  });
});

describe('plainNumber with a chosen number of digits', () => {
  test('three digits keep a small rise exact enough for "rise ÷ run" to add up', () => {
    expect(plainNumber(0.000301, 3)).toBe('0.000301');
    expect(plainNumber(0.0001, 3)).toBe('0.0001');
    expect(plainNumber(-0.000299, 3)).toBe('-0.000299');
    expect(plainNumber(0.0201, 3)).toBe('0.0201');
    expect(plainNumber(3, 3)).toBe('3');
  });

  test('two digits stay the default', () => {
    expect(plainNumber(0.000301)).toBe('0.0003');
  });
});

describe('short numbers that are huge', () => {
  test('three digits and then zeros, not the noise digits of the computer', () => {
    expect(short(2.05e32)).toBe('205' + '0'.repeat(30));
    expect(short(-1.014e25)).toBe('-101' + '0'.repeat(23));
    expect(short(1234567)).toBe('1230000');
  });
});

// shares from 0 to 1 in steps of 0.0001, and a few outside that range
const SHARES = [...Array.from({ length: 10001 }, (_, i) => i / 10000), -0.5, -0.0004, -0.00049, 1.0015, 2.5];

describe('percent texts', () => {
  test('percent is a whole percent', () => {
    expect(percent(0.256)).toBe('26%');
    expect(percent(0)).toBe('0%');
    expect(percent(1)).toBe('100%');
    for (const share of SHARES) expect(percent(share)).toBe(`${Math.round(share * 100)}%`);
  });

  test('percentTo1 writes share × 100 with one decimal', () => {
    expect(percentTo1(0.2567)).toBe('25.7%');
    for (const share of SHARES) expect(percentTo1(share)).toBe(`${(share * 100).toFixed(1)}%`);
  });

  test('percentRoundedTo1 rounds to a tenth of a percent first, then writes one decimal', () => {
    expect(percentRoundedTo1(0.2567)).toBe('25.7%');
    for (const share of SHARES) expect(percentRoundedTo1(share)).toBe(`${(Math.round(share * 1000) / 10).toFixed(1)}%`);
  });

  test('the two one-decimal forms differ in the last digit for some shares, so both are kept', () => {
    expect(percentTo1(0.0015)).toBe('0.1%');
    expect(percentRoundedTo1(0.0015)).toBe('0.2%');
    expect(SHARES.filter((share) => percentTo1(share) !== percentRoundedTo1(share))).toHaveLength(400);
  });
});

describe('a count with the right word', () => {
  test('one takes the singular, every other count the plural', () => {
    expect(plural(1, 'tree', 'trees')).toBe('1 tree');
    expect(plural(0, 'tree', 'trees')).toBe('0 trees');
    expect(plural(3, 'leaf', 'leaves')).toBe('3 leaves');
    expect(plural(1, 'tree votes', 'trees vote')).toBe('1 tree votes');
  });
});

describe('a dash for a missing value', () => {
  test('the dash is the one that short() shows', () => {
    expect(NO_VALUE).toBe('—');
    expect(short(NaN)).toBe(NO_VALUE);
  });

  test('orDash shows the dash for null, undefined and numbers that are not finite', () => {
    const three = (value: number) => value.toFixed(3);
    expect(orDash(null, three)).toBe(NO_VALUE);
    expect(orDash(undefined, three)).toBe(NO_VALUE);
    expect(orDash(NaN, three)).toBe(NO_VALUE);
    expect(orDash(Infinity, three)).toBe(NO_VALUE);
    expect(orDash(-Infinity, three)).toBe(NO_VALUE);
  });

  test('orDash formats every finite number, zero included', () => {
    const three = (value: number) => value.toFixed(3);
    expect(orDash(0, three)).toBe('0.000');
    expect(orDash(0.81234, three)).toBe('0.812');
    expect(orDash(-2.5, short)).toBe('-2.5');
  });

  test('shortOrDash is the dash when there is no value, and the short number otherwise', () => {
    expect(shortOrDash(null)).toBe(NO_VALUE);
    expect(shortOrDash(NaN)).toBe(NO_VALUE);
    expect(shortOrDash(0)).toBe('0');
    expect(shortOrDash(0.81234)).toBe('0.812');
    expect(shortOrDash(1234.5)).toBe('1230');
  });

  test('shortOrNotDefined says "not defined" in words when there is no value, and the short number otherwise', () => {
    expect(NOT_DEFINED).toBe('not defined');
    expect(shortOrNotDefined(null)).toBe('not defined');
    expect(shortOrNotDefined(NaN)).toBe('not defined');
    expect(shortOrNotDefined(Infinity)).toBe('not defined');
    expect(shortOrNotDefined(0)).toBe('0');
    expect(shortOrNotDefined(0.85653)).toBe('0.857');
  });
});
