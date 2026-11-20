import { describe, expect, test } from 'vitest';
import { plainNumber, short } from '../../src/components/plot/format';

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
