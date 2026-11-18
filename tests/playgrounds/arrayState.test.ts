import { describe, expect, test } from 'vitest';
import { INITIAL, OPERATIONS, reduce, view, type Action, type OperationId, type State } from '../../src/playgrounds/arrayState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const withOp = (op: OperationId) => view(after({ type: 'setOperation', op }));

describe('the array calculator', () => {
  test('starts with two arrays of five whole numbers', () => {
    expect(INITIAL.a).toEqual([1, 4, 2, 6, 3]);
    expect(INITIAL.b).toEqual([2, 1, 5, 2, 4]);
  });

  test.each([
    ['add', 'a + b', '[3 5 7 8 7]'],
    ['subtract', 'a - b', '[-1  3 -3  4 -1]'],
    ['multiply', 'a * b', '[ 2  4 10 12 12]'],
    ['scale', 'a * 2', '[ 2  8  4 12  6]'],
    ['dot', 'a @ b', '40'],
    ['sum', 'a.sum()', '16'],
    ['mean', 'a.mean()', '3.2'],
    ['max', 'a.max()', '6'],
    ['compare', 'a > 3', '[False  True False  True False]'],
    ['filter', 'a[a > 3]', '[4 6]'],
  ] as const)('%s: the NumPy code %s gives %s', (op, code, text) => {
    const v = withOp(op);
    expect(v.code).toBe(code);
    expect(v.resultText).toBe(text);
  });

  test('every operation has a name and a one-sentence explanation', () => {
    for (const op of Object.values(OPERATIONS)) {
      expect(op.label.length).toBeGreaterThan(3);
      expect(op.explain.length).toBeGreaterThan(10);
    }
  });

  test('operations that give one value per position draw a result bar for each position', () => {
    expect(withOp('add').resultBars).toEqual([3, 5, 7, 8, 7]);
    expect(withOp('compare').resultBars).toEqual([0, 1, 0, 1, 0]); // True is drawn as 1, False as 0
  });

  test('operations that give a single number, or a shorter array, draw no result bars', () => {
    expect(withOp('dot').resultBars).toBeNull();
    expect(withOp('mean').resultBars).toBeNull();
    expect(withOp('filter').resultBars).toBeNull();
  });

  test('only operations that use b say so', () => {
    expect(withOp('add').usesB).toBe(true);
    expect(withOp('scale').usesB).toBe(false);
    expect(withOp('filter').usesB).toBe(false);
  });

  test('changing a number changes the result', () => {
    const v = view(after({ type: 'setValue', array: 'a', index: 0, value: 9 }));
    expect(v.resultText).toBe('[11  5  7  8  7]'); // NumPy lines the numbers up by padding them to the same width
  });

  test('numbers are kept as whole numbers between -9 and 9, and anything that is not a number becomes 0', () => {
    const set = (value: number) => after({ type: 'setValue', array: 'b', index: 2, value }).b[2];
    expect(set(99)).toBe(9);
    expect(set(-99)).toBe(-9);
    expect(set(2.7)).toBe(3);
    expect(set(NaN)).toBe(0);
  });

  test('an index outside the array is ignored', () => {
    expect(after({ type: 'setValue', array: 'a', index: 7, value: 5 })).toEqual(INITIAL);
  });

  test('a filter that keeps nothing gives an empty array, and its mean is never NaN', () => {
    const allSmall = after(
      ...[0, 1, 2, 3, 4].map((index) => ({ type: 'setValue', array: 'a', index, value: 1 }) as Action),
      { type: 'setOperation', op: 'filter' },
    );
    expect(view(allSmall).resultText).toBe('[]');
    expect(view(reduce(allSmall, { type: 'setOperation', op: 'mean' })).resultText).toBe('1.0'); // NumPy prints the mean of whole numbers as a decimal
  });

  test('"new numbers" gives other whole numbers in range, and the same button press always gives the same ones', () => {
    const once = after({ type: 'shuffle' });
    expect(once.a).not.toEqual(INITIAL.a);
    expect([...once.a, ...once.b].every((v) => Number.isInteger(v) && v >= 0 && v <= 9)).toBe(true);
    expect(after({ type: 'shuffle' })).toEqual(once);
  });

  test('reset brings back the first state', () => {
    expect(reduce(after({ type: 'shuffle' }, { type: 'setOperation', op: 'dot' }), { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('the mean is printed the way NumPy prints it', () => {
  const meanOf = (values: number[]) => view({ ...INITIAL, a: values, op: 'mean' }).resultText;

  test('a mean is always a decimal number: 3.2, and 3.0 (not 3) when it happens to be whole', () => {
    expect(meanOf([1, 4, 2, 6, 3])).toBe('3.2');
    expect(meanOf([3, 3, 3, 3, 3])).toBe('3.0');
    expect(meanOf([-1, -1, -1, -1, -1])).toBe('-1.0');
  });

  test('a sum, a largest value and a dot product stay whole numbers', () => {
    expect(view({ ...INITIAL, op: 'sum' }).resultText).toBe('16');
    expect(view({ ...INITIAL, op: 'max' }).resultText).toBe('6');
    expect(view({ ...INITIAL, op: 'dot' }).resultText).toBe('40');
  });
});
