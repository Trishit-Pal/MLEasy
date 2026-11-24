import { describe, expect, test } from 'vitest';
import { INITIAL, reduce, view, type Action, type State } from '../../src/playgrounds/chanceState';

const chanceAfter = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);

describe('the coin and die playground', () => {
  test('starts with 100 coin throws and shows the share of heads after every throw', () => {
    const v = view(INITIAL);
    expect(v.running).toHaveLength(100);
    expect(v.running[0].x).toBe(1);
    expect(v.running[99].y).toBe(v.shareNow);
    expect(v.truth).toBe(0.5);
    expect(v.hits + v.counts[0].count).toBe(100); // heads + tails
  });

  test('for a die it watches the share of sixes, whose true chance is one sixth', () => {
    const v = view(chanceAfter({ type: 'setKind', kind: 'die' }));
    expect(v.truth).toBeCloseTo(1 / 6, 12);
    expect(v.counts).toHaveLength(6);
    expect(v.counts.reduce((sum, c) => sum + c.count, 0)).toBe(100);
    expect(v.hits).toBe(v.counts[5].count);
  });

  test('more throws bring the share closer to the true chance', () => {
    const few = view(chanceAfter({ type: 'setThrows', throws: 10 }));
    const many = view(chanceAfter({ type: 'setThrows', throws: 2000 }));
    expect(Math.abs(many.shareNow - 0.5)).toBeLessThan(0.05);
    expect(many.running).toHaveLength(2000);
    expect(few.running).toHaveLength(10);
  });

  test('"throw again" gives new throws', () => {
    expect(view(chanceAfter({ type: 'again' })).running).not.toEqual(view(INITIAL).running);
  });

  test('the number of throws stays between 1 and 2000', () => {
    expect(chanceAfter({ type: 'setThrows', throws: 0 }).throws).toBe(1);
    expect(chanceAfter({ type: 'setThrows', throws: 99999 }).throws).toBe(2000);
    expect(view(chanceAfter({ type: 'setThrows', throws: 0 })).running).toHaveLength(1);
  });
});
