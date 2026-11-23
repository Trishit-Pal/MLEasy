import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, test } from 'vitest';
import { BASELINE, CURVES, INITIAL, LEAK, MODELS, TEST, reduce, view, type Action, type State } from '../../src/playgrounds/projectState';

const PRINTOUT = readFileSync(join(__dirname, '..', '..', 'python', 'full-project', 'project.out.txt'), 'utf8');

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}

/** The four numbers and the two metrics that project.py printed for one threshold. */
function printed(threshold: string) {
  const counts = PRINTOUT.match(
    new RegExp(`threshold ${threshold}: true positives = (\\d+), false positives = (\\d+), false negatives = (\\d+), true negatives = (\\d+)\\n  precision ([\\d.]+), recall ([\\d.]+)`),
  );
  if (!counts) throw new Error(`no printout for threshold ${threshold}`);
  const [tp, fp, fn, tn, precision, recall] = counts.slice(1).map(Number);
  return { table: { tp, fp, fn, tn }, precision, recall };
}

describe('the saved results of the Python run', () => {
  test('are read without NaN: every score is a finite share between 0 and 1', () => {
    const scores = [BASELINE, ...MODELS.flatMap((m) => [...m.folds, m.mean]), ...LEAK.with, ...LEAK.without, TEST.accuracy, TEST.baseline];
    expect(scores.every((s) => Number.isFinite(s) && s >= 0 && s <= 1)).toBe(true);
    expect(MODELS.map((m) => m.name)).toEqual(['logistic regression', 'random forest', 'gradient boosting']);
    expect(MODELS.every((m) => m.folds.length === 5)).toBe(true);
  });

  test('hold one chance and one real answer (0 or 1) for each of the 500 test rows', () => {
    expect(TEST.rows).toBe(500);
    expect(TEST.chances).toHaveLength(500);
    expect(TEST.labels).toHaveLength(500);
    expect(TEST.chances.every((c) => Number.isFinite(c) && c >= 0 && c <= 1)).toBe(true);
    expect(TEST.labels.every((y) => y === 0 || y === 1)).toBe(true);
  });

  test('the mean of each model is the mean of its five folds, as printed by Python', () => {
    for (const model of MODELS) {
      const line = PRINTOUT.split('\n').find((l) => l.trim().startsWith(model.name))!;
      expect(line).toContain(`mean ${model.mean.toFixed(3)}`);
    }
  });
});

describe('the confusion matrix for a threshold', () => {
  test('at 0.5 is exactly the one Python printed, with the same precision and recall', () => {
    const shown = view(INITIAL);
    const python = printed('0.5');
    expect(shown.table).toEqual(python.table);
    expect(shown.precision!.toFixed(3)).toBe(python.precision.toFixed(3));
    expect(shown.recall!.toFixed(3)).toBe(python.recall.toFixed(3));
  });

  test('at 0.3 is also the one Python printed', () => {
    expect(view(after({ type: 'setThreshold', threshold: 0.3 })).table).toEqual(printed('0.3').table);
  });

  test('the four numbers always add up to the number of test rows', () => {
    for (let threshold = 0; threshold <= 1.0001; threshold += 0.01) {
      const { tp, fp, fn, tn } = view(after({ type: 'setThreshold', threshold })).table;
      expect(tp + fp + fn + tn).toBe(TEST.rows);
    }
  });

  test('a lower threshold finds more of the customers who leave, but with more false alarms', () => {
    const low = view(after({ type: 'setThreshold', threshold: 0.2 }));
    const high = view(after({ type: 'setThreshold', threshold: 0.7 }));
    expect(low.recall!).toBeGreaterThan(high.recall!);
    expect(low.table.fp).toBeGreaterThan(high.table.fp);
  });

  test('at both ends of the slider every metric is a finite number or has no value, never NaN', () => {
    for (const threshold of [0, 1]) {
      const shown = view(after({ type: 'setThreshold', threshold }));
      for (const value of [shown.precision, shown.recall, shown.accuracy]) {
        expect(value === null || Number.isFinite(value)).toBe(true);
      }
    }
    const everyone = view(after({ type: 'setThreshold', threshold: 0 }));
    expect(everyone.recall).toBe(1);
    expect(everyone.table.tn + everyone.table.fn).toBe(0);
  });
});

describe('the precision and recall curves', () => {
  test('have only finite points with the threshold between 0 and 1', () => {
    for (const curve of [CURVES.precision, CURVES.recall]) {
      expect(curve.length).toBeGreaterThan(50);
      expect(curve.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1)).toBe(true);
    }
  });
});

describe('the controls', () => {
  test('start on the cross-validation scores with threshold 0.5', () => {
    expect(INITIAL).toEqual({ show: 'models', threshold: 0.5 });
  });

  test('switch between the three views', () => {
    expect(after({ type: 'show', show: 'mistakes' }).show).toBe('mistakes');
    expect(after({ type: 'show', show: 'leak' }).show).toBe('leak');
  });

  test('keep the threshold between 0 and 1 and ignore a value that is not a number', () => {
    expect(after({ type: 'setThreshold', threshold: 1.7 }).threshold).toBe(1);
    expect(after({ type: 'setThreshold', threshold: -3 }).threshold).toBe(0);
    expect(after({ type: 'setThreshold', threshold: 0.4 }, { type: 'setThreshold', threshold: Number.NaN }).threshold).toBe(0.4);
  });

  test('Reset brings back the start', () => {
    expect(after({ type: 'show', show: 'leak' }, { type: 'setThreshold', threshold: 0.2 }, { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('the leaking column', () => {
  test('makes the forest look far better than it is', () => {
    expect(LEAK.withMean).toBeGreaterThan(LEAK.withoutMean + 0.1);
    expect(LEAK.without).toEqual(MODELS.find((m) => m.name === 'random forest')!.folds);
  });
});
