import { describe, expect, test } from 'vitest';
import fixture from '../fixtures/statistics.json';
import { INITIAL, SHAPES, STUDENTS, reduce, view, type Action, type ShapeId, type State } from '../../src/playgrounds/correlationState';

const after = (...actions: Action[]): State => actions.reduce(reduce, INITIAL);
const DIGITS = 9;

describe('the playground "Two lists together"', () => {
  test('starts with the 5 students of the lesson; covariance and correlation agree with NumPy, pandas and SciPy', () => {
    const ref = fixture.students;
    expect(INITIAL.points.map((p) => p.x)).toEqual(ref.xs);
    expect(INITIAL.points.map((p) => p.y)).toEqual(ref.ys);
    const v = view(INITIAL);
    expect(v.covariance).toBeCloseTo(ref.covariance!, DIGITS);
    expect(v.correlation).toBeCloseTo(ref.correlation!, DIGITS);
    expect(v.message).toBeNull();
  });

  test.each(Object.keys(SHAPES) as ShapeId[])('the ready-made shape "%s" agrees with the fixture', (shape) => {
    const ref = fixture.shapes[shape];
    const state = after({ type: 'useShape', shape });
    expect(state.points.map((p) => p.x)).toEqual(ref.xs);
    expect(state.points.map((p) => p.y)).toEqual(ref.ys);
    const v = view(state);
    expect(v.covariance).toBeCloseTo(ref.covariance!, DIGITS);
    expect(v.correlation).toBeCloseTo(ref.correlation!, DIGITS);
  });

  test('the four shapes: rising near 1, falling near -1, the cloud near 0, and the curve exactly 0 although it has a clear pattern', () => {
    const r = (shape: ShapeId) => view(after({ type: 'useShape', shape })).correlation!;
    expect(r('rising')).toBeGreaterThan(0.95);
    expect(r('falling')).toBeLessThan(-0.95);
    expect(Math.abs(r('cloud'))).toBeLessThan(0.1);
    expect(r('curve')).toBe(0);
  });

  test('a dragged point stays inside the axes and is kept to one decimal; a move that is not a number changes nothing', () => {
    const state = after({ type: 'movePoint', index: 0, p: { x: 3.456, y: 500 } });
    expect(state.points[0]).toEqual({ x: 3.5, y: 100 });
    expect(after({ type: 'movePoint', index: 0, p: { x: Number.NaN, y: 5 } })).toEqual(INITIAL);
    expect(after({ type: 'movePoint', index: 9, p: { x: 1, y: 5 } })).toEqual(INITIAL);
    expect(after({ type: 'movePoint', index: 0, p: { x: 2, y: Number.POSITIVE_INFINITY } })).toEqual(INITIAL);
  });

  test('no action changes the first state, the students or a ready-made shape (all are shared)', () => {
    const freezeAll = (points: { x: number; y: number }[]) => {
      for (const p of points) Object.freeze(p);
      Object.freeze(points);
    };
    Object.freeze(INITIAL);
    freezeAll(STUDENTS);
    for (const shape of Object.values(SHAPES)) freezeAll(shape.points);
    const actions: Action[] = [
      { type: 'movePoint', index: 0, p: { x: 3, y: 40 } },
      ...(Object.keys(SHAPES) as ShapeId[]).map((shape): Action => ({ type: 'useShape', shape })),
      { type: 'reset' },
    ];
    for (const action of actions) expect(() => view(reduce(INITIAL, action))).not.toThrow();
    for (const shape of Object.keys(SHAPES) as ShapeId[]) {
      expect(() => reduce(after({ type: 'useShape', shape }), { type: 'movePoint', index: 2, p: { x: 1, y: 1 } })).not.toThrow();
    }
    expect(STUDENTS.map((p) => p.y)).toEqual([50, 70, 80, 70, 80]);
  });

  test('the student with 5 hours dragged down to a score of 30 makes both tiles fall (step 2 of "Try this")', () => {
    const v = view(after({ type: 'movePoint', index: 4, p: { x: 5, y: 30 } }));
    expect(v.covariance).toBeCloseTo(-10, 12);
    expect(v.correlation!).toBeLessThan(0);
  });

  test('an unknown shape changes nothing, and reset brings back the students', () => {
    expect(reduce(INITIAL, { type: 'useShape', shape: 'spiral' as ShapeId })).toEqual(INITIAL);
    expect(reduce(after({ type: 'useShape', shape: 'cloud' }), { type: 'reset' })).toEqual(INITIAL);
  });

  test('the drawing data come from view(): the points of the state, and the two means as lines through the cloud', () => {
    const v = view(INITIAL);
    expect(v.points).toEqual(STUDENTS);
    expect(v.paths.map((p) => p.id)).toEqual(['mean-x', 'mean-y']);
    expect(v.paths[0].points.every((p) => p.x === 3)).toBe(true);
    expect(v.paths[1].points.every((p) => p.y === 70)).toBe(true);
  });
});

describe('data at the edge (Review Focus 3)', () => {
  const allTo = (p: { x: number; y: number }) => after(...INITIAL.points.map((_, index): Action => ({ type: 'movePoint', index, p: { x: index + 1, y: p.y } })));

  test('all points at the same score: the covariance is 0, the correlation is not defined, and the message says so in words', () => {
    const v = view(allTo({ x: 0, y: 60 }));
    expect(v.covariance).toBe(0);
    expect(v.correlation).toBeNull();
    expect(v.message?.text).toContain('not defined');
    expect(v.message?.text).toContain('same score');
  });

  test('all points at the same hours: the correlation is not defined', () => {
    const v = view(after(...INITIAL.points.map((p, index): Action => ({ type: 'movePoint', index, p: { x: 4, y: p.y } }))));
    expect(v.correlation).toBeNull();
    expect(v.message?.text).toContain('same hours');
    expect(v.paths.flatMap((p) => p.points).every((q) => Number.isFinite(q.x) && Number.isFinite(q.y))).toBe(true);
  });
});
