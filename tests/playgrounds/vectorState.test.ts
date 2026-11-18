import { describe, expect, test } from 'vitest';
import { add, angleBetween, determinant, dot, length, matMul, matVec, scale, subtract, transpose } from '../../src/ml/linalg';
import { INITIAL, PRESETS, SHAPE, reduce, view, type Action, type State } from '../../src/playgrounds/vectorState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}

describe('vector maths', () => {
  test('adding, subtracting and scaling work on each number separately', () => {
    expect(add({ x: 1, y: 2 }, { x: 3, y: -1 })).toEqual({ x: 4, y: 1 });
    expect(subtract({ x: 1, y: 2 }, { x: 3, y: -1 })).toEqual({ x: -2, y: 3 });
    expect(scale({ x: 1, y: -2 }, 3)).toEqual({ x: 3, y: -6 });
  });

  test('the length of (3, 4) is 5', () => {
    expect(length({ x: 3, y: 4 })).toBe(5);
    expect(length({ x: 0, y: 0 })).toBe(0);
  });

  test('the dot product multiplies matching numbers and adds them up', () => {
    expect(dot({ x: 1, y: 2 }, { x: 3, y: 4 })).toBe(11);
    expect(dot({ x: 2, y: 0 }, { x: 0, y: 5 })).toBe(0); // at right angles
    expect(dot({ x: 1, y: 1 }, { x: -1, y: -1 })).toBe(-2); // opposite directions
  });

  test('the angle between two vectors is given in degrees', () => {
    expect(angleBetween({ x: 1, y: 0 }, { x: 0, y: 1 })).toBeCloseTo(90, 10);
    expect(angleBetween({ x: 1, y: 0 }, { x: 5, y: 0 })).toBeCloseTo(0, 10);
    expect(angleBetween({ x: 1, y: 0 }, { x: -2, y: 0 })).toBeCloseTo(180, 10);
    expect(angleBetween({ x: 1, y: 1 }, { x: 1, y: 0 })).toBeCloseTo(45, 10);
  });

  test('a vector of length zero has no direction, so there is no angle', () => {
    expect(angleBetween({ x: 0, y: 0 }, { x: 1, y: 0 })).toBeNull();
  });

  test('rounding can never push the angle calculation outside its valid range', () => {
    const almostSame = angleBetween({ x: 0.1, y: 0.3 }, { x: 0.2, y: 0.6 });
    expect(almostSame).not.toBeNaN();
    expect(almostSame).toBeCloseTo(0, 5);
  });
});

describe('matrix maths', () => {
  const m = [
    [1, 2],
    [3, 4],
  ];

  test('a matrix times a vector takes the dot product of each row with the vector', () => {
    expect(matVec(m, [5, 6])).toEqual([17, 39]);
    expect(matVec([[1, 2], [3, 4], [5, 6]], [10, 1])).toEqual([12, 34, 56]);
  });

  test('a matrix times a matrix', () => {
    expect(matMul(m, [[5, 6], [7, 8]])).toEqual([[19, 22], [43, 50]]);
  });

  test('the order of matrix multiplication matters', () => {
    expect(matMul([[5, 6], [7, 8]], m)).toEqual([[23, 34], [31, 46]]);
  });

  test('the transpose swaps rows and columns', () => {
    expect(transpose([[1, 2, 3], [4, 5, 6]])).toEqual([[1, 4], [2, 5], [3, 6]]);
  });

  test('the determinant of a 2 by 2 matrix', () => {
    expect(determinant(m)).toBe(-2);
    expect(determinant([[1, 0], [0, 1]])).toBe(1);
    expect(determinant([[2, 4], [1, 2]])).toBe(0);
  });
});

describe('the vector playground', () => {
  test('shows the sum, the lengths, the dot product and the angle of the two vectors', () => {
    const v = view(INITIAL);
    expect(v.sum).toEqual(add(INITIAL.a, INITIAL.b));
    expect(v.lengthA).toBeCloseTo(length(INITIAL.a), 12);
    expect(v.dot).toBe(dot(INITIAL.a, INITIAL.b));
    expect(v.angle).not.toBeNull();
  });

  test('describes the dot product in words', () => {
    const facing = (a: { x: number; y: number }, b: { x: number; y: number }) =>
      view(after({ type: 'moveA', p: a }, { type: 'moveB', p: b })).facing;
    expect(facing({ x: 2, y: 1 }, { x: 3, y: 1 })).toBe('same');
    expect(facing({ x: 2, y: 0 }, { x: 0, y: 3 })).toBe('right-angle');
    expect(facing({ x: 2, y: 1 }, { x: -3, y: -1 })).toBe('opposite');
  });

  test('a vector dragged onto the origin gives no angle and no error', () => {
    const v = view(after({ type: 'moveA', p: { x: 0, y: 0 } }));
    expect(v.angle).toBeNull();
    expect(v.lengthA).toBe(0);
    expect(Number.isFinite(v.dot)).toBe(true);
  });

  test('vectors are snapped to one decimal and kept inside the graph', () => {
    expect(after({ type: 'moveA', p: { x: 1.2345, y: -2.6789 } }).a).toEqual({ x: 1.2, y: -2.7 });
    expect(after({ type: 'moveB', p: { x: 99, y: -99 } }).b).toEqual({ x: 5, y: -5 });
  });
});

describe('the matrix playground', () => {
  test('the identity matrix leaves the shape where it is', () => {
    const v = view(after({ type: 'setMode', mode: 'matrix' }, { type: 'setPreset', preset: 'identity' }));
    expect(v.transformed).toEqual(SHAPE);
    expect(v.determinant).toBe(1);
  });

  test('every preset is a 2 by 2 matrix, and "scale" doubles every point', () => {
    for (const preset of Object.values(PRESETS)) {
      expect(preset.matrix).toHaveLength(2);
      expect(preset.matrix.every((row) => row.length === 2)).toBe(true);
    }
    const v = view(after({ type: 'setPreset', preset: 'scale' }));
    expect(v.transformed).toEqual(SHAPE.map((p) => ({ x: 2 * p.x, y: 2 * p.y })));
  });

  test('the two arrows show where (1, 0) and (0, 1) land: the columns of the matrix', () => {
    const v = view(after({ type: 'setCell', row: 0, column: 0, value: 1.5 }, { type: 'setCell', row: 1, column: 0, value: -0.5 }, { type: 'setCell', row: 0, column: 1, value: 0.3 }));
    expect(v.firstColumn).toEqual({ x: 1.5, y: -0.5 });
    expect(v.secondColumn.x).toBe(0.3);
  });

  test('a matrix with determinant 0 squashes the shape flat, and the page can say so', () => {
    const v = view(after({ type: 'setPreset', preset: 'squash' }));
    expect(v.determinant).toBe(0);
    expect(v.isFlat).toBe(true);
    expect(view(after({ type: 'setPreset', preset: 'rotate' })).isFlat).toBe(false);
  });

  test('changing one cell keeps the other three', () => {
    const state = after({ type: 'setPreset', preset: 'identity' }, { type: 'setCell', row: 0, column: 1, value: 0.7 });
    expect(state.matrix).toEqual([[1, 0.7], [0, 1]]);
  });

  test('reset brings back the first state', () => {
    expect(reduce(after({ type: 'setMode', mode: 'matrix' }, { type: 'setPreset', preset: 'shear' }), { type: 'reset' })).toEqual(INITIAL);
  });
});
