// Small vector and matrix helpers for the "Vectors and matrices" lesson.
// Vectors with two numbers are { x, y } so they can be drawn. Matrices are lists of rows.

import type { Vec2 } from './surfaces';

export function add(a: Vec2, b: Vec2): Vec2 {
  return { x: a.x + b.x, y: a.y + b.y };
}

export function subtract(a: Vec2, b: Vec2): Vec2 {
  return { x: a.x - b.x, y: a.y - b.y };
}

/** Multiply every number of the vector by the same number. */
export function scale(a: Vec2, factor: number): Vec2 {
  return { x: a.x * factor, y: a.y * factor };
}

/** Multiply matching numbers and add the results. */
export function dot(a: Vec2, b: Vec2): number {
  return a.x * b.x + a.y * b.y;
}

/** How long the arrow is (Pythagoras). */
export function length(a: Vec2): number {
  return Math.hypot(a.x, a.y);
}

/** The angle between two arrows, in degrees from 0 to 180. Null when one of them has length 0. */
export function angleBetween(a: Vec2, b: Vec2): number | null {
  const lengths = length(a) * length(b);
  if (lengths === 0) return null;
  const cosine = Math.min(1, Math.max(-1, dot(a, b) / lengths)); // rounding must not push it past 1 or -1
  return (Math.acos(cosine) * 180) / Math.PI;
}

/** Matrix times vector: one number for each row, the dot product of that row with the vector. */
export function matVec(matrix: number[][], vector: number[]): number[] {
  return matrix.map((row) => row.reduce((sum, value, i) => sum + value * vector[i], 0));
}

/** Matrix times matrix: entry (i, j) is the dot product of row i of the first with column j of the second. */
export function matMul(a: number[][], b: number[][]): number[][] {
  return a.map((row) => b[0].map((_, j) => row.reduce((sum, value, k) => sum + value * b[k][j], 0)));
}

/** Rows become columns. */
export function transpose(matrix: number[][]): number[][] {
  return matrix[0].map((_, j) => matrix.map((row) => row[j]));
}

/** For a 2 by 2 matrix: how much it scales areas. 0 means it squashes everything onto a line. */
export function determinant(matrix: number[][]): number {
  return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0];
}
