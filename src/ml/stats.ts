// Small statistics shared by the algorithms.

/** The average of the values, added from left to right. An empty list gives NaN: every caller checks for that itself. */
export const mean = (values: number[]): number => values.reduce((sum, v) => sum + v, 0) / values.length;

/** The squared distance between every two rows: distances[i][j]. */
export function squaredDistances(rows: number[][]): number[][] {
  // squares are written as plain multiplications: the power operator can differ in its last digit between slow and optimised
  // code, and t-SNE magnifies that until the same seed gives another picture
  return rows.map((a) => rows.map((b) => a.reduce((sum, value, k) => sum + (value - b[k]) * (value - b[k]), 0)));
}
