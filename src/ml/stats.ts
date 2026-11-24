// Small statistics shared by the algorithms.

/** The average of the values, added from left to right. An empty list gives NaN: every caller checks for that itself. */
export const mean = (values: number[]): number => values.reduce((sum, v) => sum + v, 0) / values.length;
