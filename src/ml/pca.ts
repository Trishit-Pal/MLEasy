// Principal component analysis: the directions in which the data spreads most.
// Tested against scikit-learn's PCA and NumPy's eigh (tests/ml/pca.test.ts).

const MAX_SWEEPS = 60;

/**
 * Eigenvalues and eigenvectors of a symmetric matrix, by Jacobi rotations: the matrix is turned, two rows and
 * columns at a time, until everything outside the diagonal is zero. The diagonal then holds the eigenvalues.
 * Returns the values from big to small; vectors[i] is the unit vector that belongs to values[i].
 */
export function symmetricEigen(matrix: number[][]): { values: number[]; vectors: number[][] } {
  const n = matrix.length;
  const a = matrix.map((row) => row.slice());
  const v: number[][] = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (__, j) => (i === j ? 1 : 0))); // columns become the vectors

  for (let sweep = 0; sweep < MAX_SWEEPS; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-26) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        // the turn that makes a[p][q] zero
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k][p];
          const akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p][k];
          const aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k][p];
          const vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[j][j] - a[i][i]);
  return { values: order.map((i) => a[i][i]), vectors: order.map((i) => v.map((row) => row[i])) };
}

export type PcaModel = {
  /** the mean of every column */
  mean: number[];
  /** components[i]: the i-th direction, a vector of length 1. The first one has the biggest spread. */
  components: number[][];
  /** the variance (spread) of the data along each direction */
  variances: number[];
  /** each variance as a share of the total */
  ratios: number[];
};

/** Finds the directions of the biggest spread of the rows (each row is one example, each column one input). */
export function pca(rows: number[][]): PcaModel {
  const n = rows.length;
  if (n === 0) return { mean: [], components: [], variances: [], ratios: [] };
  const columns = rows[0].length;
  const mean = Array.from({ length: columns }, (_, j) => rows.reduce((sum, row) => sum + row[j], 0) / n);
  // the covariance matrix: how much every pair of columns rises and falls together
  const covariance = Array.from({ length: columns }, (_, i) =>
    Array.from({ length: columns }, (__, j) => (n < 2 ? 0 : rows.reduce((sum, row) => sum + (row[i] - mean[i]) * (row[j] - mean[j]), 0) / (n - 1))),
  );
  const { values, vectors } = symmetricEigen(covariance);
  const variances = values.map((value) => Math.max(0, value));
  const total = variances.reduce((sum, value) => sum + value, 0);
  // an arrow and its opposite describe the same direction: choose the one whose biggest part is positive
  const components = vectors.map((vector) => {
    const biggest = vector.reduce((best, value) => (Math.abs(value) > Math.abs(best) ? value : best), 0);
    return biggest < 0 ? vector.map((value) => -value) : vector;
  });
  return { mean, components, variances, ratios: variances.map((value) => (total > 0 ? value / total : 0)) };
}

/** The new coordinates of the rows: how far each row lies along each of the first `dims` directions, seen from the mean. */
export function project(rows: number[][], model: PcaModel, dims = model.components.length): number[][] {
  const kept = model.components.slice(0, Math.max(0, Math.min(model.components.length, Math.round(dims))));
  return rows.map((row) => kept.map((component) => component.reduce((sum, part, j) => sum + part * (row[j] - model.mean[j]), 0)));
}

/** Back to the old coordinates: start at the mean and walk along each kept direction by its new coordinate. */
export function reconstruct(projected: number[][], model: PcaModel): number[][] {
  return projected.map((coordinates) => model.mean.map((mean, j) => coordinates.reduce((sum, value, i) => sum + value * model.components[i][j], mean)));
}
