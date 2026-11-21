import { describe, expect, test } from 'vitest';
import cloud3d from '../../src/data/datasets/cloud3d.json';
import { CLUSTER_DATASETS, type ClusterDatasetId } from '../../src/ml/clusterData';
import { pca, project, reconstruct, symmetricEigen } from '../../src/ml/pca';
import fixture from '../fixtures/unsupervised.json';

const dot = (a: number[], b: number[]) => a.reduce((sum, v, i) => sum + v * b[i], 0);
const times = (matrix: number[][], vector: number[]) => matrix.map((row) => dot(row, vector));
/** Two unit vectors that point the same way or exactly the opposite way. */
const sameDirection = (a: number[], b: number[]) => Math.abs(Math.abs(dot(a, b)) - 1) < 1e-7;
const rowsOf = (name: string): number[][] => (name === 'cloud3d' ? cloud3d.map((p) => [p.x, p.y, p.z]) : CLUSTER_DATASETS[name as ClusterDatasetId].points.map((p) => [p.x, p.y]));

describe('eigenvalues and eigenvectors of a symmetric matrix', () => {
  test('by hand: [[2, 1], [1, 2]] stretches by 3 along (1, 1) and by 1 along (1, -1)', () => {
    const { values, vectors } = symmetricEigen([[2, 1], [1, 2]]);
    expect(values[0]).toBeCloseTo(3, 12);
    expect(values[1]).toBeCloseTo(1, 12);
    expect(sameDirection(vectors[0], [Math.SQRT1_2, Math.SQRT1_2])).toBe(true);
    expect(sameDirection(vectors[1], [Math.SQRT1_2, -Math.SQRT1_2])).toBe(true);
  });

  test.each(fixture.eigen)('agrees with NumPy for $matrix', (expected) => {
    const { values, vectors } = symmetricEigen(expected.matrix);
    values.forEach((value, i) => expect(value).toBeCloseTo(expected.values[i], 10));
    vectors.forEach((vector, i) => {
      // the defining property: the matrix only stretches this vector, by its eigenvalue
      times(expected.matrix, vector).forEach((value, j) => expect(value).toBeCloseTo(values[i] * vector[j], 9));
      expect(dot(vector, vector)).toBeCloseTo(1, 12);
    });
    for (let i = 0; i < vectors.length; i++) for (let j = i + 1; j < vectors.length; j++) expect(dot(vectors[i], vectors[j])).toBeCloseTo(0, 9);
    // where the eigenvalue is not repeated, the direction itself must match
    expected.values.forEach((value, i) => {
      const isRepeated = expected.values.some((other, j) => j !== i && Math.abs(other - value) < 1e-9);
      if (!isRepeated) expect(sameDirection(vectors[i], expected.vectors[i])).toBe(true);
    });
  });

  test('the values come biggest first; a 1 × 1 matrix and an empty one work too', () => {
    const { values } = symmetricEigen([[1, 0, 0], [0, 7, 0], [0, 0, 3]]);
    expect(values).toEqual([7, 3, 1]);
    expect(symmetricEigen([[4]])).toEqual({ values: [4], vectors: [[1]] });
    expect(symmetricEigen([])).toEqual({ values: [], vectors: [] });
  });
});

describe('PCA agrees with scikit-learn', () => {
  test.each(fixture.pca)('$dataset', (expected) => {
    const rows = rowsOf(expected.dataset);
    const model = pca(rows);
    model.mean.forEach((value, i) => expect(value).toBeCloseTo(expected.mean[i], 10));
    model.variances.forEach((value, i) => expect(value).toBeCloseTo(expected.variances[i], 9));
    model.ratios.forEach((value, i) => expect(value).toBeCloseTo(expected.ratios[i], 10));
    model.components.forEach((component, i) => expect(sameDirection(component, expected.components[i]), `direction ${i + 1}`).toBe(true));

    // the new coordinates of the first rows (their sign depends on the direction of the arrow, which is free)
    const projected = project(rows.slice(0, 5), model);
    projected.forEach((row, r) => row.forEach((value, i) => expect(Math.abs(value)).toBeCloseTo(Math.abs(expected.projected[r][i]), 8)));

    // keeping one direction only and going back: the closest points on a line
    const rebuilt = reconstruct(project(rows.slice(0, 5), model, 1), model);
    rebuilt.forEach((row, r) => row.forEach((value, i) => expect(value).toBeCloseTo(expected.rebuiltFromOne[r][i], 8)));
  });
});

describe('what PCA promises', () => {
  const rows = rowsOf('stretched');
  const model = pca(rows);

  test('the directions are at right angles and have length 1', () => {
    expect(dot(model.components[0], model.components[1])).toBeCloseTo(0, 10);
    expect(dot(model.components[0], model.components[0])).toBeCloseTo(1, 10);
  });

  test('the first direction has the biggest spread, and the shares add up to 1', () => {
    expect(model.variances[0]).toBeGreaterThan(model.variances[1]);
    expect(model.ratios.reduce((sum, v) => sum + v, 0)).toBeCloseTo(1, 12);
    expect(model.ratios[0]).toBeCloseTo(0.975, 3);
  });

  test('the spread of the new coordinates along a direction is its variance', () => {
    const first = project(rows, model).map((row) => row[0]);
    const mean = first.reduce((sum, v) => sum + v, 0) / first.length;
    const variance = first.reduce((sum, v) => sum + (v - mean) ** 2, 0) / (first.length - 1);
    expect(mean).toBeCloseTo(0, 10);
    expect(variance).toBeCloseTo(model.variances[0], 9);
  });

  test('keeping every direction loses nothing: going there and back gives the same rows', () => {
    reconstruct(project(rows, model), model).forEach((row, r) => row.forEach((value, i) => expect(value).toBeCloseTo(rows[r][i], 10)));
  });

  test('each direction points so that its biggest part is positive: the same data always gives the same arrows', () => {
    for (const component of [...model.components, ...pca(rowsOf('cloud3d')).components]) {
      const biggest = component.reduce((best, v) => (Math.abs(v) > Math.abs(best) ? v : best), 0);
      expect(biggest).toBeGreaterThan(0);
    }
  });
});

describe('edge cases (Review Focus 2)', () => {
  test('all rows the same: no spread at all, shares of 0 and not NaN', () => {
    const model = pca([[3, 4], [3, 4], [3, 4]]);
    expect(model.variances).toEqual([0, 0]);
    expect(model.ratios).toEqual([0, 0]);
    expect(model.mean).toEqual([3, 4]);
    expect(model.components.flat().every(Number.isFinite)).toBe(true);
  });

  test('all rows on one line: the whole spread is along the first direction', () => {
    const model = pca([[0, 0], [1, 2], [2, 4], [3, 6]]);
    expect(model.ratios[0]).toBeCloseTo(1, 12);
    expect(model.ratios[1]).toBeCloseTo(0, 12);
    expect(sameDirection(model.components[0], [1 / Math.sqrt(5), 2 / Math.sqrt(5)])).toBe(true);
  });

  test('fewer than two rows: nothing to measure', () => {
    expect(pca([[1, 2]])).toMatchObject({ mean: [1, 2], variances: [0, 0], ratios: [0, 0] });
    expect(pca([])).toEqual({ mean: [], components: [], variances: [], ratios: [] });
    expect(project([], pca([]))).toEqual([]);
  });

  test('asking for more directions than exist, or for none, is brought back into range', () => {
    const model = pca(rowsOf('stripes'));
    expect(project([[5, 5]], model, 99)[0]).toHaveLength(2);
    expect(project([[5, 5]], model, 0)[0]).toHaveLength(0);
    expect(reconstruct([[]], model)[0]).toEqual(model.mean); // no direction kept: every row becomes the mean
  });
});
