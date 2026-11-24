// State and drawing data for the lesson on t-SNE and UMAP: the picture forming step by step,
// and the flat picture of PCA of the same data beside it.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotPoint } from '../components/plot/Plot2D';
import { SHOW_LAST } from '../components/plot/playbackTiming';
import manyInputs from '../data/datasets/many-inputs.json';
import { clusterLook } from '../ml/clusterData';
import type { Point } from '../ml/linearRegression';
import { pca, project } from '../ml/pca';
import { trustworthiness } from '../ml/metrics';
import { EXAGGERATION_ITERATIONS, runTsne, type TsneFrame } from '../ml/tsne';

export type ManyDatasetId = 'digits' | 'groups8';
export const MANY_DATASETS: Record<ManyDatasetId, { label: string; rows: number[][]; truth: number[] }> = manyInputs;

/** The top of the range leaves room below (n − 1) ÷ 3 = 49.7 for the 150 rows, so the value is never brought down. */
export const PERPLEXITY_RANGE: Domain = [2, 45];
/** How many neighbours are looked at when a picture is judged. */
const NEIGHBOURS = 10;

export type State = { dataset: ManyDatasetId; perplexity: number; seed: number; stepIndex: number };
export type Action =
  | { type: 'reset' }
  | { type: 'setDataset'; dataset: ManyDatasetId }
  | { type: 'setPerplexity'; perplexity: number }
  | { type: 'newStart' }
  | { type: 'setStepIndex'; i: number };

export const INITIAL: State = { dataset: 'digits', perplexity: 30, seed: 1, stepIndex: SHOW_LAST };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'setDataset':
      return action.dataset in MANY_DATASETS ? { ...state, dataset: action.dataset, stepIndex: SHOW_LAST } : state;
    case 'setPerplexity':
      return { ...state, perplexity: Number.isFinite(action.perplexity) ? Math.round(clamp(action.perplexity, PERPLEXITY_RANGE)) : state.perplexity, stepIndex: SHOW_LAST };
    case 'newStart':
      return { ...state, seed: state.seed + 1, stepIndex: SHOW_LAST };
    case 'setStepIndex':
      return { ...state, stepIndex: Number.isFinite(action.i) ? Math.max(0, Math.round(action.i)) : state.stepIndex };
  }
}

/** The whole run of t-SNE for the current data, perplexity and start. */
export function computeRun(state: State): TsneFrame[] {
  return runTsne(MANY_DATASETS[state.dataset].rows, { perplexity: state.perplexity, seed: state.seed });
}

export type PcaPicture = { layout: Point[]; share: number; trust: number };

/** The flat picture that PCA gives for the same data. It depends on the data only. */
export function computePca(state: State): PcaPicture {
  const { rows } = MANY_DATASETS[state.dataset];
  const model = pca(rows);
  const layout = project(rows, model, 2).map(([x, y]) => ({ x, y }));
  return { layout, share: (model.ratios[0] ?? 0) + (model.ratios[1] ?? 0), trust: trustworthiness(rows, layout, NEIGHBOURS) };
}

export type View = {
  points: PlotPoint[];
  /** the same range for both axes and for every frame */
  domain: Domain;
  pcaPoints: PlotPoint[];
  pcaDomain: Domain;
  step: number;
  lastStep: number;
  iteration: number;
  stepText: string;
  cost: number;
  /** how well the shown picture keeps the 10 closest neighbours of every point (1 = perfectly) */
  trust: number;
  pcaTrust: number;
  /** the share of the spread that the two directions of PCA keep */
  pcaShare: number;
  /** how many inputs every row has */
  inputs: number;
  groupNames: string[];
};

const symmetric = (layout: Point[]): Domain => {
  const reach = Math.max(1e-6, ...layout.map((p) => Math.max(Math.abs(p.x), Math.abs(p.y)))) * 1.1;
  return [-reach, reach];
};

export function view(state: State, frames: TsneFrame[] = computeRun(state), flat: PcaPicture = computePca(state)): View {
  const { rows, truth } = MANY_DATASETS[state.dataset];
  const lastStep = Math.max(0, frames.length - 1);
  const step = Math.min(state.stepIndex, lastStep);
  const shown = frames[step];
  const end = frames[lastStep];
  const groups = [...new Set(truth)].sort((a, b) => a - b);

  let stepText = 'Finished. Points that were close in the data lie close in the picture.';
  if (shown.iteration === 0) stepText = 'The start: all the points lie in one tiny random dot.';
  else if (shown.iteration <= EXAGGERATION_ITERATIONS) stepText = 'First phase: neighbours pull each other strongly, so that groups form.';
  else if (step < lastStep) stepText = 'Second phase: the groups move apart and settle.';

  const withLook = (layout: Point[]) => layout.map((p, i): PlotPoint => ({ x: p.x, y: p.y, ...clusterLook(truth[i]) }));
  return {
    points: withLook(shown.layout),
    domain: symmetric(end.layout),
    pcaPoints: withLook(flat.layout),
    pcaDomain: symmetric(flat.layout),
    step,
    lastStep,
    iteration: shown.iteration,
    stepText,
    cost: shown.cost,
    trust: trustworthiness(rows, shown.layout, NEIGHBOURS),
    pcaTrust: flat.trust,
    pcaShare: flat.share,
    inputs: rows[0].length,
    groupNames: groups.map((group) => (state.dataset === 'digits' ? String(group) : `group ${'ABCDEF'[group]}`)),
  };
}
