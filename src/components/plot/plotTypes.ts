import type { Point } from '../../ml/linearRegression';
import type { Domain } from './geometry';

export type PointShape = 'circle' | 'diamond' | 'square' | 'triangle' | 'triangle-down' | 'star' | 'cross';
export type PlotPoint = {
  x: number;
  y: number;
  /** 'added' = a point the learner clicked in (drawn as an orange diamond) */
  kind?: 'data' | 'added';
  /** colour number 0-5; without it the point has the normal dot colour */
  series?: number;
  shape?: PointShape;
  /** draws a ring around the point, to mark it out from the others (for example a support vector) */
  ring?: boolean;
};
/** A straight line y = w*x + b across the whole graph. */
export type PlotLine = { id: string; w: number; b: number; style: 'model' | 'best' | 'ghost'; label: string };
/** A path through a list of points: a curve, or the steps an optimizer took. */
export type PlotPath = {
  id: string;
  points: Point[];
  series: number;
  label: string;
  /** draw a dot at this position of the path (the current step) */
  headIndex?: number;
  thin?: boolean;
};
export type PlotArrow = { id: string; from: Point; to: Point; series: number; label?: string };
/** An upright bar that stands on the line y = 0: centred on x, `width` wide and `height` tall (in graph units). */
export type PlotBar = { x: number; width: number; height: number; series: number; faint?: boolean };
/**
 * A grid of values shown as colour. values[row][column]; row 0 is the bottom of the graph.
 * kind 'heights' (the default): the values are heights, drawn dark (low) to yellow (high).
 * kind 'classes': the values are group numbers, and each cell gets a pale tint of its group's colour.
 */
export type PlotHeatmap = { values: number[][]; scale?: 'linear' | 'log'; bands?: number; kind?: 'heights' | 'classes' };

export type Plot2DProps = {
  xDomain: Domain;
  yDomain: Domain;
  xLabel: string;
  yLabel: string;
  ariaLabel: string;
  points?: PlotPoint[];
  lines?: PlotLine[];
  paths?: PlotPath[];
  arrows?: PlotArrow[];
  bars?: PlotBar[];
  heatmap?: PlotHeatmap;
  /** id of the line whose errors (vertical gaps to each point) are drawn */
  showErrorsFor?: string;
  /** one unit left-right is drawn as long as one unit up-down (needed for vectors and angles) */
  lockAspect?: boolean;
  /** which points can be dragged; by default all of them (when onMovePoint is given) */
  movable?: number[];
  /** replaces the default "click to add / drag to move" text under the graph */
  hint?: string;
  /** false hides the numbers and grid of the up-down axis, where the height means nothing; the names of the points then give only the left-right value */
  showYTicks?: boolean;
  onAddPoint?(p: Point): void;
  onMovePoint?(index: number, p: Point): void;
};

/** A graph unit to a pixel position (a d3 linear scale). */
export type Scale = (value: number) => number;
