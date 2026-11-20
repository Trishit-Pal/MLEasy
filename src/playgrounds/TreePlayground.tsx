import { useId, useMemo, useReducer } from 'react';
import { ClassControls, className } from '../components/plot/ClassControls';
import { short } from '../components/plot/format';
import { Plot2D, type PlotPath } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { TreeDiagram } from '../components/plot/TreeDiagram';
import type { ClassDatasetId } from '../ml/classData';
import type { Criterion } from '../ml/tree';
import { classesOf } from './classDataState';
import {
  ACCURACY_AXIS,
  DEPTH_RANGE,
  INITIAL,
  MIN_LEAF_RANGE,
  NUMBER_DEPTH_RANGE,
  NUMBER_INITIAL,
  POINT_CAP,
  STAIRS_DEPTH_RANGE,
  STAIRS_INITIAL,
  WAVY,
  computeModel,
  numberView,
  reduce,
  reduceNumber,
  reduceStairs,
  stairsView,
  view,
} from './treeState';

const DATASETS: ClassDatasetId[] = ['moons', 'overlap', 'three', 'circles', 'xor'];
const GROUP_LETTERS = ['group A', 'group B', 'group C', 'group D'];
const percent = (share: number) => `${Math.round(share * 100)}%`;
const plural = (count: number, one: string, many: string) => `${count} ${count === 1 ? one : many}`;

/** A tree that sorts points into groups: the regions on the graph, the tree itself, and the way of one new point through it. */
export function TreePlayground() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const [resets, countReset] = useReducer((count: number) => count + 1, 0);
  const reset = () => {
    dispatch({ type: 'reset' });
    countReset();
  };
  // The tree does not depend on the place of the new point, so dragging that point stays smooth.
  const model = useMemo(() => computeModel(state), [state.data, state.maxDepth, state.minLeaf, state.criterion]);
  const shown = useMemo(() => view(state, model), [state, model]);

  const inputNames: [string, string] = state.data.csv ? [state.data.csv.names[0], state.data.csv.names[1]] : ['x₁', 'x₂'];
  const groupNames = state.data.csv ? state.data.csv.classNames : GROUP_LETTERS.slice(0, classesOf(state.data));
  const paths: PlotPath[] = shown.splitLines.map((line, i) => ({
    id: `question-${line.id}`,
    points: [line.from, line.to],
    series: 5,
    label: i === 0 ? 'The questions of the tree: each one cuts a box in two' : '',
    thin: true,
  }));

  return (
    <PlaygroundFrame title="A tree of questions" onReset={reset} message={shown.message}>
      <ClassControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? state.data.csv.names[0] : 'first input (x₁)'}
          yLabel={state.data.csv ? state.data.csv.names[1] : 'second input (x₂)'}
          ariaLabel="Points of several groups and the rectangular regions that the decision tree gives"
          points={shown.points}
          paths={paths}
          heatmap={shown.regions ?? undefined}
          hint="The grey cross is a new point. Drag it and watch its way through the tree below. Drag any other point, or click to add one."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) =>
            dispatch(index === shown.dataCount ? { type: 'moveProbe', p } : { type: 'data', action: { type: 'movePoint', index, p } })
          }
        />
      </div>

      <div className="playground-controls">
        <Slider
          id="depth-slider"
          label="Most questions in a row (depth)"
          value={state.maxDepth}
          min={DEPTH_RANGE[0]}
          max={DEPTH_RANGE[1]}
          step={1}
          defaultValue={INITIAL.maxDepth}
          onChange={(maxDepth) => dispatch({ type: 'setMaxDepth', maxDepth })}
        />
        <Slider
          id="leaf-slider"
          label="Fewest points in a leaf"
          value={state.minLeaf}
          min={MIN_LEAF_RANGE[0]}
          max={MIN_LEAF_RANGE[1]}
          step={1}
          defaultValue={INITIAL.minLeaf}
          onChange={(minLeaf) => dispatch({ type: 'setMinLeaf', minLeaf })}
        />
      </div>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-criterion`}>Measure of "mixed"</label>
          <select id={`${id}-criterion`} value={state.criterion} onChange={(event) => dispatch({ type: 'setCriterion', criterion: event.target.value as Criterion })}>
            <option value="gini">Gini</option>
            <option value="entropy">Entropy</option>
          </select>
        </span>
      </div>

      <h4>The tree</h4>
      <TreeDiagram tree={shown.tree} inputNames={inputNames} groupNames={groupNames} path={shown.path} ariaLabel="The decision tree, with the way of the new point marked by thick borders" />
      <p className="playground-note">
        A box with a question mark is a question. "Yes" goes to the left and "no" to the right. A box with a dashed border is a leaf: an
        answer. The numbers after the colon are the points of each group that arrive there.
      </p>

      <p className="playground-readout" role="status">
        The tree has {plural(shown.questions, 'question', 'questions')} and {plural(shown.leaves, 'leaf', 'leaves')}.
        {shown.trainAccuracy !== null && <> It is right for {percent(shown.trainAccuracy)} of the data points.</>}
        <br />
        The grey cross at ({short(state.probe.x)}, {short(state.probe.y)}):{' '}
        {shown.pathText.map((step) => `${inputNames[step.feature]} = ${short(step.value)} ≤ ${short(step.threshold)}? ${step.isYes ? 'Yes' : 'No'}.`).join(' ')}{' '}
        It ends in a leaf with {shown.probeLeaf.classCounts.map((count, group) => `${short(count)} of ${groupNames[group] ?? `group ${group}`}`).join(', ')}, so it
        is put in <strong>{className(state.data, shown.probeLabel)}</strong>.
      </p>

      {shown.curves && (
        <>
          <h4>How good is each depth?</h4>
          <div className="plot-small">
            <Plot2D
              xDomain={[DEPTH_RANGE[0], DEPTH_RANGE[1]]}
              yDomain={ACCURACY_AXIS}
              xLabel="most questions in a row (depth)"
              yLabel="share of right answers"
              ariaLabel="The share of right answers for every depth, on points the tree was built from and on points that were kept aside"
              paths={[
                { id: 'seen', points: shown.curves.seen, series: 0, label: 'On points the tree was built from', headIndex: state.maxDepth, thin: true },
                { id: 'unseen', points: shown.curves.unseen, series: 1, label: 'On points that were kept aside', headIndex: state.maxDepth },
              ]}
            />
          </div>
          <p className="playground-note">For this graph, 30% of the points are kept aside. The trees are built from the other 70%.</p>
        </>
      )}
    </PlaygroundFrame>
  );
}

/** A tree that predicts a number from one input: a staircase. */
export function NumberTreePlayground() {
  const [state, dispatch] = useReducer(reduceNumber, NUMBER_INITIAL);
  const shown = useMemo(() => numberView(state), [state]);

  return (
    <PlaygroundFrame title="A tree that predicts a number" onReset={() => dispatch({ type: 'reset' })}>
      <Plot2D
        xDomain={shown.xDomain}
        yDomain={shown.yDomain}
        xLabel="x"
        yLabel="y"
        ariaLabel="Data points that follow a wave, and the step-shaped line that a regression tree predicts"
        points={WAVY}
        paths={[{ id: 'steps', points: shown.steps, series: 1, label: 'The answer of the tree: one flat step for every leaf' }]}
        movable={[]}
      />
      <p className="playground-readout" role="status">
        The tree has {plural(shown.leaves, 'leaf', 'leaves')}, so the line has {plural(shown.leaves, 'step', 'steps')}. Loss on these points:{' '}
        <strong>{short(shown.loss)}</strong>
      </p>
      <div className="playground-controls">
        <Slider
          id="number-depth-slider"
          label="Most questions in a row (depth)"
          value={state.maxDepth}
          min={NUMBER_DEPTH_RANGE[0]}
          max={NUMBER_DEPTH_RANGE[1]}
          step={1}
          defaultValue={NUMBER_INITIAL.maxDepth}
          onChange={(maxDepth) => dispatch({ type: 'setMaxDepth', maxDepth })}
        />
      </div>
      {shown.leaves <= 8 && <TreeDiagram tree={shown.tree} inputNames={['x', 'x']} ariaLabel="The regression tree: every leaf answers with the mean of its points" />}
      {shown.leaves > 8 && <p className="playground-note">The tree now has too many boxes to draw here. Lower the depth to see it.</p>}
    </PlaygroundFrame>
  );
}

/** Stand at a corner that shows the steps going up towards older people with higher salaries. */
export const STAIRS_VIEW = { x: -1.6, y: -1.6, z: 0.9 };

/** A tree that predicts a number from two inputs: the floor is cut into boxes, and every box gets one height. */
export function StairsPlayground() {
  const [state, dispatch] = useReducer(reduceStairs, STAIRS_INITIAL);
  const shown = useMemo(() => stairsView(state), [state]);

  return (
    <PlaygroundFrame title="Boxes on the floor, one height for each" onReset={() => dispatch({ type: 'reset' })}>
      <p className="playground-note">
        Every dot is one person: age, salary, and the money spent on travel in a month (the height). The tree cuts the floor into boxes with
        its questions. In every box it answers with the mean of the people there. Drag to turn the picture.
      </p>
      <Surface3D
        x={shown.surface.x}
        y={shown.surface.y}
        z={shown.surface.z}
        xLabel="age"
        yLabel="salary (thousands)"
        zLabel="money spent"
        ariaLabel="The answer of a regression tree over age and salary: flat boxes at different heights, like a staircase"
        points={shown.surface.points}
        eye={STAIRS_VIEW}
        fallbackSrc="/fallback/tree-stairs.png"
        fallbackAlt="A surface made of a few flat boxes at different heights, with dots for the people scattered around them"
      />
      <p className="playground-readout" role="status">
        {plural(shown.leaves, 'box', 'boxes')} · loss: <strong>{short(shown.loss)}</strong>
      </p>
      <div className="playground-controls">
        <Slider
          id="stairs-depth-slider"
          label="Most questions in a row (depth)"
          value={state.maxDepth}
          min={STAIRS_DEPTH_RANGE[0]}
          max={STAIRS_DEPTH_RANGE[1]}
          step={1}
          defaultValue={STAIRS_INITIAL.maxDepth}
          onChange={(maxDepth) => dispatch({ type: 'setMaxDepth', maxDepth })}
        />
      </div>
    </PlaygroundFrame>
  );
}
