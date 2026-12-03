import { useId, useMemo, useReducer } from 'react';
import { ClassControls } from '../components/plot/ClassControls';
import { percent, plural, short } from '../components/plot/format';
import { Plot2D, type PlotPath } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { TreeDiagram } from '../components/plot/TreeDiagram';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClassDatasetId } from '../ml/classData';
import { className, classesOf } from './classDataState';
import { ACCURACY_AXIS, DEPTH_RANGE, INITIAL, MIN_LEAF_RANGE, POINT_CAP, computeModel, reduce, view } from './treeState';
import { parseOption } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClassDatasetId[] = ['moons', 'overlap', 'three', 'circles', 'xor'];
const GROUP_LETTERS = ['group A', 'group B', 'group C', 'group D'];

/** A tree that sorts points into groups: the regions on the graph, the tree itself, and the way of one new point through it. */
function TreePlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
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
          <select id={`${id}-criterion`} value={state.criterion} onChange={(event) => { const criterion = parseOption(event.target.value, ['gini', 'entropy'] as const); if (criterion) dispatch({ type: 'setCriterion', criterion }); }}>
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

export const TreePlayground = withPlaygroundBoundary(TreePlaygroundView);
