import { useId, useMemo, useReducer } from 'react';
import { ClassControls } from '../components/plot/ClassControls';
import { percent, plural } from '../components/plot/format';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { RegionThumb } from '../components/plot/RegionThumb';
import { Slider } from '../components/plot/Slider';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClassDatasetId } from '../ml/classData';
import { className } from './classDataState';
import { DEPTH_RANGE, INITIAL, OOB_AXIS, POINT_CAP, TREES_RANGE, computeForest, computeModel, reduce, view } from './forestState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClassDatasetId[] = ['moons', 'xor', 'circles', 'overlap', 'three'];

/** Many trees that vote: the regions of the whole forest, small pictures of single trees, and the votes for a new point. */
function ForestPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  // The 100 trees are grown only when the data or a growing setting changes. The slider for the number of trees
  // only switches trees on and off, and dragging the new point changes nothing but its votes.
  const forest = useMemo(() => computeForest(state), [state.data, state.maxDepth, state.featuresPerSplit, state.seed]);
  const model = useMemo(() => computeModel(state, forest), [state.data, state.trees, forest]);
  const shown = useMemo(() => view(state, forest, model), [state, forest, model]);

  return (
    <PlaygroundFrame title="A forest of trees that vote" onReset={reset} message={shown.message}>
      <ClassControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? state.data.csv.names[0] : 'first input (x₁)'}
          yLabel={state.data.csv ? state.data.csv.names[1] : 'second input (x₂)'}
          ariaLabel="Points of several groups and the regions that the whole forest gives by voting"
          points={shown.points}
          heatmap={shown.regions ?? undefined}
          hint="The grey cross is a new point. Drag it to see how the trees vote. Drag any other point, or click to add one."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) =>
            dispatch(index === shown.dataCount ? { type: 'moveProbe', p } : { type: 'data', action: { type: 'movePoint', index, p } })
          }
        />
      </div>

      {shown.votes && shown.probeLabel !== null && (
        <p className="playground-readout" role="status">
          {plural(state.trees, 'tree votes', 'trees vote')}: {shown.votes.map((vote, group) => `${className(state.data, group)} ${vote}`).join(' · ')}
          <br />
          The new point is put in <strong>{className(state.data, shown.probeLabel)}</strong>.
          <br />
          Right for {percent(shown.trainAccuracy ?? 0)} of the data points
          {shown.oob !== null && <> · out-of-bag score: {percent(shown.oob)}</>}
        </p>
      )}

      <div className="playground-controls">
        <Slider
          id="trees-slider"
          label="Number of trees"
          value={state.trees}
          min={TREES_RANGE[0]}
          max={TREES_RANGE[1]}
          step={1}
          defaultValue={INITIAL.trees}
          onChange={(trees) => dispatch({ type: 'setTrees', trees })}
        />
        <Slider
          id="forest-depth-slider"
          label="Most questions in a row (depth of each tree)"
          value={state.maxDepth}
          min={DEPTH_RANGE[0]}
          max={DEPTH_RANGE[1]}
          step={1}
          defaultValue={INITIAL.maxDepth}
          onChange={(maxDepth) => dispatch({ type: 'setMaxDepth', maxDepth })}
        />
      </div>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-features`}>Inputs a tree may look at for each question</label>
          <select id={`${id}-features`} value={state.featuresPerSplit} onChange={(event) => dispatch({ type: 'setFeatures', featuresPerSplit: event.target.value === '2' ? 2 : 1 })}>
            <option value={1}>1, chosen at random (random forest)</option>
            <option value={2}>Both (plain bagging)</option>
          </select>
        </span>
        <button type="button" onClick={() => dispatch({ type: 'newTrees' })}>
          New random trees
        </button>
      </div>

      {shown.thumbs.length > 0 && (
        <>
          <h4>The first {plural(shown.thumbs.length, 'tree', 'trees')} alone</h4>
          <div className="region-strip">
            {shown.thumbs.map((values, index) => (
              <RegionThumb key={index} values={values} label={`tree ${index + 1}`} />
            ))}
          </div>
          <p className="playground-note">
            Each small picture is the answer of one tree by itself. Every tree saw a different random sample of the points, so every tree is a
            little different, and each one has its own odd corners. The vote of all the trees smooths them out.
          </p>
        </>
      )}

      {shown.oobCurve.length > 1 && (
        <>
          <h4>The out-of-bag score for every number of trees</h4>
          <div className="plot-small">
            <Plot2D
              xDomain={[TREES_RANGE[0], TREES_RANGE[1]]}
              yDomain={OOB_AXIS}
              xLabel="number of trees"
              yLabel="out-of-bag score"
              ariaLabel="The out-of-bag score of the forest for every number of trees"
              paths={[
                {
                  id: 'oob',
                  points: shown.oobCurve,
                  series: 1,
                  label: 'Share of right answers, where each point is judged only by trees that did not see it',
                  headIndex: Math.max(0, shown.oobCurve.findIndex((p) => p.x === state.trees)),
                },
              ]}
            />
          </div>
        </>
      )}
    </PlaygroundFrame>
  );
}

export const ForestPlayground = withPlaygroundBoundary(ForestPlaygroundView);
