import { useMemo, useReducer } from 'react';
import { short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D, type PlotPath } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import {
  DEPTH_RANGE,
  INITIAL,
  RATE_RANGE,
  SURFACE_INITIAL,
  SURFACE_ROUNDS_RANGE,
  TREES_RANGE,
  computeRun,
  computeSurfaceModel,
  reduce,
  reduceSurface,
  surfaceView,
  view,
} from './boostingState';
import { STAIRS_VIEW } from './TreePlayground';

const plural = (count: number, one: string, many: string) => `${count} ${count === 1 ? one : many}`;

/** Gradient boosting for a number, one tree at a time: the model so far, the errors that are left, and the loss curves. */
export function BoostingPlayground() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // The trees are only grown again when the data or a setting changes, not on every playback frame.
  const run = useMemo(() => computeRun(state), [state.train, state.learningRate, state.maxDepth, state.trees]);
  const shown = useMemo(() => view(state, run), [state, run]);

  const errorPaths: PlotPath[] = [{ id: 'zero', points: [{ x: shown.xDomain[0], y: 0 }, { x: shown.xDomain[1], y: 0 }], series: 4, label: '', thin: true }];
  if (shown.treePath) errorPaths.push({ id: 'tree', points: shown.treePath, series: 2, label: `Tree ${shown.step}: it was fitted to these errors` });

  return (
    <PlaygroundFrame title="Gradient boosting, tree by tree" onReset={() => dispatch({ type: 'reset' })} message={shown.message}>
      <Plot2D
        xDomain={shown.xDomain}
        yDomain={shown.yDomain}
        xLabel="input (x)"
        yLabel="answer (y)"
        ariaLabel="Training points, test points and the model made of the trees so far"
        points={shown.points}
        movable={shown.movable}
        paths={[{ id: 'model', points: shown.modelPath, series: 5, label: 'The model so far: the start value plus a share of every tree' }]}
        hint="Circles are training points. Squares are test points: the model never learns from them. Drag a circle, or click to add a training point."
        onAddPoint={(p) => dispatch({ type: 'addPoint', p })}
        onMovePoint={(index, p) => dispatch({ type: 'movePoint', index, p })}
      />

      <Playback
        length={shown.lastStep + 1}
        index={shown.step}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={(step) => (step === 0 ? 'Before the first tree: the model is the mean of the answers' : `After ${plural(step, 'tree', 'trees')} of ${shown.lastStep}`)}
      />

      <p className="playground-readout" role="status">
        Training loss: <strong>{short(shown.trainLoss)}</strong> · test loss: <strong>{short(shown.testLoss)}</strong>
        <br />
        The test loss is lowest with {plural(shown.bestTrees, 'tree', 'trees')} ({short(shown.bestTestLoss)}).
        {shown.isStillFalling && ' It was still falling at the last tree: more trees, or a bigger learning rate, would help.'}
      </p>

      <div className="playground-controls">
        <Slider
          id="boost-rate-slider"
          label="Learning rate (share of each tree that is added)"
          value={state.learningRate}
          min={RATE_RANGE[0]}
          max={RATE_RANGE[1]}
          step={0.01}
          defaultValue={INITIAL.learningRate}
          onChange={(learningRate) => dispatch({ type: 'setLearningRate', learningRate })}
        />
        <Slider
          id="boost-trees-slider"
          label="Number of trees"
          value={state.trees}
          min={TREES_RANGE[0]}
          max={TREES_RANGE[1]}
          step={1}
          defaultValue={INITIAL.trees}
          onChange={(trees) => dispatch({ type: 'setTrees', trees })}
        />
        <Slider
          id="boost-depth-slider"
          label="Depth of each tree"
          value={state.maxDepth}
          min={DEPTH_RANGE[0]}
          max={DEPTH_RANGE[1]}
          step={1}
          defaultValue={INITIAL.maxDepth}
          onChange={(maxDepth) => dispatch({ type: 'setMaxDepth', maxDepth })}
        />
      </div>

      <h4>{shown.step === 0 ? 'The errors of the start value' : `The errors that were left before tree ${shown.step}`}</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.residualDomain}
          xLabel="input (x)"
          yLabel="error (answer − prediction)"
          ariaLabel="The error of every training point before the shown tree, and the small tree that was fitted to these errors"
          points={shown.residualPoints}
          paths={errorPaths}
        />
      </div>
      <p className="playground-note">
        A point above the zero line was predicted too low, a point below it too high. Each new tree learns these errors, and a share of it is
        added to the model. Step through the rounds and watch the errors shrink towards the zero line.
      </p>

      <h4>The loss for every number of trees</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={[0, Math.max(2, shown.lastStep)]}
          yDomain={[0, shown.lossTop]}
          xLabel="number of trees"
          yLabel="loss (mean squared error)"
          ariaLabel="The loss on the training points and on the test points for every number of trees"
          paths={[
            { id: 'best', points: [{ x: shown.bestTrees, y: 0 }, { x: shown.bestTrees, y: shown.lossTop }], series: 3, label: `Lowest test loss: ${plural(shown.bestTrees, 'tree', 'trees')}`, thin: true },
            { id: 'train', points: shown.lossTrain, series: 0, label: 'Training loss', headIndex: shown.step },
            { id: 'test', points: shown.lossTest, series: 1, label: 'Test loss', headIndex: shown.step },
          ]}
        />
      </div>
    </PlaygroundFrame>
  );
}

/** Two inputs: the sum of small trees as a surface that gets finer with every tree. */
export function BoostedSurfacePlayground() {
  const [state, dispatch] = useReducer(reduceSurface, SURFACE_INITIAL);
  const model = useMemo(() => computeSurfaceModel(), []);
  const shown = useMemo(() => surfaceView(state, model), [state, model]);

  return (
    <PlaygroundFrame title="Many small staircases added up" onReset={() => dispatch({ type: 'reset' })}>
      <p className="playground-note">
        Every dot is one person: age, salary, and the money spent on travel in a month (the height). Each tree has a depth of 2, so it is a
        staircase of at most four boxes. The surface is the start value plus a share (0.3) of every tree so far. Drag to turn the picture.
      </p>
      <Surface3D
        x={shown.surface.x}
        y={shown.surface.y}
        z={shown.surface.z}
        xLabel="age"
        yLabel="salary (thousands)"
        zLabel="money spent"
        ariaLabel="The prediction of gradient boosting over age and salary: a surface of many small flat steps that follows the dots more closely with every tree"
        points={shown.surface.points}
        eye={STAIRS_VIEW}
        fallbackSrc="/fallback/boosting-surface.png"
        fallbackAlt="A surface made of many small flat steps that rises towards one corner, with dots for the people close to it"
      />
      <p className="playground-readout" role="status">
        {plural(state.rounds, 'tree', 'trees')} added up · loss: <strong>{short(shown.loss)}</strong>
      </p>
      <div className="playground-controls">
        <Slider
          id="surface-trees-slider"
          label="Number of trees"
          value={state.rounds}
          min={SURFACE_ROUNDS_RANGE[0]}
          max={SURFACE_ROUNDS_RANGE[1]}
          step={1}
          defaultValue={SURFACE_INITIAL.rounds}
          onChange={(rounds) => dispatch({ type: 'setRounds', rounds })}
        />
      </div>
    </PlaygroundFrame>
  );
}
