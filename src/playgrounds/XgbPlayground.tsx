import { useMemo, useReducer } from 'react';
import { plural, short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { DEPTH_RANGE, GAMMA_RANGE, INITIAL, LAMBDA_RANGE, LEARNING_RATE, TREES, computePlain, computeRun, reduce, view } from './xgbState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

/** Gradient boosting with the two extra settings of XGBoost and LightGBM, next to plain gradient boosting. */
function XgbPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // The trees are only grown again when a setting changes, not on every playback frame.
  const run = useMemo(() => computeRun(state), [state.lambda, state.gamma, state.maxDepth]);
  const plain = useMemo(() => computePlain(state), [state.maxDepth]);
  const shown = useMemo(() => view(state, run, plain), [state, run, plain]);

  return (
    <PlaygroundFrame title="Boosting with a penalty and a price" onReset={() => dispatch({ type: 'reset' })}>
      <p className="playground-note">
        The data and the split are the ones of the last lesson. There are {TREES} trees, and a share of {LEARNING_RATE} of each tree is added.
      </p>
      <Plot2D
        xDomain={shown.xDomain}
        yDomain={shown.yDomain}
        xLabel="input (x)"
        yLabel="answer (y)"
        ariaLabel="Training points, test points and the model made of the trees so far"
        points={shown.points}
        paths={[{ id: 'model', points: shown.modelPath, series: 5, label: 'The model so far' }]}
        hint="Circles are training points. Squares are test points: the model never learns from them."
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
        <br />
        All the trees together have {shown.leaves} leaves. {plural(shown.treesWithoutQuestion, 'tree asks', 'trees ask')} no question at all.
        <br />
        Plain gradient boosting (lambda 0, gamma 0): {shown.plainLeaves} leaves, and a test loss of {short(shown.plainFinalTestLoss)} after {TREES} trees.
      </p>

      <div className="playground-controls">
        <Slider
          id="lambda-slider"
          label="Lambda (penalty on the leaf values)"
          value={state.lambda}
          min={LAMBDA_RANGE[0]}
          max={LAMBDA_RANGE[1]}
          step={1}
          defaultValue={INITIAL.lambda}
          onChange={(lambda) => dispatch({ type: 'setLambda', lambda })}
        />
        <Slider
          id="gamma-slider"
          label="Gamma (smallest gain for a question)"
          value={state.gamma}
          min={GAMMA_RANGE[0]}
          max={GAMMA_RANGE[1]}
          step={1}
          defaultValue={INITIAL.gamma}
          onChange={(gamma) => dispatch({ type: 'setGamma', gamma })}
        />
        <Slider
          id="xgb-depth-slider"
          label="Depth of each tree"
          value={state.maxDepth}
          min={DEPTH_RANGE[0]}
          max={DEPTH_RANGE[1]}
          step={1}
          defaultValue={INITIAL.maxDepth}
          onChange={(maxDepth) => dispatch({ type: 'setMaxDepth', maxDepth })}
        />
      </div>

      <h4>The loss for every number of trees</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={[0, shown.lastStep]}
          yDomain={[0, shown.lossTop]}
          xLabel="number of trees"
          yLabel="loss (mean squared error)"
          ariaLabel="The training loss and the test loss for every number of trees, and the test loss of plain gradient boosting"
          paths={[
            { id: 'plain', points: shown.lossPlain, series: 4, label: 'Test loss of plain gradient boosting (lambda 0, gamma 0)', thin: true },
            { id: 'train', points: shown.lossTrain, series: 0, label: 'Training loss', headIndex: shown.step },
            { id: 'test', points: shown.lossTest, series: 1, label: 'Test loss', headIndex: shown.step },
          ]}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const XgbPlayground = withPlaygroundBoundary(XgbPlaygroundView);
