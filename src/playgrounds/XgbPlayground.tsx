import { useMemo, useReducer } from 'react';
import { short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import {
  BINS_INITIAL,
  BINS_RANGE,
  DEPTH_RANGE,
  GAMMA_RANGE,
  INITIAL,
  LAMBDA_RANGE,
  LEARNING_RATE,
  TREES,
  binsView,
  computePlain,
  computeRun,
  reduce,
  reduceBins,
  view,
} from './xgbState';

const plural = (count: number, one: string, many: string) => `${count} ${count === 1 ? one : many}`;

/** Gradient boosting with the two extra settings of XGBoost and LightGBM, next to plain gradient boosting. */
export function XgbPlayground() {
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

/** The search for the best first question: every gap between two points (exact), or only the borders of a few bins. */
export function BinsPlayground() {
  const [state, dispatch] = useReducer(reduceBins, BINS_INITIAL);
  const shown = useMemo(() => binsView(state), [state]);

  return (
    <PlaygroundFrame title="Searching the best question with bins" onReset={() => dispatch({ type: 'reset' })}>
      <p className="playground-note">
        The first tree must choose its first question: "is x at most …?". The thin line shows the gain for every gap between two of the 30
        training points. The bars are the places that the search with bins really tries. The bright bar is the best of them.
      </p>
      <div className="plot-small">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={[0, shown.gainTop]}
          xLabel="place of the question (x at most …)"
          yLabel="gain"
          ariaLabel="The gain of the first question at every possible place, and bars at the places that the search with bins tries"
          bars={shown.bars}
          paths={[{ id: 'exact', points: shown.curve, series: 5, label: 'The gain at every gap between two points (the exact search)', thin: true }]}
        />
      </div>
      <p className="playground-readout" role="status">
        {plural(state.bins, 'bin', 'bins')}: {plural(shown.tried, 'place is', 'places are')} tried instead of {shown.exactTried}.
        <br />
        Best place found: x ≤ {short(shown.best.threshold)} (gain {short(shown.best.gain)})
        <br />
        The exact search finds: x ≤ {short(shown.exactBest.threshold)} (gain {short(shown.exactBest.gain)})
      </p>
      <div className="playground-controls">
        <Slider
          id="bins-slider"
          label="Number of bins"
          value={state.bins}
          min={BINS_RANGE[0]}
          max={BINS_RANGE[1]}
          step={1}
          defaultValue={BINS_INITIAL.bins}
          onChange={(bins) => dispatch({ type: 'setBins', bins })}
        />
      </div>
    </PlaygroundFrame>
  );
}
