import { useMemo, useReducer } from 'react';
import { ClassControls, className } from '../components/plot/ClassControls';
import { short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D, type PlotPath } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import type { ClassDatasetId } from '../ml/classData';
import {
  CURVE_INITIAL,
  HOURS_DOMAIN,
  INITIAL,
  LEARNING_RATE_RANGE,
  MAX_STEPS,
  POINT_CAP,
  STEEPNESS_RANGE,
  THRESHOLD_RANGE,
  computeRun,
  curveView,
  reduce,
  reduceCurve,
  view,
} from './logisticState';

const CHANCE_DOMAIN: [number, number] = [-0.1, 1.1];
const TWO_GROUP_DATASETS: ClassDatasetId[] = ['overlap', 'blobs', 'moons', 'circles', 'xor'];
/** Stand to the side of the border, so that the S shape of the surface is seen in profile. */
const SIDE_VIEW = { x: 1.9, y: -1.2, z: 0.7 };
const percent = (share: number) => `${Math.round(share * 100)}%`;

/** One input (hours studied) and an S-curve whose steepness and middle the learner sets by hand. */
export function SCurvePlayground() {
  const [state, dispatch] = useReducer(reduceCurve, CURVE_INITIAL);
  const shown = useMemo(() => curveView(state), [state]);
  const { counts } = shown;

  const paths: PlotPath[] = [{ id: 'curve', points: shown.curve, series: 3, label: 'The chance to pass, for every number of hours' }];
  if (shown.cutX !== null) {
    paths.push({
      id: 'cut',
      points: [{ x: shown.cutX, y: CHANCE_DOMAIN[0] }, { x: shown.cutX, y: CHANCE_DOMAIN[1] }],
      series: 5,
      label: 'Students to the right of this line are called "pass"',
      thin: true,
    });
  }

  return (
    <PlaygroundFrame title="Shape the S-curve by hand" onReset={() => dispatch({ type: 'reset' })}>
      <Plot2D
        xDomain={HOURS_DOMAIN}
        yDomain={CHANCE_DOMAIN}
        xLabel="hours studied"
        yLabel="chance to pass"
        ariaLabel="Students who failed drawn at height 0 and students who passed at height 1, with an S-shaped curve for the chance to pass"
        points={shown.points}
        paths={paths}
        movable={[]}
        hint="Circles at the bottom: students who failed. Squares at the top: students who passed."
      />

      <p className="playground-readout" role="status">
        Loss: <strong>{short(shown.loss)}</strong> (the best possible: {short(shown.bestLoss)})
        <br />
        Called "pass": {counts.rightPass + counts.wrongPass} students ({counts.rightPass} right, {counts.wrongPass} wrong) · called "fail":{' '}
        {counts.rightFail + counts.wrongFail} students ({counts.rightFail} right, {counts.wrongFail} wrong)
        <br />
        Right for <strong>{counts.rightPass + counts.rightFail} of 24</strong> students
      </p>

      <div className="playground-row">
        <button type="button" onClick={() => dispatch({ type: 'useBest' })}>
          Use the best values
        </button>
        <span className="playground-note">Sets the steepness and the middle to the values with the smallest loss.</span>
      </div>

      <div className="playground-controls">
        <Slider
          id="steepness-slider"
          label="Steepness (the weight w)"
          value={state.steepness}
          min={STEEPNESS_RANGE[0]}
          max={STEEPNESS_RANGE[1]}
          step={0.05}
          defaultValue={CURVE_INITIAL.steepness}
          format={short}
          onChange={(steepness) => dispatch({ type: 'setSteepness', steepness })}
        />
        <Slider
          id="middle-slider"
          label="Middle (hours where the chance is 50%)"
          value={state.middle}
          min={HOURS_DOMAIN[0]}
          max={HOURS_DOMAIN[1]}
          step={0.05}
          defaultValue={CURVE_INITIAL.middle}
          format={short}
          onChange={(middle) => dispatch({ type: 'setMiddle', middle })}
        />
        <Slider
          id="threshold-slider"
          label={'Threshold (chance needed to be called "pass")'}
          value={state.threshold}
          min={THRESHOLD_RANGE[0]}
          max={THRESHOLD_RANGE[1]}
          step={0.05}
          defaultValue={CURVE_INITIAL.threshold}
          format={(threshold) => threshold.toFixed(2)}
          onChange={(threshold) => dispatch({ type: 'setThreshold', threshold })}
        />
      </div>
    </PlaygroundFrame>
  );
}

/** Two inputs: a model trained by gradient descent, shown as two coloured regions with a straight border. */
export function LogisticPlayground() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const [resets, countReset] = useReducer((count: number) => count + 1, 0);
  const reset = () => {
    dispatch({ type: 'reset' });
    countReset();
  };
  // Training only runs again when the data or a training setting changes, not on every playback frame.
  const run = useMemo(() => computeRun(state), [state.data, state.learningRate, state.steps]);
  const shown = useMemo(() => view(state, run), [state, run]);
  const { model } = shown;

  const paths: PlotPath[] = shown.boundary ? [{ id: 'boundary', points: shown.boundary, series: 5, label: 'The border: here the chance is exactly 50%' }] : [];
  const lossTop = Math.max(0.75, ...shown.lossCurve.map((p) => p.y)) * 1.05;
  const probeGroup = shown.probeChance !== null && shown.probeChance >= 0.5 ? 1 : 0; // "0.5 or more", as the lesson says
  const otherGroups = state.data.csv && state.data.csv.classNames.length > 2 ? 'one of the other groups' : className(state.data, 0);

  return (
    <PlaygroundFrame title="Train a classifier with two inputs" onReset={reset} message={shown.message}>
      <ClassControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={TWO_GROUP_DATASETS} cap={POINT_CAP} />

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? state.data.csv.names[0] : 'first input (x₁)'}
          yLabel={state.data.csv ? state.data.csv.names[1] : 'second input (x₂)'}
          ariaLabel="Points of two groups, the two regions that the model has learned, and the straight border between them"
          points={shown.points}
          paths={paths}
          heatmap={shown.regions ?? undefined}
          hint="Click to add a point. Drag any point to move it. The pink diamond is a new point: the model tells its chance."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) =>
            dispatch(index === shown.dataCount ? { type: 'moveProbe', p } : { type: 'data', action: { type: 'movePoint', index, p } })
          }
        />
      </div>

      <Playback
        length={shown.lastStep + 1}
        index={shown.step}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={(step) =>
          shown.loss === null || !model
            ? 'No model yet'
            : `Step ${step} of ${shown.lastStep} · loss = ${short(shown.loss)} · right for ${percent(shown.accuracy ?? 0)} of the points`
        }
      />

      {model && shown.probeChance !== null && (
        <p className="playground-readout" role="status">
          Score: z = {short(model.w[0])} × x₁ {model.w[1] < 0 ? '−' : '+'} {short(Math.abs(model.w[1]))} × x₂ {model.b < 0 ? '−' : '+'} {short(Math.abs(model.b))}
          <br />
          The pink diamond at ({short(state.probe.x)}, {short(state.probe.y)}): chance of {className(state.data, 1)} ={' '}
          <strong>{percent(shown.probeChance)}</strong>. The model puts it in {probeGroup === 1 ? className(state.data, 1) : otherGroups}.
        </p>
      )}

      <div className="playground-controls">
        <Slider
          id="lr-slider"
          label="Learning rate"
          value={Math.log10(state.learningRate)}
          min={Math.log10(LEARNING_RATE_RANGE[0])}
          max={Math.log10(LEARNING_RATE_RANGE[1])}
          step={0.1}
          defaultValue={Math.log10(INITIAL.learningRate)}
          format={(log) => short(10 ** log)}
          onChange={(log) => dispatch({ type: 'setLearningRate', learningRate: 10 ** log })}
        />
        <Slider
          id="steps-slider"
          label="Number of steps"
          value={state.steps}
          min={10}
          max={MAX_STEPS}
          step={10}
          defaultValue={INITIAL.steps}
          onChange={(steps) => dispatch({ type: 'setSteps', steps })}
        />
      </div>

      <h4>The loss after every step</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={[0, Math.max(1, shown.lastStep)]}
          yDomain={[0, lossTop]}
          xLabel="step"
          yLabel="loss"
          ariaLabel="Graph of the loss after every training step"
          paths={[{ id: 'loss', points: shown.lossCurve, series: 0, label: 'Log loss on all the points', headIndex: shown.step }]}
        />
      </div>

      <h4>The chance of the second group, as a surface</h4>
      <p className="playground-note">
        The floor is the graph above. The height is the chance (0 to 1) that the model gives to the second group. Every data point is drawn at
        height 0 (first group) or 1 (second group). Drag to turn the picture.
      </p>
      <Surface3D
        x={shown.surface.x}
        y={shown.surface.y}
        z={shown.surface.z}
        xLabel="x₁"
        yLabel="x₂"
        zLabel="chance"
        ariaLabel="The chance of the second group drawn as an S-shaped surface over the two inputs"
        points={shown.surface.points}
        eye={SIDE_VIEW}
        fallbackSrc="/fallback/logistic-surface.png"
        fallbackAlt="An S-shaped surface that is near 0 on one side of the graph and near 1 on the other, with a steep slope along the border"
      />
    </PlaygroundFrame>
  );
}
