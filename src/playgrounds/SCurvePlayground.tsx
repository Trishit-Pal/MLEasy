import { useMemo, useReducer } from 'react';
import { short } from '../components/plot/format';
import { Plot2D, type PlotPath } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { HOURS, HOURS_DOMAIN, INITIAL, STEEPNESS_RANGE, THRESHOLD_RANGE, reduce, view } from './sCurveState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const CHANCE_DOMAIN: [number, number] = [-0.1, 1.1];

/** One input (hours studied) and an S-curve whose steepness and middle the learner sets by hand. */
function SCurvePlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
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
        Right for <strong>{counts.rightPass + counts.rightFail} of {HOURS.length}</strong> students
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
          defaultValue={INITIAL.steepness}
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
          defaultValue={INITIAL.middle}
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
          defaultValue={INITIAL.threshold}
          format={(threshold) => threshold.toFixed(2)}
          onChange={(threshold) => dispatch({ type: 'setThreshold', threshold })}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const SCurvePlayground = withPlaygroundBoundary(SCurvePlaygroundView);
