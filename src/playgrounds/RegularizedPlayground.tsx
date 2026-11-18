import { useId, useMemo, useReducer } from 'react';
import { plainNumber, short } from '../components/plot/format';
import { Plot2D, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import type { Penalty } from '../ml/regularized';
import {
  DEGREE,
  INITIAL,
  LOG_ALPHA_RANGE,
  SHAPE_ALPHA_RANGE,
  SHAPE_BEST,
  SHAPE_INITIAL,
  SHAPE_MAP,
  SHAPE_X_DOMAIN,
  SHAPE_Y_DOMAIN,
  TEST,
  X_DOMAIN,
  Y_DOMAIN,
  reduce,
  reduceShape,
  shapeView,
  view,
  type ShapePenalty,
} from './regularizedState';

const PENALTY_LABELS: Record<Penalty, string> = {
  none: 'No penalty',
  ridge: 'Ridge (squares of the weights)',
  lasso: 'Lasso (sizes of the weights)',
  elastic: 'Elastic net (a mix of both)',
};

/** A strength such as 0.0001 or 100, written out in full. */
const strengthText = (alpha: number) => (alpha < 0.01 ? plainNumber(alpha) : short(alpha));

/** A degree 9 curve through 15 points, with a penalty on its nine weights. */
export function RegularizedPlayground() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
  const hasPenalty = state.penalty !== 'none';

  const points: PlotPoint[] = [...shown.train, ...TEST.map((p) => ({ ...p, series: 1, shape: 'triangle' as const }))];
  const paths: PlotPath[] = [{ id: 'curve', points: shown.curve, series: 0, label: hasPenalty ? 'The curve with the penalty' : 'The curve without a penalty' }];
  if (hasPenalty) paths.push({ id: 'plain', points: shown.plainCurve, series: 5, label: 'The same curve without a penalty', thin: true });

  return (
    <PlaygroundFrame title="A penalty on big weights" onReset={() => dispatch({ type: 'reset' })} message={shown.message}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-penalty`}>Penalty</label>
          <select id={`${id}-penalty`} value={state.penalty} onChange={(event) => dispatch({ type: 'setPenalty', penalty: event.target.value as Penalty })}>
            {Object.entries(PENALTY_LABELS).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        </span>
      </div>

      <Plot2D
        xDomain={X_DOMAIN}
        yDomain={Y_DOMAIN}
        xLabel="x"
        yLabel="y"
        ariaLabel="Training points, test points, and a curve of degree 9 fitted with the chosen penalty"
        points={points}
        paths={paths}
        movable={shown.train.map((_, index) => index)}
        hint="Round points: training data, which the curve is fitted to. You can drag them. Triangles: test data, which the model never sees."
        onMovePoint={(index, p) => dispatch({ type: 'movePoint', index, p })}
      />

      <p className="playground-readout" role="status">
        Training loss: <strong>{short(shown.trainLoss)}</strong> · test loss: <strong>{short(shown.testLoss)}</strong>
        {hasPenalty && (
          <>
            {' '}
            (without a penalty: {short(shown.plainTrainLoss)} and {short(shown.plainTestLoss)})
          </>
        )}
        <br />
        Size of the weights: <strong>{short(shown.weightSize)}</strong>
        {hasPenalty && <> (without a penalty: {short(shown.plainWeightSize)})</>} · weights that are exactly 0: <strong>{shown.zeroCount}</strong> of {DEGREE}
      </p>

      <div className="playground-controls">
        <Slider
          id="alpha-slider"
          label="Strength of the penalty (alpha)"
          value={state.logAlpha}
          min={LOG_ALPHA_RANGE[0]}
          max={LOG_ALPHA_RANGE[1]}
          step={0.25}
          defaultValue={INITIAL.logAlpha}
          format={(logAlpha) => strengthText(10 ** logAlpha)}
          onChange={(logAlpha) => dispatch({ type: 'setLogAlpha', logAlpha })}
          disabled={!hasPenalty}
          hint={hasPenalty ? 'Each step to the right makes the penalty about 1.8 times as strong.' : 'Pick a penalty to use this.'}
        />
        {state.penalty === 'elastic' && (
          <Slider
            id="mix-slider"
            label="Share of the lasso part"
            value={state.mix}
            min={0.1}
            max={0.9}
            step={0.1}
            defaultValue={INITIAL.mix}
            format={(mix) => mix.toFixed(1)}
            onChange={(mix) => dispatch({ type: 'setMix', mix })}
          />
        )}
      </div>

      <h4>The nine weights of the curve</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={[0.4, DEGREE + 0.6]}
          yDomain={shown.barDomain}
          xLabel="weight number (1 belongs to x, 2 to x², … 9 to x⁹)"
          yLabel="weight"
          ariaLabel="The nine weights of the curve drawn as bars"
          bars={shown.bars}
        />
      </div>
      <p className="weight-list" aria-label="The nine weights as numbers">
        {shown.weights.map((weight, k) => (
          <span key={k} className={weight === 0 ? 'is-zero' : ''}>
            w{k + 1} = {short(weight)}
          </span>
        ))}
      </p>
      <p className="playground-note">The scale of the bar graph changes with the weights. Read the numbers at its left side, or the list below it.</p>
    </PlaygroundFrame>
  );
}

const SHAPE_LABELS: Record<ShapePenalty, string> = { lasso: 'Lasso: the diamond', ridge: 'Ridge: the circle' };

/** Two weights only: the loss seen from above, and the shape that the penalty allows. */
export function PenaltyShapePlayground() {
  const id = useId();
  const [state, dispatch] = useReducer(reduceShape, SHAPE_INITIAL);
  const shown = useMemo(() => shapeView(state), [state]);

  const paths: PlotPath[] = [
    { id: 'region', points: shown.region, series: 1, label: state.penalty === 'lasso' ? 'All weights with the same penalty (a diamond)' : 'All weights with the same penalty (a circle)' },
    { id: 'ring', points: shown.lossRing, series: 5, label: 'All weights with the same loss as the answer', thin: true },
  ];
  const points: PlotPoint[] = [
    { ...SHAPE_BEST, series: 5, shape: 'cross' },
    { ...shown.solution, series: 3, shape: 'diamond' },
  ];
  const zeroText = ['Neither weight is 0.', 'One weight is exactly 0.', 'Both weights are exactly 0.'][shown.zeroCount];

  return (
    <PlaygroundFrame title="Why lasso reaches exactly 0" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-shape`}>Penalty</label>
          <select id={`${id}-shape`} value={state.penalty} onChange={(event) => dispatch({ type: 'setPenalty', penalty: event.target.value as ShapePenalty })}>
            {Object.entries(SHAPE_LABELS).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        </span>
      </div>

      <div className="plot-square">
        <Plot2D
          xDomain={SHAPE_X_DOMAIN}
          yDomain={SHAPE_Y_DOMAIN}
          xLabel="first weight (w₁)"
          yLabel="second weight (w₂)"
          ariaLabel="A map of the loss for two weights, with the shape of the penalty and the place where the model ends"
          heatmap={SHAPE_MAP}
          paths={paths}
          points={points}
          movable={[]}
          hint="Dark is a low loss. The cross is the lowest loss: the answer without a penalty. The pink diamond is the answer with the penalty."
        />
      </div>

      <p className="playground-readout" role="status">
        Without a penalty: w₁ = {short(SHAPE_BEST.x)}, w₂ = {short(SHAPE_BEST.y)}
        <br />
        With the penalty: w₁ = <strong>{short(shown.solution.x)}</strong>, w₂ = <strong>{short(shown.solution.y)}</strong>. {zeroText}
      </p>

      <div className="playground-controls">
        <Slider
          id="shape-alpha-slider"
          label="Strength of the penalty (alpha)"
          value={state.alpha}
          min={SHAPE_ALPHA_RANGE[0]}
          max={SHAPE_ALPHA_RANGE[1]}
          step={0.05}
          defaultValue={SHAPE_INITIAL.alpha}
          format={(alpha) => alpha.toFixed(2)}
          onChange={(alpha) => dispatch({ type: 'setAlpha', alpha })}
        />
      </div>
    </PlaygroundFrame>
  );
}
