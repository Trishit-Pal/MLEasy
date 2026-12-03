import { useId, useMemo, useReducer } from 'react';
import { short } from '../components/plot/format';
import { Plot2D, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { INITIAL, SHAPE_ALPHA_RANGE, SHAPE_BEST, SHAPE_MAP, SHAPE_X_DOMAIN, SHAPE_Y_DOMAIN, reduce, view, type ShapePenalty } from './penaltyShapeState';
import { parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const SHAPE_LABELS: Record<ShapePenalty, string> = { lasso: 'Lasso: the diamond', ridge: 'Ridge: the circle' };

/** Two weights only: the loss seen from above, and the shape that the penalty allows. */
function PenaltyShapePlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);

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
          <select id={`${id}-shape`} value={state.penalty} onChange={(event) => { const penalty = parseOptionKey(event.target.value, SHAPE_LABELS); if (penalty) dispatch({ type: 'setPenalty', penalty }); }}>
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
          defaultValue={INITIAL.alpha}
          format={(alpha) => alpha.toFixed(2)}
          onChange={(alpha) => dispatch({ type: 'setAlpha', alpha })}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const PenaltyShapePlayground = withPlaygroundBoundary(PenaltyShapePlaygroundView);
