import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  INITIAL,
  PREV_RANGE,
  TEMP_RANGE,
  reduce,
  viewCalibration,
  viewImbalance,
  type RocCalMode,
} from './rocCalibrationState';

const MODES: { id: RocCalMode; label: string }[] = [
  { id: 'calibration', label: 'Calibration curve, Brier & log loss' },
  { id: 'imbalance', label: 'Class imbalance: Precision vs ROC' },
];

function RocCalibrationPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const cal = useMemo(() => (state.mode === 'calibration' ? viewCalibration(state) : null), [state]);
  const imb = useMemo(() => (state.mode === 'imbalance' ? viewImbalance(state) : null), [state]);

  return (
    <PlaygroundFrame title="Calibration curves, Brier score and class imbalance" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose evaluation lens">
        <span>Focus:</span>
        {MODES.map((m) => (
          <button
            key={m.id}
            type="button"
            aria-pressed={state.mode === m.id}
            onClick={() => dispatch({ type: 'setMode', mode: m.id })}
          >
            {m.label}
          </button>
        ))}
      </div>

      {state.mode === 'calibration' && cal ? (
        <>
          <div className="playground-controls">
            <Slider
              id="rc-temp-slider"
              label="Temperature calibration T (1.0 = raw over-confident model)"
              value={state.temperature}
              min={TEMP_RANGE[0]}
              max={TEMP_RANGE[1]}
              step={0.1}
              defaultValue={INITIAL.temperature}
              format={(v) => v.toFixed(1)}
              onChange={(temp) => dispatch({ type: 'setTemperature', temp })}
            />
          </div>

          <div className="playground-readout" role="status">
            <span>
              T = {state.temperature.toFixed(1)} | ROC AUC = <strong>{cal.auc.toFixed(4)}</strong> (unchanged) | Brier ={' '}
              <strong>{cal.brier.toFixed(4)}</strong> | Log loss = <strong>{cal.loss.toFixed(4)}</strong>
            </span>
          </div>

          <Plot2D
            xDomain={[0, 1]}
            yDomain={[0, 1]}
            xLabel="Mean predicted probability per bin"
            yLabel="Observed fraction of positives"
            ariaLabel={`Calibration reliability curve at T = ${state.temperature.toFixed(1)}: log loss ${cal.loss.toFixed(4)}, Brier ${cal.brier.toFixed(4)}`}
            lines={cal.lines}
            paths={cal.paths}
            points={cal.points}
            hint="Dashed diagonal = well-calibrated probabilities. Temperature scaling softens extreme wrong scores, slashing log loss while leaving ROC AUC identical."
          />

          <div className="metric-tiles" role="group" aria-label="Calibration and scoring metrics">
            <MetricTile name="ROC AUC" value={cal.auc.toFixed(4)} meaning="Depends only on ranking order, blind to miscalibration" />
            <MetricTile name="Brier score" value={cal.brier.toFixed(4)} meaning="Mean squared probability error (lower is sharper & calibrated)" />
            <MetricTile name="Log loss" value={cal.loss.toFixed(4)} meaning="Heavily penalizes confident wrong 0.90/0.12 predictions" />
          </div>
        </>
      ) : imb ? (
        <>
          <div className="playground-controls">
            <Slider
              id="rc-prev-slider"
              label="Positive class prevalence"
              value={state.prevalence}
              min={PREV_RANGE[0]}
              max={PREV_RANGE[1]}
              step={0.01}
              defaultValue={INITIAL.prevalence}
              format={(v) => `${(v * 100).toFixed(0)}%`}
              onChange={(prev) => dispatch({ type: 'setPrevalence', prev })}
            />
          </div>

          <div className="playground-readout" role="status">
            <span>
              At <strong>{(state.prevalence * 100).toFixed(0)}%</strong> positives (fixed TPR 90%, FPR 5%): Precision drops to{' '}
              <strong>{(imb.stats.precision * 100).toFixed(1)}%</strong> while naive all-zero accuracy hits{' '}
              <strong>{(imb.stats.naiveAllNegativeAccuracy * 100).toFixed(1)}%</strong>
            </span>
          </div>

          <Plot2D
            xDomain={[1, 50]}
            yDomain={[0, 100]}
            xLabel="Share of positive examples in dataset (%)"
            yLabel="Percentage (%)"
            ariaLabel={`Class imbalance impact: at ${(state.prevalence * 100).toFixed(0)}% positives precision is ${(imb.stats.precision * 100).toFixed(1)}%`}
            paths={imb.paths}
            points={imb.points}
            hint="Notice the flat blue ROC AUC reference vs the steep drop in Precision as positive cases grow rare."
          />

          <div className="metric-tiles" role="group" aria-label="Class imbalance metrics">
            <MetricTile name="Precision (PPV)" value={`${(imb.stats.precision * 100).toFixed(1)}%`} meaning="Fraction of predicted positives that are truly positive" />
            <MetricTile name="Naive zero-model accuracy" value={`${(imb.stats.naiveAllNegativeAccuracy * 100).toFixed(1)}%`} meaning="Saying 'no fraud ever' looks high when positives are 1%" />
            <MetricTile name="Model sensitivity / FPR" value="90.0% / 5.0%" meaning="Unchanged across class balance, so ROC stays identical" />
          </div>
        </>
      ) : null}
    </PlaygroundFrame>
  );
}

export const RocCalibrationPlayground = withPlaygroundBoundary(RocCalibrationPlaygroundView);
