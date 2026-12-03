import { useId, useMemo, useReducer } from 'react';
import { short, shortOrDash } from '../components/plot/format';
import { paddedDomain } from '../components/plot/geometry';
import { Plot2D, type PlotLine, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { TrainTestLegend } from '../components/plot/TrainTestLegend';
import { INITIAL, POINTS, reduce, view } from './splitState';
import { parseOption } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const X_DOMAIN = paddedDomain(POINTS.map((p) => p.x));
const Y_DOMAIN = paddedDomain(POINTS.map((p) => p.y));

/** Keep some points aside for testing: once (hold-out), or in turns (k-fold cross-validation). */
function SplitPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
  const isKFold = state.mode === 'kfold';

  const points: PlotPoint[] = useMemo(
    () => [...shown.train.map((p) => ({ ...p })), ...shown.test.map((p) => ({ ...p, series: 1, shape: 'triangle' as const }))],
    [shown.train, shown.test],
  );
  const lines: PlotLine[] = shown.line ? [{ id: 'model', ...shown.line, style: 'model', label: 'Line fitted to the training points only' }] : [];

  return (
    <PlaygroundFrame title="Keep some points for testing" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-mode`}>Method</label>
          <select id={`${id}-mode`} value={state.mode} onChange={(event) => { const mode = parseOption(event.target.value, ['holdout', 'kfold'] as const); if (mode) dispatch({ type: 'setMode', mode }); }}>
            <option value="holdout">One split (train and test)</option>
            <option value="kfold">K folds (cross-validation)</option>
          </select>
        </span>
        <button type="button" onClick={() => dispatch({ type: 'shuffle' })}>
          Shuffle again
        </button>
      </div>

      <Plot2D
        xDomain={X_DOMAIN}
        yDomain={Y_DOMAIN}
        xLabel="Hours studied"
        yLabel="Exam score"
        ariaLabel="Training points, test points, and the line fitted to the training points"
        points={points}
        lines={lines}
        showErrorsFor={undefined}
      />
      <TrainTestLegend trainText="Training points (the line is fitted to these)" testText="Test points (kept aside, used only to check the line)" />

      <p className="playground-readout" role="status">
        {isKFold ? `Fold ${state.fold + 1} of ${state.k} is the test fold · ` : ''}
        {shown.train.length} points for training, {shown.test.length} for testing · training loss = {shortOrDash(shown.trainLoss)} · test
        loss = {shortOrDash(shown.testLoss)}
        {isKFold && shown.foldRange && (
          <>
            <br />
            Average test loss of all {state.k} folds = {shortOrDash(shown.averageTestLoss)} (the folds go from {short(shown.foldRange[0])} to{' '}
            {short(shown.foldRange[1])})
          </>
        )}
      </p>

      {isKFold && (
        <div className="fold-strip" role="group" aria-label="Pick the fold that is used for testing">
          {shown.folds.map((fold, index) => (
            <button key={index} type="button" aria-pressed={index === state.fold} onClick={() => dispatch({ type: 'setFold', fold: index })}>
              Fold {index + 1}
              <span>test loss {short(fold.testLoss)}</span>
            </button>
          ))}
        </div>
      )}

      <div className="playground-controls">
        {isKFold ? (
          <Slider
            id="k-slider"
            label="Number of folds (k)"
            value={state.k}
            min={2}
            max={10}
            step={1}
            defaultValue={INITIAL.k}
            onChange={(k) => dispatch({ type: 'setK', k })}
          />
        ) : (
          <Slider
            id="share-slider"
            label="Share kept for testing"
            value={state.testShare}
            min={0.1}
            max={0.5}
            step={0.05}
            defaultValue={INITIAL.testShare}
            format={(value) => `${Math.round(value * 100)}%`}
            onChange={(testShare) => dispatch({ type: 'setTestShare', testShare })}
          />
        )}
      </div>
    </PlaygroundFrame>
  );
}

export const SplitPlayground = withPlaygroundBoundary(SplitPlaygroundView);
