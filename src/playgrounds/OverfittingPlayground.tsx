import { useMemo, useReducer } from 'react';
import { short } from '../components/plot/format';
import { Plot2D, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { INITIAL, LOSS_CHART_MAX, MAX_DEGREE, X_DOMAIN, Y_DOMAIN, reduce, view, type Verdict } from './overfittingState';

const VERDICT_TEXT: Record<Verdict, string> = {
  'too-simple': 'Too simple (underfitting). The curve cannot follow the pattern, so it is wrong on both kinds of points.',
  'about-right': 'About right. The loss is low on the training points and on the test points.',
  'too-flexible':
    'Too flexible (overfitting). The curve chases the training points, and it is badly wrong on the test points.',
};

/** Fit a curve of a chosen degree to the training points and see how it does on the test points. */
export function OverfittingPlayground() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);

  const points: PlotPoint[] = useMemo(
    () => [
      ...shown.train.map((p) => ({ ...p })),
      ...shown.test.map((p) => ({ ...p, series: 1, shape: 'triangle' as const })),
    ],
    [shown.train, shown.test],
  );

  const curves: PlotPath[] = [{ id: 'fit', points: shown.curve, series: 0, label: `Fitted curve (degree ${shown.usedDegree})` }];
  if (state.showTruth) curves.push({ id: 'truth', points: shown.truth, series: 2, label: 'The real pattern', thin: true });

  // values far above the top of the loss graph are drawn just above it (and cut off), so the line stays drawable
  const capped = (values: { x: number; y: number }[]) => values.map((p) => ({ x: p.x, y: Math.min(p.y, LOSS_CHART_MAX * 1.2) }));
  const lossCurves: PlotPath[] = [
    { id: 'train', points: capped(shown.trainLosses), series: 0, label: 'Training loss', headIndex: shown.usedDegree },
    { id: 'test', points: capped(shown.testLosses), series: 1, label: 'Test loss', headIndex: shown.usedDegree },
  ];

  return (
    <PlaygroundFrame title="How flexible should the model be?" onReset={() => dispatch({ type: 'reset' })} message={shown.message}>
      <Plot2D
        xDomain={X_DOMAIN}
        yDomain={Y_DOMAIN}
        xLabel="x (input)"
        yLabel="y (answer)"
        ariaLabel="Training points, test points and the fitted curve"
        points={points}
        paths={curves}
      />
      <ul className="plot-legend">
        <li>
          <svg width="14" height="14" aria-hidden="true">
            <circle className="plot-mark plot-legend-train" cx="7" cy="7" r="5" />
          </svg>
          Training points (the curve is fitted to these)
        </li>
        <li className="series-1">
          <svg width="14" height="14" aria-hidden="true">
            <polygon className="plot-legend-test" points="7,1 1,12 13,12" />
          </svg>
          Test points (the curve has never seen these)
        </li>
      </ul>

      <p className="playground-readout" role="status">
        Degree {shown.usedDegree} · training loss = {short(shown.trainLoss)} · test loss = {short(shown.testLoss)}
        <br />
        {VERDICT_TEXT[shown.verdict]}
      </p>

      <div className="playground-controls">
        <Slider
          id="degree-slider"
          label="Degree (how flexible the curve is)"
          value={state.degree}
          min={0}
          max={MAX_DEGREE}
          step={1}
          defaultValue={INITIAL.degree}
          onChange={(degree) => dispatch({ type: 'setDegree', degree })}
        />
        <Slider
          id="train-slider"
          label="Number of training points"
          value={state.trainCount}
          min={4}
          max={30}
          step={1}
          defaultValue={INITIAL.trainCount}
          onChange={(trainCount) => dispatch({ type: 'setTrainCount', trainCount })}
        />
      </div>
      <div className="playground-row">
        <button type="button" onClick={() => dispatch({ type: 'newSplit' })}>
          New split
        </button>
        <label>
          <input type="checkbox" checked={state.showTruth} onChange={() => dispatch({ type: 'toggleTruth' })} />
          Show the real pattern
        </label>
      </div>

      <h4>The loss for every degree</h4>
      <p className="playground-note">
        The dots mark the degree you chose. The best degree is where the test loss is lowest: here it is degree{' '}
        {shown.bestDegree}.
      </p>
      <div className="plot-small plot-medium">
        <Plot2D
          xDomain={[0, MAX_DEGREE]}
          yDomain={[0, LOSS_CHART_MAX]}
          xLabel="degree"
          yLabel="loss"
          ariaLabel="Training loss and test loss for every degree from 0 to 12"
          paths={lossCurves}
        />
      </div>
    </PlaygroundFrame>
  );
}
