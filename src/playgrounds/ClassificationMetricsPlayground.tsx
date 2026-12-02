import { useMemo, useState } from 'react';
import { ConfusionTable } from '../components/plot/ConfusionTable';
import { shortOrDash } from '../components/plot/format';
import type { Domain } from '../components/plot/geometry';
import { Plot2D, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { MetricTile } from '../components/plot/MetricTile';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { EXAMPLES, view } from './classificationMetricsState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const SCORE_DOMAIN: Domain = [0, 1];
const CLASS_DOMAIN: Domain = [-0.7, 1.7];
const DIAGONAL: PlotPath = { id: 'chance', points: [{ x: 0, y: 0 }, { x: 1, y: 1 }], series: 5, label: 'Guessing at random', thin: true };
const DEFAULT_THRESHOLD = 0.5;

/** The examples as dots: real "yes" in the top row, real "no" in the bottom row, spread a little so they do not overlap. */
const EXAMPLE_POINTS: PlotPoint[] = EXAMPLES.map((example, i) => ({
  x: example.score,
  y: example.label + (((i * 37) % 11) - 5) * 0.045,
  series: example.label === 1 ? 0 : 1,
  shape: example.label === 1 ? 'circle' : 'square',
}));

/** Slide the threshold and watch the four outcomes, the metrics and the place on the ROC curve. */
function ClassificationMetricsPlaygroundView() {
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD);
  const shown = useMemo(() => view(threshold), [threshold]);
  const { table } = shown;

  const thresholdLine: PlotPath[] = [
    { id: 'threshold', points: [{ x: threshold, y: CLASS_DOMAIN[0] }, { x: threshold, y: CLASS_DOMAIN[1] }], series: 3, label: 'Threshold: a score to the right of it is called "yes"' },
  ];
  const rocPaths: PlotPath[] = [{ id: 'roc', points: shown.roc, series: 0, label: 'ROC curve' }, DIAGONAL];
  const rocMarker: PlotPoint[] = [{ ...shown.current, series: 3, shape: 'diamond' }];

  return (
    <PlaygroundFrame title="Where to draw the line between yes and no" onReset={() => setThreshold(DEFAULT_THRESHOLD)}>
      <div className="plot-medium">
        <Plot2D
          xDomain={SCORE_DOMAIN}
          yDomain={CLASS_DOMAIN}
          xLabel="score given by the model"
          yLabel="real answer (0 = no, 1 = yes)"
          ariaLabel="The score of each example. Real yes examples are in the top row, real no examples in the bottom row."
          points={EXAMPLE_POINTS}
          paths={thresholdLine}
        />
      </div>
      <ul className="plot-legend">
        <li className="series-0">
          <svg width="14" height="14" aria-hidden="true">
            <circle className="legend-mark" cx="7" cy="7" r="5" />
          </svg>
          Really "yes" (top row)
        </li>
        <li className="series-1">
          <svg width="14" height="14" aria-hidden="true">
            <rect className="legend-mark" x="2" y="2" width="10" height="10" />
          </svg>
          Really "no" (bottom row)
        </li>
      </ul>

      <div className="playground-controls">
        <Slider
          id="threshold-slider"
          label="Threshold"
          value={threshold}
          min={0}
          max={1}
          step={0.01}
          defaultValue={DEFAULT_THRESHOLD}
          format={(value) => value.toFixed(2)}
          onChange={setThreshold}
        />
      </div>

      <ConfusionTable
        caption={`Confusion matrix: how the ${EXAMPLES.length} examples were sorted`}
        columnLabels={['Model said "yes"', 'Model said "no"']}
        rowLabels={['Really "yes"', 'Really "no"']}
        table={table}
      />

      <div className="metric-tiles" role="status">
        <MetricTile name="Accuracy" value={shortOrDash(shown.accuracy)} meaning="share of all answers that are right" />
        <MetricTile name="Precision" value={shortOrDash(shown.precision)} meaning={'of everything called "yes", the share that really is'} />
        <MetricTile name="Recall" value={shortOrDash(shown.recall)} meaning={'of everything that really is "yes", the share that was found'} />
        <MetricTile name="F1" value={shortOrDash(shown.f1)} meaning="high only when precision and recall are both high" />
      </div>
      {shown.notes.map((note) => (
        <p key={note} className="playground-note">
          {note}
        </p>
      ))}

      <h4>The ROC curve</h4>
      <p className="playground-note">
        Every threshold is one point on this curve. The diamond is the threshold you chose. Area under the curve ={' '}
        {shortOrDash(shown.auc)} (1 is perfect, 0.5 is guessing).
      </p>
      <div className="plot-roc">
        <Plot2D
          xDomain={SCORE_DOMAIN}
          yDomain={SCORE_DOMAIN}
          xLabel={'false positive rate (share of real "no" called "yes")'}
          yLabel={'recall (share of real "yes" found)'}
          ariaLabel="ROC curve with the chosen threshold marked"
          paths={rocPaths}
          points={rocMarker}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const ClassificationMetricsPlayground = withPlaygroundBoundary(ClassificationMetricsPlaygroundView);
