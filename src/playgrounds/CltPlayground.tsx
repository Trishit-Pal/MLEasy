import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D, type PlotPath } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { short } from '../components/plot/format';
import type { Population } from '../ml/sampling';
import { INITIAL, MAX_AVERAGES, SAMPLE_SIZE_RANGE, baseView, drawsView, reduce } from './cltState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const CHOICES: { id: Population; label: string }[] = [
  { id: 'skewed', label: 'Skewed (wait times)' },
  { id: 'two-bumps', label: 'Two bumps' },
  { id: 'die', label: 'Fair die' },
  { id: 'rare-yes', label: 'Rare yes (10%)' },
];

/** Top graph: chosen population. Bottom graph: distribution of sample means with the CLT bell curve. */
function CltPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const { population, sampleSize, means } = state;
  const base = useMemo(() => baseView(population, sampleSize), [population, sampleSize]);
  const draws = useMemo(() => drawsView({ population, sampleSize, means }, base), [population, sampleSize, means, base]);
  const shown = useMemo(() => ({ ...base, ...draws }), [base, draws]);

  const popPaths: PlotPath[] = useMemo(
    () => [
      ...(base.populationCurve.length > 0 ? [{ id: 'pop-curve', points: base.populationCurve, series: 0, label: 'Population density' }] : []),
      ...base.populationMeanLine,
    ],
    [base],
  );
  const cltPaths: PlotPath[] = useMemo(
    () => [{ id: 'clt-bell', points: base.bellCurve, series: 2, label: 'CLT bell N(μ, σ/√n)' }],
    [base],
  );

  return (
    <PlaygroundFrame
      title="Averages turn bell-shaped as samples grow"
      onReset={() => dispatch({ type: 'reset' })}
      message={shown.notice ? { tone: 'info', text: shown.notice } : null}
    >
      <div className="playground-row" role="group" aria-label="Choose a population">
        <span>Population:</span>
        {CHOICES.map((choice) => (
          <button
            key={choice.id}
            type="button"
            aria-pressed={state.population === choice.id}
            onClick={() => dispatch({ type: 'setPopulation', population: choice.id })}
          >
            {choice.label}
          </button>
        ))}
      </div>

      <Plot2D
        xDomain={shown.xDomain}
        yDomain={shown.populationYDomain}
        xLabel="single draw x"
        yLabel="population"
        ariaLabel="The shape of one draw from the chosen population, with a line at the true mean"
        paths={popPaths}
        bars={shown.populationBars}
        hint="Top graph: one single draw from the population (not an average). The green line marks the true mean μ."
      />

      <Plot2D
        xDomain={shown.xDomain}
        yDomain={shown.sampleYDomain}
        xLabel="sample mean x̄"
        yLabel="density"
        ariaLabel="Histogram of sample averages drawn so far with the Central Limit Theorem bell curve overlaid"
        paths={cltPaths}
        bars={shown.sampleBars}
        hint={`Bottom graph: averages of ${state.sampleSize} draws each. The green curve is the bell curve with mean μ and spread σ / √n.`}
      />

      <div className="playground-controls">
        <Slider
          id="sample-size-slider"
          label="Sample size n"
          value={state.sampleSize}
          min={SAMPLE_SIZE_RANGE[0]}
          max={SAMPLE_SIZE_RANGE[1]}
          step={1}
          defaultValue={INITIAL.sampleSize}
          onChange={(sampleSize) => dispatch({ type: 'setSampleSize', sampleSize })}
        />
      </div>

      <div className="playground-row">
        <button type="button" onClick={() => dispatch({ type: 'draw', howMany: 1 })}>
          Draw 1
        </button>
        <button type="button" onClick={() => dispatch({ type: 'draw', howMany: 100 })}>
          Draw 100
        </button>
        <button type="button" onClick={() => dispatch({ type: 'draw', howMany: 1000 })}>
          Draw 1,000
        </button>
        <button type="button" onClick={() => dispatch({ type: 'clear' })}>
          Start again
        </button>
      </div>

      <p className="playground-readout" role="status">
        {shown.readout}
      </p>

      <div className="metric-tiles" role="group" aria-label="Sample average and spread compared with theory">
        <MetricTile
          name="Mean of averages"
          value={shown.meanOfMeans === null ? 'none yet' : short(shown.meanOfMeans)}
          meaning={`true mean μ = ${short(shown.trueMean)}`}
        />
        <MetricTile
          name="Spread of averages"
          value={shown.spreadOfMeans === null ? 'none yet' : short(shown.spreadOfMeans)}
          meaning={`standard error σ / √n = ${short(shown.trueSe)}`}
        />
        <MetricTile name="Averages kept" value={`${shown.count} / ${MAX_AVERAGES}`} meaning="capped at 5,000 averages" />
      </div>
    </PlaygroundFrame>
  );
}

export const CltPlayground = withPlaygroundBoundary(CltPlaygroundView);
