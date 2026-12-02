import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { percentTo1, short } from '../components/plot/format';
import {
  BETA_RANGE,
  GAMMA_SHAPE_RANGE,
  INITIAL,
  RATE_RANGE,
  SAMPLES_MAX,
  UNIFORM_MIN_GAP,
  UNIFORM_RANGE,
  boundsView,
  defaultBounds,
  reduce,
  shapeView,
  type ContinuousKind,
} from './continuousState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const CHOICES: { kind: ContinuousKind; label: string }[] = [
  { kind: 'uniform', label: 'Uniform' },
  { kind: 'exponential', label: 'Exponential' },
  { kind: 'gamma', label: 'Gamma' },
  { kind: 'beta', label: 'Beta' },
];

const MEAN_FORMULA: Record<ContinuousKind, string> = {
  uniform: '(a + b) / 2',
  exponential: '1 / λ',
  gamma: 'α / λ',
  beta: 'a / (a + b)',
};

const VARIANCE_FORMULA: Record<ContinuousKind, string> = {
  uniform: '(b − a)² / 12',
  exponential: '1 / λ²',
  gamma: 'α / λ²',
  beta: 'ab / ((a + b)² (a + b + 1))',
};

/** Pick a continuous density, drag its bounds or sliders, and compare the shaded area against random draws. */
function ContinuousPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const { kind, a, b, rate, shape: gammaShape, betaA, betaB, samples, seed } = state;
  const shape = useMemo(
    () => shapeView({ kind, a, b, rate, shape: gammaShape, betaA, betaB, samples, seed }),
    [kind, a, b, rate, gammaShape, betaA, betaB, samples, seed],
  );
  const rangeView = useMemo(() => boundsView(state, shape), [state, shape]);
  const shown = useMemo(() => ({ ...shape, ...rangeView }), [shape, rangeView]);

  const curve: PlotPath[] = [{ id: 'curve', points: shown.curve, series: 0, label: 'Density curve f(x)' }];
  const bounds: PlotPoint[] = [
    { x: state.low, y: 0, series: 3, shape: 'diamond' },
    { x: state.high, y: 0, series: 3, shape: 'diamond' },
  ];
  const [defaultLow, defaultHigh] = defaultBounds(shown.distribution);
  const stepBound = state.kind === 'beta' ? 0.02 : 0.1;

  return (
    <PlaygroundFrame title="Four continuous density curves" onReset={() => dispatch({ type: 'reset' })}>
      <div className="playground-row" role="group" aria-label="Choose a continuous distribution">
        <span>Distribution:</span>
        {CHOICES.map((choice) => (
          <button
            key={choice.kind}
            type="button"
            aria-pressed={state.kind === choice.kind}
            onClick={() => dispatch({ type: 'setKind', kind: choice.kind })}
          >
            {choice.label}
          </button>
        ))}
      </div>

      <Plot2D
        xDomain={shown.xDomain}
        yDomain={shown.yDomain}
        xLabel="x"
        yLabel="density height f(x)"
        ariaLabel="Continuous density curve with shaded area between two draggable bounds"
        paths={curve}
        bars={[...shown.histogram, ...shown.area]}
        points={bounds}
        hint="Drag the two diamonds left and right, or use the bound sliders. The shaded area is the chance between them."
        onMovePoint={(index, p) => dispatch(index === 0 ? { type: 'setLow', value: p.x } : { type: 'setHigh', value: p.x })}
      />

      <p className="playground-readout" role="status">
        {shown.readout}
      </p>

      <div className="playground-controls">
        {state.kind === 'uniform' && (
          <>
            <Slider
              id="a-slider"
              label="Lower end a"
              value={state.a}
              min={UNIFORM_RANGE[0]}
              max={Number((state.b - UNIFORM_MIN_GAP).toFixed(1))}
              step={0.1}
              defaultValue={INITIAL.a}
              format={(v) => v.toFixed(1)}
              onChange={(a) => dispatch({ type: 'setA', a })}
            />
            <Slider
              id="b-slider"
              label="Upper end b"
              value={state.b}
              min={Number((state.a + UNIFORM_MIN_GAP).toFixed(1))}
              max={UNIFORM_RANGE[1]}
              step={0.1}
              defaultValue={INITIAL.b}
              format={(v) => v.toFixed(1)}
              onChange={(b) => dispatch({ type: 'setB', b })}
            />
          </>
        )}

        {(state.kind === 'exponential' || state.kind === 'gamma') && (
          <Slider
            id="rate-slider"
            label="Rate λ"
            value={state.rate}
            min={RATE_RANGE[0]}
            max={RATE_RANGE[1]}
            step={0.1}
            defaultValue={INITIAL.rate}
            format={(v) => v.toFixed(1)}
            onChange={(rate) => dispatch({ type: 'setRate', rate })}
          />
        )}

        {state.kind === 'gamma' && (
          <Slider
            id="shape-slider"
            label="Shape α (events waited for)"
            value={state.shape}
            min={GAMMA_SHAPE_RANGE[0]}
            max={GAMMA_SHAPE_RANGE[1]}
            step={0.5}
            defaultValue={INITIAL.shape}
            format={(v) => v.toFixed(1)}
            onChange={(shape) => dispatch({ type: 'setShape', shape })}
          />
        )}

        {state.kind === 'beta' && (
          <>
            <Slider
              id="beta-a-slider"
              label="Success count a"
              value={state.betaA}
              min={BETA_RANGE[0]}
              max={BETA_RANGE[1]}
              step={1}
              defaultValue={INITIAL.betaA}
              onChange={(a) => dispatch({ type: 'setBetaA', a })}
            />
            <Slider
              id="beta-b-slider"
              label="Failure count b"
              value={state.betaB}
              min={BETA_RANGE[0]}
              max={BETA_RANGE[1]}
              step={1}
              defaultValue={INITIAL.betaB}
              onChange={(b) => dispatch({ type: 'setBetaB', b })}
            />
          </>
        )}

        <Slider
          id="low-slider"
          label="First bound"
          value={state.low}
          min={shown.xDomain[0]}
          max={shown.xDomain[1]}
          step={stepBound}
          defaultValue={defaultLow}
          format={(v) => v.toFixed(2)}
          onChange={(value) => dispatch({ type: 'setLow', value })}
        />
        <Slider
          id="high-slider"
          label="Second bound"
          value={state.high}
          min={shown.xDomain[0]}
          max={shown.xDomain[1]}
          step={stepBound}
          defaultValue={defaultHigh}
          format={(v) => v.toFixed(2)}
          onChange={(value) => dispatch({ type: 'setHigh', value })}
        />
        <Slider
          id="samples-slider"
          label="Random values drawn from the curve"
          value={state.samples}
          min={0}
          max={SAMPLES_MAX}
          step={100}
          defaultValue={INITIAL.samples}
          onChange={(samples) => dispatch({ type: 'setSamples', samples })}
          hint="The pale bars show the density of values drawn from this curve."
        />
      </div>

      {state.samples > 0 && (
        <div className="playground-row">
          <button type="button" onClick={() => dispatch({ type: 'newSamples' })}>
            Draw new random values
          </button>
        </div>
      )}

      <div className="metric-tiles" role="status" aria-label="Mean, variance, spread and shaded chance">
        <MetricTile name="Chance in range" value={percentTo1(shown.probability)} meaning={`area from ${short(shown.low)} to ${short(shown.high)}`} />
        <MetricTile name="Mean" value={short(shown.mean)} meaning={MEAN_FORMULA[state.kind]} />
        <MetricTile name="Variance" value={short(shown.variance)} meaning={VARIANCE_FORMULA[state.kind]} />
        <MetricTile name="Spread σ" value={short(shown.spread)} meaning="square root of the variance" />
      </div>
    </PlaygroundFrame>
  );
}

export const ContinuousPlayground = withPlaygroundBoundary(ContinuousPlaygroundView);
