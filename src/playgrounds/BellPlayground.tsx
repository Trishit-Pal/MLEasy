import { useMemo, useReducer } from 'react';
import { percentTo1, short } from '../components/plot/format';
import { Plot2D, type PlotPath, type PlotPoint } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { BELL_X, INITIAL, MEAN_RANGE, SD_RANGE, reduce, view } from './bellState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

/** Change the mean and the spread of a bell curve, and measure the chance of landing between two bounds. */
function BellPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);

  const peak = Math.max(...shown.curve.map((p) => p.y), ...shown.histogram.map((bar) => bar.height));
  const curve: PlotPath[] = [{ id: 'curve', points: shown.curve, series: 0, label: 'The bell curve' }];
  const bounds: PlotPoint[] = [
    { x: state.a, y: 0, series: 3, shape: 'diamond' },
    { x: state.b, y: 0, series: 3, shape: 'diamond' },
  ];
  const setSpreads = (count: number) => {
    dispatch({ type: 'setA', a: state.mean - count * state.sd });
    dispatch({ type: 'setB', b: state.mean + count * state.sd });
  };
  const inRange = shown.sampleShare === null ? null : Math.round(shown.sampleShare * state.samples);

  return (
    <PlaygroundFrame title="The bell curve" onReset={() => dispatch({ type: 'reset' })}>
      <Plot2D
        xDomain={BELL_X}
        yDomain={[0, Math.max(0.5, peak * 1.1)]}
        xLabel="value"
        yLabel="how common a value is"
        ariaLabel="A bell curve with a shaded area between two bounds"
        paths={curve}
        bars={[...shown.histogram, ...shown.area]}
        points={bounds}
        hint="The two diamonds are the bounds. Drag them left and right, or use the sliders. The shaded area is the chance of a value between them."
        onMovePoint={(index, p) => dispatch(index === 0 ? { type: 'setA', a: p.x } : { type: 'setB', b: p.x })}
      />

      <p className="playground-readout" role="status">
        Chance of a value between {short(shown.low)} and {short(shown.high)} = {percentTo1(shown.probability)}
        {inRange !== null && (
          <>
            <br />
            {inRange} of the {state.samples} random values ({percentTo1(shown.sampleShare ?? 0)}) fell between the bounds.
          </>
        )}
      </p>

      <div className="playground-row">
        <span>Set the bounds to the mean plus and minus:</span>
        <button type="button" onClick={() => setSpreads(1)}>
          1 spread
        </button>
        <button type="button" onClick={() => setSpreads(2)}>
          2 spreads
        </button>
        <button type="button" onClick={() => setSpreads(3)}>
          3 spreads
        </button>
      </div>

      <div className="playground-controls">
        <Slider
          id="mean-slider"
          label="Mean (the middle)"
          value={state.mean}
          min={MEAN_RANGE[0]}
          max={MEAN_RANGE[1]}
          step={0.1}
          defaultValue={INITIAL.mean}
          format={(value) => value.toFixed(1)}
          onChange={(mean) => dispatch({ type: 'setMean', mean })}
        />
        <Slider
          id="spread-slider"
          label="Spread (standard deviation)"
          value={state.sd}
          min={SD_RANGE[0]}
          max={SD_RANGE[1]}
          step={0.1}
          defaultValue={INITIAL.sd}
          format={(value) => value.toFixed(1)}
          onChange={(sd) => dispatch({ type: 'setSd', sd })}
        />
        <Slider
          id="low-slider"
          label="First bound"
          value={state.a}
          min={BELL_X[0]}
          max={BELL_X[1]}
          step={0.1}
          defaultValue={INITIAL.a}
          format={(value) => value.toFixed(1)}
          onChange={(a) => dispatch({ type: 'setA', a })}
        />
        <Slider
          id="high-slider"
          label="Second bound"
          value={state.b}
          min={BELL_X[0]}
          max={BELL_X[1]}
          step={0.1}
          defaultValue={INITIAL.b}
          format={(value) => value.toFixed(1)}
          onChange={(b) => dispatch({ type: 'setB', b })}
        />
        <Slider
          id="samples-slider"
          label="Random values drawn from the curve"
          value={state.samples}
          min={0}
          max={2000}
          step={100}
          defaultValue={INITIAL.samples}
          onChange={(samples) => dispatch({ type: 'setSamples', samples })}
          hint="The pale bars show how many of these values landed in each half-unit."
        />
      </div>
      {state.samples > 0 && (
        <div className="playground-row">
          <button type="button" onClick={() => dispatch({ type: 'newSamples' })}>
            Draw new random values
          </button>
        </div>
      )}
    </PlaygroundFrame>
  );
}

export const BellPlayground = withPlaygroundBoundary(BellPlaygroundView);
