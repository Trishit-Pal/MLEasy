import { useId, useMemo, useReducer } from 'react';
import { ClassControls } from '../components/plot/ClassControls';
import { percent, plainNumber, short } from '../components/plot/format';
import { Plot2D, type PlotPath } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { useResetKey } from '../components/plot/useResetKey';
import type { ClassDatasetId } from '../ml/classData';
import { INITIAL, LOG_C_RANGE, LOG_GAMMA_RANGE, POINT_CAP, computeModel, reduce, view } from './svmState';
import { parseOption } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const DATASETS: ClassDatasetId[] = ['overlap', 'blobs', 'moons', 'circles', 'xor'];
/** A setting such as 0.01 or 100, written out in full. */
const settingText = (value: number) => (value < 0.01 ? plainNumber(value) : short(value));

/** A border between two groups, the "street" around it, and the points that hold it in place. */
function SvmPlaygroundView() {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, INITIAL);
  // Reset must also clear the file form of the data row, which keeps its own state: a new key builds that row again.
  const { resets, reset } = useResetKey(dispatch, { type: 'reset' });
  const model = useMemo(() => computeModel(state), [state.data, state.kernel, state.logC, state.logGamma]);
  const shown = useMemo(() => view(state, model), [state, model]);
  const isLinear = state.kernel === 'linear';

  const paths: PlotPath[] = [];
  if (shown.boundary) paths.push({ id: 'border', points: shown.boundary, series: 5, label: 'The border' });
  shown.margins.forEach((edge, i) => {
    // another colour number than the border, so that the edges have their own colour and dash pattern
    if (edge) paths.push({ id: `edge-${i}`, points: edge, series: 4, label: i === 0 ? 'The two edges of the street' : '', thin: true });
  });

  return (
    <PlaygroundFrame title="The widest street between two groups" onReset={reset} message={shown.message}>
      <ClassControls key={resets} data={state.data} dispatch={(action) => dispatch({ type: 'data', action })} datasets={DATASETS} cap={POINT_CAP} />
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-kernel`}>Kind of border</label>
          <select id={`${id}-kernel`} value={state.kernel} onChange={(event) => { const kernel = parseOption(event.target.value, ['linear', 'rbf'] as const); if (kernel) dispatch({ type: 'setKernel', kernel }); }}>
            <option value="linear">Straight (linear kernel)</option>
            <option value="rbf">Curved (RBF kernel)</option>
          </select>
        </span>
      </div>

      <div className="plot-square">
        <Plot2D
          xDomain={shown.xDomain}
          yDomain={shown.yDomain}
          xLabel={state.data.csv ? state.data.csv.names[0] : 'first input (x₁)'}
          yLabel={state.data.csv ? state.data.csv.names[1] : 'second input (x₂)'}
          ariaLabel="Points of two groups, the two sides that the support vector machine has found, and rings around the support vectors"
          points={shown.points}
          paths={paths}
          heatmap={shown.regions ?? undefined}
          hint="Points with a ring are the support vectors: only they decide where the border lies. Drag a point to move it. Click to add a point."
          onAddPoint={(p) => dispatch({ type: 'data', action: { type: 'addPoint', p } })}
          onMovePoint={(index, p) => dispatch({ type: 'data', action: { type: 'movePoint', index, p } })}
        />
      </div>

      {shown.accuracy !== null && (
        <p className="playground-readout" role="status">
          Support vectors: <strong>{shown.supportCount}</strong> of {shown.points.length} points
          {isLinear && shown.margin !== null && (
            <>
              {' '}
              · width of the street: <strong>{short(shown.margin)}</strong>
            </>
          )}
          <br />
          Right for {percent(shown.accuracy)} of the points.
          {shown.isTooWide && ' The street is wider than the whole graph: a straight border cannot separate these groups at all.'}
          {shown.isScaled && ' The inputs of your file were scaled first, so the width of the street is in scaled units.'}
        </p>
      )}

      <div className="playground-controls">
        <Slider
          id="c-slider"
          label="C (the cost of a point on the wrong side)"
          value={state.logC}
          min={LOG_C_RANGE[0]}
          max={LOG_C_RANGE[1]}
          step={0.25}
          defaultValue={INITIAL.logC}
          format={(log) => settingText(10 ** log)}
          onChange={(logC) => dispatch({ type: 'setLogC', logC })}
        />
        {!isLinear && (
          <Slider
            id="gamma-slider"
            label="Gamma (how close a point must be to count as near)"
            value={state.logGamma}
            min={LOG_GAMMA_RANGE[0]}
            max={LOG_GAMMA_RANGE[1]}
            step={0.25}
            defaultValue={INITIAL.logGamma}
            format={(log) => settingText(10 ** log)}
            onChange={(logGamma) => dispatch({ type: 'setLogGamma', logGamma })}
          />
        )}
      </div>
    </PlaygroundFrame>
  );
}

export const SvmPlayground = withPlaygroundBoundary(SvmPlaygroundView);
