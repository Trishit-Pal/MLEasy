import { useId, useMemo, useReducer } from 'react';
import { NO_VALUE, short } from '../components/plot/format';
import { Playback } from '../components/plot/Playback';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { OPTIMIZER_LABELS, SCHEDULE_LABELS, type Hyper } from '../ml/optimizers';
import { SURFACES } from '../ml/surfaces';
import { computePictures, computeRuns, initialState, reachedLabel, reduce, view, type Control, type OptimizerConfig } from './optimizerState';
import { parseOption, parseOptionKey } from '../components/plot/select';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

type HyperControl = Exclude<Control, 'steps' | 'schedule'>;
const SLIDERS: Record<HyperControl, { id: string; label: string; min: number; max: number; step: number; digits: number }> = {
  learningRate: { id: 'lr-slider', label: 'Learning rate', min: 0.001, max: 0.3, step: 0.001, digits: 3 },
  momentum: { id: 'momentum-slider', label: 'Momentum (how much speed is kept)', min: 0, max: 0.99, step: 0.01, digits: 2 },
  decay: { id: 'decay-slider', label: 'Decay (how long old gradients are remembered)', min: 0.5, max: 0.999, step: 0.001, digits: 3 },
  beta1: { id: 'beta1-slider', label: 'Beta 1 (memory of the gradient direction)', min: 0, max: 0.99, step: 0.01, digits: 2 },
  beta2: { id: 'beta2-slider', label: 'Beta 2 (memory of the gradient size)', min: 0.9, max: 0.9999, step: 0.0001, digits: 4 },
};

/** The playground of the optimization lessons: optimizers walking down a surface, side by side. */
function OptimizerPlaygroundView(config: OptimizerConfig) {
  const id = useId();
  const [state, dispatch] = useReducer(reduce, config, initialState);
  const first = useMemo(() => initialState(config), [config]);
  const surface = SURFACES[state.surface];

  // The walks only run again when something that changes them changes, not on every playback frame.
  const runs = useMemo(
    () => computeRuns(state),
    [state.surface, state.start, state.hyper, state.steps, state.schedule, state.enabled],
  );
  const shown = useMemo(() => view(state, runs), [state, runs]);

  // The map and the 3D grid are only made again when the surface changes.
  const { map, grid3d } = useMemo(() => computePictures(state), [state.surface]);
  const { startMarker, ratePath } = shown;

  const hasSchedule = config.controls.includes('schedule');
  const hyperControls = config.controls.filter((control): control is HyperControl => control in SLIDERS);

  return (
    <PlaygroundFrame title="Walk down the loss surface" onReset={() => dispatch({ type: 'reset' })} message={shown.message}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-surface`}>Surface</label>
          <select
            id={`${id}-surface`}
            value={state.surface}
            onChange={(event) => { const surface = parseOption(event.target.value, config.surfaces); if (surface) dispatch({ type: 'setSurface', surface }); }}
          >
            {config.surfaces.map((surfaceId) => (
              <option key={surfaceId} value={surfaceId}>
                {SURFACES[surfaceId].label}
              </option>
            ))}
          </select>
        </span>
        {hasSchedule && (
          <span className="field">
            <label htmlFor={`${id}-schedule`}>Schedule</label>
            <select
              id={`${id}-schedule`}
              value={state.schedule}
              onChange={(event) => { const schedule = parseOptionKey(event.target.value, SCHEDULE_LABELS); if (schedule) dispatch({ type: 'setSchedule', schedule }); }}
            >
              {Object.entries(SCHEDULE_LABELS).map(([scheduleId, label]) => (
                <option key={scheduleId} value={scheduleId}>
                  {label}
                </option>
              ))}
            </select>
          </span>
        )}
      </div>
      <p className="playground-note">{surface.about} Dark colours are low ground. Yellow is high ground.</p>

      <Plot2D
        xDomain={surface.xDomain}
        yDomain={surface.yDomain}
        xLabel="w1 (first parameter)"
        yLabel="w2 (second parameter)"
        ariaLabel={`Map of the surface "${surface.label}" seen from above, with the path of each optimizer`}
        heatmap={map}
        paths={shown.paths}
        points={startMarker}
        hint="The square is where the walk starts. Click on the map, or drag the square, to start somewhere else."
        onAddPoint={(p) => dispatch({ type: 'setStart', p })}
        onMovePoint={(_, p) => dispatch({ type: 'setStart', p })}
      />

      <Playback
        length={shown.lastStep + 1}
        index={shown.stepIndex}
        onIndex={(i) => dispatch({ type: 'setStepIndex', i })}
        stepLabel={(step) => `Step ${step} of ${shown.lastStep}`}
      />

      <div className="table-scroll">
        <table className="optimizer-table">
          <thead>
            <tr>
              <th scope="col">Optimizer</th>
              <th scope="col">Loss at this step</th>
              <th scope="col">Almost at the bottom after</th>
            </tr>
          </thead>
          <tbody>
            {config.optimizers.map((optimizerId) => {
              const row = shown.rows.find((r) => r.id === optimizerId);
              const canSwitchOff = !(row && shown.rows.length === 1);
              return (
                <tr key={optimizerId}>
                  <th scope="row">
                    <label className={`optimizer-name series-${row?.series ?? 0}`}>
                      {config.optimizers.length > 1 && (
                        <input
                          type="checkbox"
                          checked={row !== undefined}
                          disabled={!canSwitchOff}
                          onChange={() => dispatch({ type: 'toggleOptimizer', id: optimizerId })}
                        />
                      )}
                      {row && (
                        <svg width="30" height="10" aria-hidden="true" className="plot-path">
                          <line className="plot-path-line" x1="1" y1="5" x2="29" y2="5" />
                        </svg>
                      )}
                      {OPTIMIZER_LABELS[optimizerId]}
                    </label>
                  </th>
                  <td>{row ? short(row.valueNow) : NO_VALUE}</td>
                  <td>{row ? reachedLabel(row.reachedAt, row.diverged) : NO_VALUE}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="playground-controls">
        {hyperControls.map((control) => {
          const slider = SLIDERS[control];
          return (
            <Slider
              key={control}
              id={slider.id}
              label={slider.label}
              value={state.hyper[control as keyof Hyper]}
              min={slider.min}
              max={slider.max}
              step={slider.step}
              defaultValue={first.hyper[control as keyof Hyper]}
              format={(value) => value.toFixed(slider.digits)}
              onChange={(value) => dispatch({ type: 'setHyper', key: control, value })}
            />
          );
        })}
        {config.controls.includes('steps') && (
          <Slider
            id="steps-slider"
            label="Number of steps"
            value={state.steps}
            min={1}
            max={500}
            step={1}
            defaultValue={first.steps}
            onChange={(steps) => dispatch({ type: 'setSteps', steps })}
          />
        )}
      </div>

      {hasSchedule && (
        <>
          <h4>The learning rate at every step</h4>
          <div className="plot-small">
            <Plot2D
              xDomain={[0, Math.max(1, state.steps)]}
              yDomain={[0, state.hyper.learningRate * 1.1]}
              xLabel="step"
              yLabel="learning rate"
              ariaLabel="Graph of the learning rate used at each step"
              paths={ratePath}
            />
          </div>
        </>
      )}

      <h4>The same walk in 3D</h4>
      <p className="playground-note">The height is the loss. Each coloured path is one optimizer. Drag the graph to turn it.</p>
      <Surface3D
        x={grid3d.x}
        y={grid3d.y}
        z={grid3d.z}
        paths={shown.paths3d}
        zScale={surface.scale}
        xLabel="w1"
        yLabel="w2"
        zLabel="loss"
        ariaLabel={`3D graph of the surface "${surface.label}" with the path of each optimizer`}
        fallbackSrc={`/fallback/surface-${surface.id}.png`}
        fallbackAlt={`A 3D picture of the surface "${surface.label}". ${surface.about}`}
      />
    </PlaygroundFrame>
  );
}

export const OptimizerPlayground = withPlaygroundBoundary(OptimizerPlaygroundView);
