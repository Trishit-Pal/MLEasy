import { useMemo, useReducer } from 'react';
import { plural, short } from '../components/plot/format';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { INITIAL, SURFACE_ROUNDS_RANGE, computeModel, reduce, view } from './boostedSurfaceState';
import { STAIRS_VIEW } from './stairsState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

/** Two inputs: the sum of small trees as a surface that gets finer with every tree. */
function BoostedSurfacePlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const model = useMemo(() => computeModel(), []);
  const shown = useMemo(() => view(state, model), [state, model]);

  return (
    <PlaygroundFrame title="Many small staircases added up" onReset={() => dispatch({ type: 'reset' })}>
      <p className="playground-note">
        Every dot is one person: age, salary, and the money spent on travel in a month (the height). Each tree has a depth of 2, so it is a
        staircase of at most four boxes. The surface is the start value plus a share (0.3) of every tree so far. Drag to turn the picture.
      </p>
      <Surface3D
        x={shown.surface.x}
        y={shown.surface.y}
        z={shown.surface.z}
        xLabel="age"
        yLabel="salary (thousands)"
        zLabel="money spent"
        ariaLabel="The prediction of gradient boosting over age and salary: a surface of many small flat steps that follows the dots more closely with every tree"
        points={shown.surface.points}
        eye={STAIRS_VIEW}
        fallbackSrc="/fallback/boosting-surface.png"
        fallbackAlt="A surface made of many small flat steps that rises towards one corner, with dots for the people close to it"
      />
      <p className="playground-readout" role="status">
        {plural(state.rounds, 'tree', 'trees')} added up · loss: <strong>{short(shown.loss)}</strong>
      </p>
      <div className="playground-controls">
        <Slider
          id="surface-trees-slider"
          label="Number of trees"
          value={state.rounds}
          min={SURFACE_ROUNDS_RANGE[0]}
          max={SURFACE_ROUNDS_RANGE[1]}
          step={1}
          defaultValue={INITIAL.rounds}
          onChange={(rounds) => dispatch({ type: 'setRounds', rounds })}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const BoostedSurfacePlayground = withPlaygroundBoundary(BoostedSurfacePlaygroundView);
