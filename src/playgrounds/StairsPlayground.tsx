import { useMemo, useReducer } from 'react';
import { plural, short } from '../components/plot/format';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { INITIAL, STAIRS_DEPTH_RANGE, STAIRS_VIEW, reduce, view } from './stairsState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

/** A tree that predicts a number from two inputs: the floor is cut into boxes, and every box gets one height. */
function StairsPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);

  return (
    <PlaygroundFrame title="Boxes on the floor, one height for each" onReset={() => dispatch({ type: 'reset' })}>
      <p className="playground-note">
        Every dot is one person: age, salary, and the money spent on travel in a month (the height). The tree cuts the floor into boxes with
        its questions. In every box it answers with the mean of the people there. Drag to turn the picture.
      </p>
      <Surface3D
        x={shown.surface.x}
        y={shown.surface.y}
        z={shown.surface.z}
        xLabel="age"
        yLabel="salary (thousands)"
        zLabel="money spent"
        ariaLabel="The answer of a regression tree over age and salary: flat boxes at different heights, like a staircase"
        points={shown.surface.points}
        eye={STAIRS_VIEW}
        fallbackSrc="/fallback/tree-stairs.png"
        fallbackAlt="A surface made of a few flat boxes at different heights, with dots for the people scattered around them"
      />
      <p className="playground-readout" role="status">
        {plural(shown.leaves, 'box', 'boxes')} · loss: <strong>{short(shown.loss)}</strong>
      </p>
      <div className="playground-controls">
        <Slider
          id="stairs-depth-slider"
          label="Most questions in a row (depth)"
          value={state.maxDepth}
          min={STAIRS_DEPTH_RANGE[0]}
          max={STAIRS_DEPTH_RANGE[1]}
          step={1}
          defaultValue={INITIAL.maxDepth}
          onChange={(maxDepth) => dispatch({ type: 'setMaxDepth', maxDepth })}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const StairsPlayground = withPlaygroundBoundary(StairsPlaygroundView);
