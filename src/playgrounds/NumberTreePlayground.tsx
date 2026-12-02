import { useMemo, useReducer } from 'react';
import { plural, short } from '../components/plot/format';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { TreeDiagram } from '../components/plot/TreeDiagram';
import { INITIAL, NUMBER_DEPTH_RANGE, WAVY, reduce, view } from './numberTreeState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

/** A tree that predicts a number from one input: a staircase. */
function NumberTreePlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);

  return (
    <PlaygroundFrame title="A tree that predicts a number" onReset={() => dispatch({ type: 'reset' })}>
      <Plot2D
        xDomain={shown.xDomain}
        yDomain={shown.yDomain}
        xLabel="x"
        yLabel="y"
        ariaLabel="Data points that follow a wave, and the step-shaped line that a regression tree predicts"
        points={WAVY}
        paths={[{ id: 'steps', points: shown.steps, series: 1, label: 'The answer of the tree: one flat step for every leaf' }]}
        movable={[]}
      />
      <p className="playground-readout" role="status">
        The tree has {plural(shown.leaves, 'leaf', 'leaves')}, so the line has {plural(shown.leaves, 'step', 'steps')}. Loss on these points:{' '}
        <strong>{short(shown.loss)}</strong>
      </p>
      <div className="playground-controls">
        <Slider
          id="number-depth-slider"
          label="Most questions in a row (depth)"
          value={state.maxDepth}
          min={NUMBER_DEPTH_RANGE[0]}
          max={NUMBER_DEPTH_RANGE[1]}
          step={1}
          defaultValue={INITIAL.maxDepth}
          onChange={(maxDepth) => dispatch({ type: 'setMaxDepth', maxDepth })}
        />
      </div>
      {shown.leaves <= 8 && <TreeDiagram tree={shown.tree} inputNames={['x', 'x']} ariaLabel="The regression tree: every leaf answers with the mean of its points" />}
      {shown.leaves > 8 && <p className="playground-note">The tree now has too many boxes to draw here. Lower the depth to see it.</p>}
    </PlaygroundFrame>
  );
}

export const NumberTreePlayground = withPlaygroundBoundary(NumberTreePlaygroundView);
