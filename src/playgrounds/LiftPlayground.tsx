import { useMemo, useReducer } from 'react';
import { percent, short } from '../components/plot/format';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { Surface3D } from '../components/plot/Surface3D';
import { INITIAL, LIFT_RANGE, reduce, view } from './liftState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

/** Stand to the side, so that the low group, the plane and the high group are seen one above the other. */
const SIDE_VIEW = { x: 1.8, y: -1.4, z: 0.5 };

/** A ring around a centre: with a third number (the squared distance from the centre) a flat plane separates the two groups. */
function LiftPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const shown = useMemo(() => view(state), [state]);
  const points3d = useMemo(() => shown.points.map((p, i) => ({ ...p, series: shown.flatPoints[i].series })), [shown.points, shown.flatPoints]);

  return (
    <PlaygroundFrame title="Lift the points, then cut with a flat plane" onReset={() => dispatch({ type: 'reset' })}>
      <p className="playground-note">
        Every point gets a third number: its squared distance from the centre of the graph. This number is drawn as the height. The points in
        the middle stay low, and the points of the ring go up. Move the flat plane between them. Drag to turn the picture.
      </p>
      <Surface3D
        x={shown.plane.x}
        y={shown.plane.y}
        z={shown.plane.z}
        xLabel="x₁"
        yLabel="x₂"
        zLabel="third number"
        ariaLabel="The points of the ring data lifted by their squared distance from the centre, with a flat plane that can separate the two groups"
        points={points3d}
        eye={SIDE_VIEW}
        fallbackSrc="/fallback/svm-lift.png"
        fallbackAlt="One group of points lying low and another group high above it, with a flat plane between the two"
      />

      <div className="playground-controls">
        <Slider
          id="height-slider"
          label="Height of the plane"
          value={state.height}
          min={LIFT_RANGE[0]}
          max={LIFT_RANGE[1]}
          step={0.25}
          defaultValue={INITIAL.height}
          format={(height) => height.toFixed(2)}
          onChange={(height) => dispatch({ type: 'setHeight', height })}
        />
      </div>
      <p className="playground-readout" role="status">
        Points on the right side of the plane: <strong>{percent(shown.accuracy)}</strong>
        <br />
        Seen from above, the plane cuts the lifted points along a circle with a radius of {short(shown.radius)}.
      </p>

      <h4>The same border, seen on the flat graph</h4>
      <div className="plot-square">
        <Plot2D
          xDomain={[0, 10]}
          yDomain={[0, 10]}
          xLabel="first input (x₁)"
          yLabel="second input (x₂)"
          ariaLabel="The ring data seen from above, with the circle where the flat plane cuts the lifted points"
          points={shown.flatPoints}
          paths={[{ id: 'circle', points: shown.circle, series: 5, label: 'Where the plane cuts: a circle on the flat graph' }]}
          movable={[]}
        />
      </div>
    </PlaygroundFrame>
  );
}

export const LiftPlayground = withPlaygroundBoundary(LiftPlaygroundView);
