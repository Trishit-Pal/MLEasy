import { useId, useMemo, useState } from 'react';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Surface3D } from '../components/plot/Surface3D';
import { view } from './featureSpaceState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

/** The data runs along the diagonal of the 3D box. The usual corner view looks straight down that diagonal, so we stand to the side. */
const SIDE_VIEW = { x: 1.7, y: -1.5, z: 0.7 };

/** The stopping-distance data in 3D: speed and speed² on the floor, the distance as the height. */
function FeatureSpacePlaygroundView() {
  const id = useId();
  const [degree, setDegree] = useState<1 | 2>(2);
  const space = useMemo(() => view(degree), [degree]);

  return (
    <PlaygroundFrame title="The curve is a flat plane" onReset={() => setDegree(2)}>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-model`}>Model</label>
          <select id={`${id}-model`} value={degree} onChange={(event) => setDegree(event.target.value === '1' ? 1 : 2)}>
            <option value={2}>Degree 2: uses speed and speed²</option>
            <option value={1}>Degree 1: uses speed only</option>
          </select>
        </span>
      </div>
      <p className="playground-note">
        Every dot is one car. The floor has two inputs: the speed, and the speed multiplied by itself (divided by 100, to keep the numbers small). The height is the distance to stop. The
        coloured sheet is the model. The orange line is the curve from the graph above. Drag to turn the picture.
      </p>
      <Surface3D
        x={space.x}
        y={space.y}
        z={space.z}
        xLabel="speed"
        yLabel="speed² ÷ 100"
        zLabel="distance"
        ariaLabel="The stopping-distance data drawn with speed and speed squared as two inputs, and the model as a flat plane"
        points={space.points}
        eye={SIDE_VIEW}
        path={degree === 2 ? space.curve : undefined}
        fallbackSrc="/fallback/polynomial-plane.png"
        fallbackAlt="Dots that rise along a curved path on the floor, with a flat tilted plane passing through them"
      />
    </PlaygroundFrame>
  );
}

export const FeatureSpacePlayground = withPlaygroundBoundary(FeatureSpacePlaygroundView);
