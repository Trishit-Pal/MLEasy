import { useMemo, useState } from 'react';
import { short } from '../components/plot/format';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { ACTIVATION_DOMAIN, view } from './activationState';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';

const VALUE_DOMAIN: [number, number] = [-1.25, 3.25];

/** The four activation functions and their slopes, with a movable input. */
function ActivationPlaygroundView() {
  const [z, setZ] = useState(1);
  const shown = useMemo(() => view(z), [z]);
  const inGraph = (y: number) => y >= VALUE_DOMAIN[0] && y <= VALUE_DOMAIN[1];

  return (
    <PlaygroundFrame title="Four activation functions and their slopes" onReset={() => setZ(1)} message={null}>
      <div className="plot-small">
        <Plot2D
          xDomain={ACTIVATION_DOMAIN}
          yDomain={VALUE_DOMAIN}
          xLabel="the weighted sum z that comes in"
          yLabel="what the neuron sends on"
          ariaLabel="Four curves: the step, the sigmoid, tanh and ReLU, each with a mark at the chosen input"
          paths={shown.curves.map((curve) => ({ ...curve, points: curve.points.filter((p) => inGraph(p.y)) }))}
          points={shown.marks.filter((mark) => inGraph(mark.y))}
        />
      </div>

      <div className="playground-controls">
        <Slider
          id="activation-input-slider"
          label="The weighted sum z"
          value={shown.z}
          min={ACTIVATION_DOMAIN[0]}
          max={ACTIVATION_DOMAIN[1]}
          step={0.1}
          defaultValue={1}
          format={short}
          onChange={setZ}
        />
      </div>

      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Function</th>
              <th scope="col">Output for z = {short(shown.z)}</th>
              <th scope="col">Slope there</th>
            </tr>
          </thead>
          <tbody>
            {shown.rows.map((row) => (
              <tr key={row.id}>
                <th scope="row">{row.name}</th>
                <td>{short(row.value)}</td>
                <td>{short(row.slope)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h4>The slopes</h4>
      <div className="plot-small">
        <Plot2D
          xDomain={ACTIVATION_DOMAIN}
          yDomain={[-0.05, 1.1]}
          xLabel="the weighted sum z that comes in"
          yLabel="slope of the function"
          ariaLabel="The slope of each of the four functions, each with a mark at the chosen input"
          paths={shown.slopes}
          points={shown.slopeMarks}
        />
      </div>
      <p className="playground-note">
        A weight learns through the slope of its neuron. Where the slope is almost 0, the neuron learns almost nothing. The step has a slope of
        0 on both sides of its jump, so a network of step neurons cannot be trained with gradient descent.
      </p>
    </PlaygroundFrame>
  );
}

export const ActivationPlayground = withPlaygroundBoundary(ActivationPlaygroundView);
