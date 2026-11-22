import type { Network } from '../../ml/mlp';
import { short } from './format';
import { layoutNetwork, lineWidthOf } from './networkLayout';

type Props = {
  network: Network;
  inputNames: string[];
  outputName: string;
  ariaLabel: string;
};

const BOX = { width: 560, height: 260 };

/**
 * A network as a picture: circles for the inputs and neurons, one line for every weight.
 * A thicker line is a bigger weight. A positive weight is a solid line in the first colour, a negative weight a dashed line in the second.
 */
export function NetworkDiagram({ network, inputNames, outputName, ariaLabel }: Props) {
  const sizes = [network.layers[0]?.weights[0]?.length ?? 0, ...network.layers.map((layer) => layer.biases.length)];
  const { nodes, edges, radius } = layoutNetwork(sizes, BOX);
  const biggest = Math.max(0, ...network.layers.flatMap((layer) => layer.weights.flat().map(Math.abs)).filter(Number.isFinite));
  const lastLayer = sizes.length - 1;

  return (
    <svg className="network-diagram" viewBox={`0 0 ${BOX.width} ${BOX.height}`} role="img" aria-label={ariaLabel}>
      {edges.map((edge) => {
        const weight = network.layers[edge.layer].weights[edge.to][edge.from];
        return (
          <line
            key={`${edge.layer}-${edge.from}-${edge.to}`}
            x1={edge.x1}
            y1={edge.y1}
            x2={edge.x2}
            y2={edge.y2}
            stroke={weight < 0 ? 'var(--s1)' : 'var(--s0)'}
            strokeWidth={lineWidthOf(weight, biggest)}
            strokeDasharray={weight < 0 ? '9 7' : undefined}
            strokeLinecap={weight < 0 ? 'butt' : 'round'}
          >
            {/* one single string: React does not accept several pieces inside a title */}
            <title>{`weight ${short(weight)}`}</title>
          </line>
        );
      })}
      {nodes.map((node) => (
        <g key={`${node.layer}-${node.index}`}>
          <circle cx={node.x} cy={node.y} r={radius} fill="var(--surface-strong)" stroke="var(--text)" strokeWidth="2">
            {node.layer > 0 && <title>{`bias ${short(network.layers[node.layer - 1].biases[node.index])}`}</title>}
          </circle>
          {node.layer === 0 && (
            <text x={node.x - radius - 6} y={node.y + 5} textAnchor="end" fontSize="14" fill="var(--text)">
              {inputNames[node.index] ?? ''}
            </text>
          )}
          {node.layer === lastLayer && (
            <text x={node.x + radius + 6} y={node.y + 5} textAnchor="start" fontSize="13" fill="var(--text)">
              {outputName}
            </text>
          )}
        </g>
      ))}
    </svg>
  );
}
