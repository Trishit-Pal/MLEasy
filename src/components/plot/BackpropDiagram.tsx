import { short } from './format';

type Neuron = { z: number; a: number; delta: number };

type Props = {
  x: [number, number];
  /** w₁₁, w₁₂, b₁, w₂₁, w₂₂, b₂, v₁, v₂, c */
  params: number[];
  hidden: [Neuron, Neuron];
  output: Neuron;
  /** show the error signals δ (from the backward pass on) */
  showBackward: boolean;
  ariaLabel: string;
};

const INPUT_X = 70;
const HIDDEN_X = 320;
const OUTPUT_X = 550;
const TOP = 80;
const BOTTOM = 220;
const MIDDLE = 150;
const BOX = { width: 150, height: 88 };

/** The small network of the backpropagation lesson with its numbers: weights on the lines, and z, a and δ in the boxes. */
export function BackpropDiagram({ x, params, hidden, output, showBackward, ariaLabel }: Props) {
  const inputs = [
    { y: TOP + 15, name: 'x₁', value: x[0] },
    { y: BOTTOM - 15, name: 'x₂', value: x[1] },
  ];
  const hiddenBoxes = [
    { y: TOP, name: 'Hidden 1', bias: params[2], neuron: hidden[0] },
    { y: BOTTOM, name: 'Hidden 2', bias: params[5], neuron: hidden[1] },
  ];
  // The weight of the line from input i to hidden neuron j, and where its label goes. The two lines that cross
  // carry their labels in the free corners next to the boxes they lead to, so that the labels never overlap.
  const firstLines = [
    { from: 0, to: 0, name: 'w₁₁', weight: params[0], labelX: 158, labelY: 82, anchor: 'middle' as const },
    { from: 1, to: 0, name: 'w₁₂', weight: params[1], labelX: 202, labelY: 140, anchor: 'start' as const },
    { from: 0, to: 1, name: 'w₂₁', weight: params[3], labelX: 202, labelY: 169, anchor: 'start' as const },
    { from: 1, to: 1, name: 'w₂₂', weight: params[4], labelX: 158, labelY: 229, anchor: 'middle' as const },
  ];

  const box = (cx: number, cy: number, lines: string[], strong: number) => (
    <g>
      <rect x={cx - BOX.width / 2} y={cy - BOX.height / 2} width={BOX.width} height={BOX.height} rx="8" fill="var(--surface-strong)" stroke="var(--text)" strokeWidth="2" />
      {lines.map((line, i) => (
        <text key={i} x={cx} y={cy - BOX.height / 2 + 20 + i * 19} textAnchor="middle" fontSize="14" fontWeight={i === strong ? 'bold' : undefined} fill="var(--text)">
          {line}
        </text>
      ))}
    </g>
  );

  return (
    <svg className="backprop-diagram" viewBox="0 0 640 300" role="img" aria-label={ariaLabel}>
      {firstLines.map((line) => {
        const [x1, y1, x2, y2] = [INPUT_X + 45, inputs[line.from].y, HIDDEN_X - BOX.width / 2, hiddenBoxes[line.to].y];
        return (
          <g key={line.name}>
            <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--muted)" strokeWidth="2" />
            <text x={line.labelX} y={line.labelY} textAnchor={line.anchor} fontSize="13" fill="var(--text)">
              {`${line.name} = ${short(line.weight)}`}
            </text>
          </g>
        );
      })}
      {hiddenBoxes.map((hiddenBox, j) => {
        const [x1, y1, x2, y2] = [HIDDEN_X + BOX.width / 2, hiddenBox.y, OUTPUT_X - BOX.width / 2, MIDDLE];
        return (
          <g key={hiddenBox.name}>
            <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--muted)" strokeWidth="2" />
            <text x={(x1 + x2) / 2 + 4} y={(y1 + y2) / 2 + (j === 0 ? -12 : 24)} textAnchor="middle" fontSize="13" fill="var(--text)">
              {`v${j === 0 ? '₁' : '₂'} = ${short(params[6 + j])}`}
            </text>
          </g>
        );
      })}

      {inputs.map((input) => (
        <g key={input.name}>
          <rect x={INPUT_X - 45} y={input.y - 18} width="90" height="36" rx="6" fill="var(--surface-strong)" stroke="var(--border)" />
          <text x={INPUT_X} y={input.y + 5} textAnchor="middle" fontSize="14" fill="var(--text)">
            {`${input.name} = ${short(input.value)}`}
          </text>
        </g>
      ))}
      {hiddenBoxes.map((hiddenBox) => (
        <g key={hiddenBox.name}>
          {box(
            HIDDEN_X,
            hiddenBox.y,
            [`${hiddenBox.name} (bias ${short(hiddenBox.bias)})`, `sum z = ${short(hiddenBox.neuron.z)}`, `output a = ${short(hiddenBox.neuron.a)}`, showBackward ? `δ = ${short(hiddenBox.neuron.delta)}` : ''],
            showBackward ? 3 : 2,
          )}
        </g>
      ))}
      {box(OUTPUT_X, MIDDLE, [`Output (bias ${short(params[8])})`, `sum z = ${short(output.z)}`, `chance = ${short(output.a)}`, showBackward ? `δ = ${short(output.delta)}` : ''], showBackward ? 3 : 2)}
    </svg>
  );
}
