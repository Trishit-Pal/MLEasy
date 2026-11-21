import { short } from './format';

type Props = {
  /** the inputs of the neuron: a name, the value that comes in, and the weight on its arrow */
  inputs: { name: string; value: number | null; weight: number }[];
  bias: number;
  /** the weighted sum and what the neuron sends out; null when no example is being looked at */
  sum: number | null;
  output: number | null;
  /** the name of the last step, for example "step" or "sigmoid" */
  activation: string;
  ariaLabel: string;
};

const show = (value: number | null) => (value === null ? '?' : short(value));

/** One neuron drawn as a picture: values come in on arrows that carry weights, are added up, and go through one function. */
export function NeuronDiagram({ inputs, bias, sum, output, activation, ariaLabel }: Props) {
  const top = 40;
  const gap = inputs.length > 1 ? 110 / (inputs.length - 1) : 0;
  const places = inputs.map((_, i) => (inputs.length > 1 ? top + i * gap : top + 55));

  return (
    <svg className="neuron-diagram" viewBox="0 0 560 190" role="img" aria-label={ariaLabel}>
      {inputs.map((input, i) => (
        <g key={input.name}>
          <rect x="10" y={places[i] - 17} width="96" height="34" rx="6" fill="var(--surface-strong)" stroke="var(--border)" />
          <text x="58" y={places[i] + 5} textAnchor="middle" fontSize="14" fill="var(--text)">
            {input.name} = {show(input.value)}
          </text>
          <line x1="106" y1={places[i]} x2="244" y2="95" stroke="var(--muted)" strokeWidth="2" />
          <text x="170" y={(places[i] + 95) / 2 + (i === 0 ? -8 : 20)} textAnchor="middle" fontSize="13" fill="var(--text)">
            × {short(input.weight)}
          </text>
        </g>
      ))}
      <text x="270" y="22" textAnchor="middle" fontSize="13" fill="var(--text)">
        + bias {short(bias)}
      </text>
      <line x1="270" y1="28" x2="270" y2="69" stroke="var(--muted)" strokeWidth="2" />
      <circle cx="270" cy="95" r="26" fill="var(--surface-strong)" stroke="var(--text)" strokeWidth="2" />
      <text x="270" y="101" textAnchor="middle" fontSize="18" fill="var(--text)">
        Σ
      </text>
      <text x="270" y="142" textAnchor="middle" fontSize="13" fill="var(--text)">
        sum = {show(sum)}
      </text>
      <line x1="296" y1="95" x2="366" y2="95" stroke="var(--muted)" strokeWidth="2" />
      <rect x="366" y="75" width="84" height="40" rx="6" fill="var(--surface-strong)" stroke="var(--text)" strokeWidth="2" />
      <text x="408" y="100" textAnchor="middle" fontSize="14" fill="var(--text)">
        {activation}
      </text>
      <line x1="450" y1="95" x2="486" y2="95" stroke="var(--muted)" strokeWidth="2" />
      <text x="520" y="100" textAnchor="middle" fontSize="16" fontWeight="bold" fill="var(--text)">
        {show(output)}
      </text>
      <text x="520" y="124" textAnchor="middle" fontSize="12" fill="var(--muted)">
        output
      </text>
    </svg>
  );
}
