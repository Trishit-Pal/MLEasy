type Props = {
  /** id of the wrapper, so the page can link to this slider (for example #lr-slider) */
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  format?(value: number): string;
  onChange(value: number): void;
  disabled?: boolean;
  hint?: string;
};

export function Slider({ id, label, value, min, max, step, defaultValue, format = String, onChange, disabled, hint }: Props) {
  const inputId = `${id}-input`;
  return (
    <div className="slider" id={id}>
      <label htmlFor={inputId}>
        <span className="slider-name">{label}</span>
        <output className="slider-value" htmlFor={inputId}>
          {format(value)}
        </output>
        <span className="slider-default">(default {format(defaultValue)})</span>
      </label>
      <input
        id={inputId}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      {hint && <small className="slider-hint">{hint}</small>}
    </div>
  );
}
