import { useMemo, useReducer } from 'react';
import { MetricTile } from '../components/plot/MetricTile';
import { Plot2D } from '../components/plot/Plot2D';
import { PlaygroundFrame } from '../components/plot/PlaygroundFrame';
import { Slider } from '../components/plot/Slider';
import { short, shortOrNotDefined } from '../components/plot/format';
import { withPlaygroundBoundary } from '../components/withPlaygroundBoundary';
import {
  INITIAL,
  NOISE_RANGE,
  Q_BIAS_RANGE,
  WEIGHT_RANGE,
  reduce,
  viewKl,
  viewMi,
  type InfoMode,
  type InfoPreset,
} from './infoTheoryState';

const MODES: { id: InfoMode; label: string }[] = [
  { id: 'kl', label: 'Entropy, KL divergence & MaxEnt' },
  { id: 'mi', label: 'Mutual information vs correlation' },
];

const KL_PRESETS: { id: InfoPreset; label: string }[] = [
  { id: 'skewed', label: 'Skewed [50, 25, 15, 10]' },
  { id: 'uniform', label: 'MaxEnt uniform' },
  { id: 'tilted', label: 'MaxEnt mean = 2.0' },
];

const MI_DATASETS: { id: 'linear' | 'u-curve' | 'independent'; label: string }[] = [
  { id: 'u-curve', label: 'Curved U-shape' },
  { id: 'linear', label: 'Straight line' },
  { id: 'independent', label: 'Independent noise' },
];

function InfoTheoryPlaygroundView() {
  const [state, dispatch] = useReducer(reduce, INITIAL);
  const klShown = useMemo(() => (state.mode === 'kl' ? viewKl(state) : null), [state]);
  const miShown = useMemo(() => (state.mode === 'mi' ? viewMi(state) : null), [state]);

  return (
    <PlaygroundFrame
      title="Compare entropy, KL asymmetry and mutual information"
      onReset={() => dispatch({ type: 'reset' })}
    >
      <div className="playground-row" role="group" aria-label="Choose information theory view">
        <span>Focus:</span>
        {MODES.map((m) => (
          <button
            key={m.id}
            type="button"
            aria-pressed={state.mode === m.id}
            onClick={() => dispatch({ type: 'setMode', mode: m.id })}
          >
            {m.label}
          </button>
        ))}
      </div>

      {state.mode === 'kl' && klShown ? (
        <>
          <div className="playground-row" role="group" aria-label="Choose distribution preset for P">
            <span>Preset P:</span>
            {KL_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                aria-pressed={state.preset === p.id}
                onClick={() => dispatch({ type: 'setPreset', preset: p.id })}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="playground-controls">
            {([0, 1, 2, 3] as const).map((idx) => (
              <Slider
                key={idx}
                id={`info-p-${idx}`}
                label={`Outcome ${idx} weight (P)`}
                value={state.pWeights[idx]}
                min={WEIGHT_RANGE[0]}
                max={WEIGHT_RANGE[1]}
                step={1}
                defaultValue={INITIAL.pWeights[idx]}
                onChange={(value) => dispatch({ type: 'setPWeight', index: idx, value })}
              />
            ))}
            <Slider
              id="info-q-blend"
              label="Reference Q blend toward uniform"
              value={state.qUniformBias}
              min={Q_BIAS_RANGE[0]}
              max={Q_BIAS_RANGE[1]}
              step={0.05}
              defaultValue={INITIAL.qUniformBias}
              onChange={(value) => dispatch({ type: 'setQBias', value })}
            />
          </div>

          <div className="playground-readout" role="status">
            <span>
              KL(P || Q) = <strong>{shortOrNotDefined(klShown.klPQ)}</strong> bits | KL(Q || P) ={' '}
              <strong>{shortOrNotDefined(klShown.klQP)}</strong> bits | Entropy H(P) ={' '}
              <strong>{short(klShown.entropyP)}</strong> / 2.00 bits
            </span>
          </div>

          <Plot2D
            xDomain={[0.4, 4.6]}
            yDomain={[0, 1]}
            xLabel="Outcome index (0, 1, 2, 3)"
            yLabel="Probability"
            ariaLabel={`Bar chart comparing P and Q over 4 outcomes. H(P) is ${short(klShown.entropyP)} bits.`}
            bars={klShown.bars}
            paths={klShown.paths}
            hint="Solid bars = distribution P, faint bars = reference Q, dashed line = MaxEnt uniform level (0.25). Zeroing an outcome makes KL(Q || P) not defined."
          />

          <div className="metric-tiles" role="group" aria-label="Entropy and KL metrics">
            <MetricTile name="Entropy H(P)" value={`${klShown.entropyP.toFixed(3)} bits`} meaning="Reaches 2.000 bits only at MaxEnt uniform" />
            <MetricTile name="MaxEnt ceiling" value="2.000 bits" meaning="log₂(4) maximum uncertainty with no extra constraints" />
            <MetricTile name="KL(P || Q)" value={shortOrNotDefined(klShown.klPQ)} meaning="Extra surprise using Q when reality is P" />
            <MetricTile name="KL(Q || P)" value={shortOrNotDefined(klShown.klQP)} meaning="Reverse direction — asymmetric whenever P != Q" />
          </div>
        </>
      ) : miShown ? (
        <>
          <div className="playground-row" role="group" aria-label="Choose X-Y relationship shape">
            <span>Shape:</span>
            {MI_DATASETS.map((d) => (
              <button
                key={d.id}
                type="button"
                aria-pressed={state.miKind === d.id}
                onClick={() => dispatch({ type: 'setMiKind', kind: d.id })}
              >
                {d.label}
              </button>
            ))}
          </div>

          <div className="playground-controls">
            <Slider
              id="info-mi-noise"
              label="Scatter noise"
              value={state.noise}
              min={NOISE_RANGE[0]}
              max={NOISE_RANGE[1]}
              step={0.02}
              defaultValue={INITIAL.noise}
              onChange={(noise) => dispatch({ type: 'setNoise', noise })}
            />
          </div>

          <div className="playground-readout" role="status">
            <span>
              Pearson r = <strong>{shortOrNotDefined(miShown.r)}</strong> | Binned Mutual Information I(X; Y) ={' '}
              <strong>{shortOrNotDefined(miShown.mi)} bits</strong>
            </span>
          </div>

          <Plot2D
            xDomain={[-1.1, 1.1]}
            yDomain={miShown.yDomain}
            xLabel="Input X"
            yLabel="Output Y"
            ariaLabel={`Scatter plot of 120 points showing Pearson r = ${shortOrNotDefined(miShown.r)} and mutual information ${shortOrNotDefined(miShown.mi)} bits.`}
            points={miShown.points}
            hint="Curved U-shape symmetry makes linear Pearson correlation r near 0, while Mutual Information still measures the strong link."
          />

          <div className="metric-tiles" role="group" aria-label="Correlation vs Mutual Information metrics">
            <MetricTile name="Pearson r" value={shortOrNotDefined(miShown.r)} meaning="Linear slope alignment only (-1 to +1)" />
            <MetricTile name="Mutual information I(X; Y)" value={`${shortOrNotDefined(miShown.mi)} bits`} meaning="Shared information across linear or curved relationships" />
          </div>
        </>
      ) : null}
    </PlaygroundFrame>
  );
}

export const InfoTheoryPlayground = withPlaygroundBoundary(InfoTheoryPlaygroundView);
