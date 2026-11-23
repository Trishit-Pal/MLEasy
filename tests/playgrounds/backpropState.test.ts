import { describe, expect, test } from 'vitest';
import { short } from '../../src/components/plot/format';
import { INITIAL, PARAM_NAMES, PARAM_RANGE, STAGES, reduce, view, type Action, type State } from '../../src/playgrounds/backpropState';

function after(...actions: Action[]): State {
  return actions.reduce(reduce, INITIAL);
}
const show = (...actions: Action[]) => view(after(...actions));
const everyNumber = (v: ReturnType<typeof view>) => [
  v.loss,
  v.chance,
  v.newLoss,
  ...v.neurons.flatMap((n) => [n.z, n.a, n.delta, n.slope]),
  ...v.params.flatMap((p) => [p.value, p.gradient, p.updated]),
  v.check.slope,
  v.check.gradient,
  v.check.lossUp,
  v.check.lossDown,
  ...v.lossHistory.map((p) => p.y),
];

describe('the worked example of the lesson: 2 inputs, 2 hidden ReLU neurons, 1 output, the input (2, 1) with the answer 1', () => {
  const v = show({ type: 'setStage', stage: 3 });

  test('nine numbers can be learned, and each has a name', () => {
    expect(PARAM_NAMES).toHaveLength(9);
    expect(v.params.map((p) => p.value)).toEqual([1, -1, 0, 0.5, 0.5, -1, 1, -2, 0.5]);
    expect(v.params.map((p) => p.name)).toEqual(['w₁₁', 'w₁₂', 'b₁', 'w₂₁', 'w₂₂', 'b₂', 'v₁', 'v₂', 'c']);
  });

  test('forward pass: the sums 1 and 0.5, then 0.5, and a chance of 0.622', () => {
    expect(v.neurons.map((n) => n.z)).toEqual([1, 0.5, 0.5]);
    expect(v.neurons.map((n) => n.a).slice(0, 2)).toEqual([1, 0.5]);
    expect(v.chance).toBeCloseTo(0.622459, 6);
  });

  test('loss: −ln(0.622) = 0.474', () => {
    expect(v.loss).toBeCloseTo(0.474077, 6);
  });

  test('backward pass: the error signals −0.378 (output), −0.378 and 0.755 (hidden), and every gradient', () => {
    expect(v.neurons[2].delta).toBeCloseTo(-0.377541, 6);
    expect(v.neurons[0].delta).toBeCloseTo(-0.377541, 6);
    expect(v.neurons[1].delta).toBeCloseTo(0.755081, 6);
    const expected = [-0.755081, -0.377541, -0.377541, 1.510163, 0.755081, 0.755081, -0.377541, -0.18877, -0.377541];
    v.params.forEach((p, i) => expect(p.gradient, p.name).toBeCloseTo(expected[i], 5));
  });

  test('update with a learning rate of 0.1: new value = old value − 0.1 × gradient, and the loss falls to 0.165', () => {
    expect(INITIAL.learningRate).toBe(0.1);
    const expected = [1.075508, -0.962246, 0.037754, 0.348984, 0.424492, -1.075508, 1.037754, -1.981123, 0.537754];
    v.params.forEach((p, i) => expect(p.updated, p.name).toBeCloseTo(expected[i], 5));
    expect(v.newLoss).toBeCloseTo(0.16509, 4);
  });

  test('the lines of calculation use the same numbers', () => {
    expect(show().calc[0]).toBe('Hidden neuron 1: z = 1 × 2 + (-1) × 1 + 0 = 1, and ReLU gives 1');
    expect(show().calc[2]).toBe('Output neuron: z = 1 × 1 + (-2) × 0.5 + 0.5 = 0.5, and the sigmoid gives the chance 0.622');
    expect(show({ type: 'setStage', stage: 1 }).calc[0]).toBe('The right answer is 1, and the network gave it a chance of 0.622. Loss = −ln(0.622) = 0.474');
    const back = show({ type: 'setStage', stage: 2 }).calc;
    expect(back[0]).toBe('Output neuron: δ = chance − answer = 0.622 − 1 = -0.378');
    expect(back).toContain('Hidden neuron 2: δ = v₂ × δ of the output × slope = (-2) × (-0.378) × 1 = 0.755');
    expect(back).toContain('Gradient of w₂₁ = δ of hidden neuron 2 × x₁ = 0.755 × 2 = 1.51');
    expect(v.calc).toContain('w₁₁: 1 − 0.1 × (-0.755) = 1.08');
    expect(v.calc.at(-1)).toBe('With the new numbers the loss is 0.165. Before it was 0.474.');
  });
});

describe('the four stages', () => {
  test('the page starts at the forward pass, and each stage shows a little more', () => {
    expect(INITIAL.stage).toBe(0);
    expect(STAGES).toHaveLength(4);
    expect([0, 1, 2, 3].map((stage) => show({ type: 'setStage', stage }).visible)).toEqual([
      { loss: false, backward: false, update: false },
      { loss: true, backward: false, update: false },
      { loss: true, backward: true, update: false },
      { loss: true, backward: true, update: true },
    ]);
    expect(show({ type: 'setStage', stage: 2 }).stageName).toBe(STAGES[2]);
    expect(after({ type: 'setStage', stage: 9 }).stage).toBe(3);
    expect(after({ type: 'setStage', stage: NaN }).stage).toBe(0);
  });

  test('a changed weight, input, answer or activation function brings the page back to the forward pass', () => {
    const at3: Action = { type: 'setStage', stage: 3 };
    for (const action of [
      { type: 'setParam', index: 0, value: 2 },
      { type: 'setInput', index: 1, value: -1 },
      { type: 'setLabel', label: 0 },
      { type: 'setActivation', activation: 'tanh' },
    ] as Action[]) expect(after(at3, action).stage).toBe(0);
    expect(after(at3, { type: 'setLearningRate', learningRate: 0.5 }).stage).toBe(3); // only the last stage changes
    expect(after(at3, { type: 'setCheck', index: 4 }).stage).toBe(3);
  });
});

describe('taking steps', () => {
  test('"take this step" puts the new numbers in place, goes back to the forward pass, and remembers the loss', () => {
    const once = after({ type: 'setStage', stage: 3 }, { type: 'takeStep' });
    expect(once.stage).toBe(0);
    expect(once.params[0]).toBeCloseTo(1.075508, 6);
    const v = view(once);
    expect(v.loss).toBeCloseTo(0.16509, 4);
    expect(v.lossHistory).toHaveLength(2);
    expect(v.lossHistory[0]).toEqual({ x: 0, y: view(INITIAL).loss });
    expect(v.stepsTaken).toBe(1);
  });

  test('twenty steps make the loss smaller every time; the list of losses does not grow without end', () => {
    let state = INITIAL;
    let before = view(state).loss;
    for (let i = 0; i < 20; i++) {
      state = reduce(state, { type: 'takeStep' });
      const now = view(state).loss;
      expect(now).toBeLessThan(before);
      before = now;
    }
    for (let i = 0; i < 200; i++) state = reduce(state, { type: 'takeStep' });
    expect(view(state).lossHistory.length).toBeLessThanOrEqual(61);
    expect(view(state).stepsTaken).toBe(220);
    expect(state.params.every((value) => value >= PARAM_RANGE[0] && value <= PARAM_RANGE[1])).toBe(true);
  });

  test('Reset restores the example', () => {
    expect(reduce(after({ type: 'takeStep' }, { type: 'setParam', index: 3, value: -2 }, { type: 'setStage', stage: 2 }), { type: 'reset' })).toEqual(INITIAL);
  });
});

describe('the check with a small nudge', () => {
  test('for every weight and every activation function the slope found by nudging equals the calculated gradient', () => {
    for (const activation of ['relu', 'sigmoid', 'tanh'] as const) {
      for (let index = 0; index < 9; index++) {
        const { check } = show({ type: 'setActivation', activation }, { type: 'setCheck', index });
        expect(check.name).toBe(PARAM_NAMES[index].name);
        expect(Math.abs(check.slope - check.gradient), `${activation} ${check.name}`).toBeLessThan(1e-5);
        expect(check.agrees).toBe(true);
        expect(check.note).toBeNull();
      }
    }
  });

  test('also after many steps and with other numbers', () => {
    let state = after({ type: 'setParam', index: 1, value: 2.3 }, { type: 'setParam', index: 7, value: 1.4 }, { type: 'setInput', index: 0, value: -1.5 }, { type: 'setLabel', label: 0 }, { type: 'setActivation', activation: 'tanh' });
    for (let i = 0; i < 7; i++) state = reduce(state, { type: 'takeStep' });
    for (let index = 0; index < 9; index++) {
      const { check } = view(reduce(state, { type: 'setCheck', index }));
      expect(Math.abs(check.slope - check.gradient)).toBeLessThan(1e-5);
    }
  });

  test('the index is kept inside the nine numbers', () => {
    expect(after({ type: 'setCheck', index: 99 }).checkIndex).toBe(8);
    expect(after({ type: 'setCheck', index: -4 }).checkIndex).toBe(0);
    expect(after({ type: 'setCheck', index: NaN }).checkIndex).toBe(INITIAL.checkIndex);
  });
});

describe('the extremes (Review Focus 4)', () => {
  test('all weights at either end of their range, with every activation function: every number is finite', () => {
    for (const activation of ['relu', 'sigmoid', 'tanh'] as const) {
      for (const end of PARAM_RANGE) {
        const actions: Action[] = [{ type: 'setActivation', activation }, ...Array.from({ length: 9 }, (_, index): Action => ({ type: 'setParam', index, value: end })), { type: 'setStage', stage: 3 }];
        const v = show(...actions);
        expect(everyNumber(v).every(Number.isFinite), `${activation} at ${end}`).toBe(true);
        expect(v.calc.join(' ')).not.toMatch(/NaN|Infinity|e[+-]\d/);
      }
    }
  });

  test('an input of 0: nothing came in through its weights, so their gradients are 0, and the page says so', () => {
    // with tanh, because with x₁ = 0 both ReLU neurons of the example give 0 and then every gradient of the first layer is 0
    const v = show({ type: 'setActivation', activation: 'tanh' }, { type: 'setInput', index: 0, value: 0 }, { type: 'setStage', stage: 2 });
    expect(v.params[0].gradient).toBe(0);
    expect(v.params[3].gradient).toBe(0);
    expect(v.params[1].gradient).not.toBe(0);
    expect(v.notes.join(' ')).toContain('x₁ is 0');
    expect(view(after({ type: 'setInput', index: 0, value: 0 }, { type: 'setCheck', index: 0 })).check.agrees).toBe(true);
  });

  test('a ReLU neuron with a negative sum gives 0 and lets no error signal through; the page says so', () => {
    const v = show({ type: 'setParam', index: 2, value: -3 }, { type: 'setStage', stage: 2 }); // b₁ = −3: the sum of hidden neuron 1 is −2
    expect(v.neurons[0]).toMatchObject({ z: -2, a: 0, slope: 0, delta: 0 });
    expect(v.params.slice(0, 3).map((p) => p.gradient)).toEqual([0, 0, 0]);
    expect(v.notes.join(' ')).toContain('Hidden neuron 1 gives 0');
    expect(v.params[6].gradient).toBe(0); // v₁: nothing came in from hidden neuron 1
  });

  test('exactly at the kink of ReLU the nudge and the formula can differ, and the page says why', () => {
    // w₁₁ = 1, w₁₂ = −2, b₁ = 0 with the input (2, 1): the sum of hidden neuron 1 is exactly 0
    const state = after({ type: 'setParam', index: 1, value: -2 }, { type: 'setCheck', index: 0 });
    const v = view(state);
    expect(v.neurons[0].z).toBe(0);
    expect(v.check.agrees).toBe(false);
    expect(v.check.note).toContain('kink');
    expect(Number.isFinite(v.check.slope)).toBe(true);
    // the same numbers with tanh have no kink
    expect(view(reduce(state, { type: 'setActivation', activation: 'tanh' })).check.agrees).toBe(true);
  });

  test('a network that is completely sure and wrong: the loss is big but finite', () => {
    const v = show({ type: 'setParam', index: 6, value: 5 }, { type: 'setParam', index: 8, value: 5 }, { type: 'setParam', index: 0, value: 5 }, { type: 'setLabel', label: 0 }, { type: 'setStage', stage: 3 });
    expect(v.chance).toBeGreaterThan(0.99);
    expect(v.loss).toBeGreaterThan(5);
    expect(everyNumber(v).every(Number.isFinite)).toBe(true);
  });

  // ReLU, x = (3, 3), w₁₁ = w₁₂ = b₁ = v₁ = 5, answer 0: the sum of the output neuron is 5 × 35 − 2 × 2 + 0.5 = 171.5
  const sureAndWrong: Action[] = [
    { type: 'setInput', index: 0, value: 3 },
    { type: 'setInput', index: 1, value: 3 },
    ...[0, 1, 2, 6].map((index): Action => ({ type: 'setParam', index, value: 5 })),
    { type: 'setLabel', label: 0 },
  ];

  test('completely sure and wrong: the loss is the true loss (171.5), not a clipped one', () => {
    const v = show(...sureAndWrong, { type: 'setStage', stage: 1 });
    expect(v.neurons[2].z).toBe(171.5);
    expect(v.loss).toBeCloseTo(171.5, 6);
    expect(v.calc[0]).toBe('The right answer is 0, and the network gave it a chance of almost 0 (less than 0.0005). Loss = −ln(this chance) = 172');
  });

  test('a chance that rounds to 0 or 1 still reads sensibly, and −ln(0) is never printed', () => {
    const almostOne = show(...sureAndWrong, { type: 'setLabel', label: 1 }, { type: 'setStage', stage: 1 }).calc[0];
    expect(almostOne).toBe('The right answer is 1, and the network gave it a chance of almost 1. Loss = −ln(this chance) = 0.000');
    expect(show(...sureAndWrong).calc[2]).toContain('the sigmoid gives the chance almost 1');
    const wrongAnswerOne = show(...sureAndWrong, { type: 'setParam', index: 6, value: -5 }, { type: 'setLabel', label: 1 }, { type: 'setStage', stage: 1 });
    expect(wrongAnswerOne.loss).toBeCloseTo(178.5, 6);
    expect(wrongAnswerOne.calc[0]).toBe('The right answer is 1, and the network gave it a chance of almost 0 (less than 0.0005). Loss = −ln(this chance) = 179');
    for (const activation of ['relu', 'sigmoid', 'tanh'] as const) {
      for (const end of PARAM_RANGE) {
        for (const label of [0, 1] as const) {
          for (let stage = 0; stage < 4; stage++) {
            const v = show(...sureAndWrong, { type: 'setActivation', activation }, ...Array.from({ length: 9 }, (_, index): Action => ({ type: 'setParam', index, value: end })), { type: 'setLabel', label }, { type: 'setStage', stage });
            expect(v.calc.join(' ')).not.toMatch(/ln\((0|1)\)|chance (of )?(0|0\.000|1)(?!\.?\d)/);
          }
        }
      }
    }
  });

  test('the nudge agrees with the gradient at the extremes too', () => {
    for (let index = 0; index < 9; index++) {
      const { check } = show(...sureAndWrong, { type: 'setCheck', index });
      expect(Math.abs(check.slope - check.gradient), check.name).toBeLessThan(1e-5);
      expect(check.agrees).toBe(true);
      expect(check.note).toBeNull();
    }
    expect(show(...sureAndWrong).params.map((p) => p.gradient).filter((g) => g !== 0)).toEqual(expect.arrayContaining([1, 35, 15]));
    for (const activation of ['sigmoid', 'tanh'] as const) {
      for (const end of PARAM_RANGE) {
        for (const label of [0, 1] as const) {
          for (let index = 0; index < 9; index++) {
            const { check } = show(...sureAndWrong, { type: 'setActivation', activation }, ...Array.from({ length: 9 }, (_, i): Action => ({ type: 'setParam', index: i, value: end })), { type: 'setLabel', label }, { type: 'setCheck', index });
            expect(check.agrees, `${activation} at ${end}, answer ${label}, ${check.name}`).toBe(true);
          }
        }
      }
    }
  });

  test('completely sure and wrong: the update stage shows that the step lowers the loss', () => {
    const v = show(...sureAndWrong, { type: 'setStage', stage: 3 });
    expect(v.newLoss).toBeLessThan(v.loss - 100);
    expect(v.calc.at(-1)).toBe(`With the new numbers the loss is ${short(v.newLoss)}. Before it was 172.`);
    const stepped = view(reduce(after(...sureAndWrong), { type: 'takeStep' }));
    expect(stepped.loss).toBeCloseTo(v.newLoss, 10);
    expect(stepped.lossHistory.map((p) => p.y)[0]).toBeCloseTo(171.5, 6);
  });

  test('a new value outside the slider: the line shows the true result and says that it was kept at the end of the slider', () => {
    const v = show({ type: 'setLearningRate', learningRate: 1 }, { type: 'setParam', index: 6, value: 4.9 }, { type: 'setParam', index: 8, value: -5 }, { type: 'setStage', stage: 3 });
    expect(v.params[6].updated).toBe(5);
    expect(v.calc).toContain('v₁: 4.9 − 1 × (-0.75) = 5.65, kept at 5 (the end of the slider)');
    expect(v.calc).toContain('c: -5 − 1 × (-0.75) = -4.25');
  });

  test('values that are not numbers are refused; values outside the range are brought inside', () => {
    expect(after({ type: 'setParam', index: 0, value: NaN }).params[0]).toBe(1);
    expect(after({ type: 'setParam', index: 0, value: 99 }).params[0]).toBe(PARAM_RANGE[1]);
    expect(after({ type: 'setParam', index: 42, value: 1 })).toEqual(INITIAL);
    expect(after({ type: 'setInput', index: 0, value: -99 }).x[0]).toBe(-3);
    expect(after({ type: 'setLearningRate', learningRate: 99 }).learningRate).toBe(1);
    expect(after({ type: 'setLearningRate', learningRate: NaN }).learningRate).toBe(0.1);
  });

  test('with the sigmoid the error signals of the hidden neurons are smaller than with ReLU (its slope is at most 0.25)', () => {
    const relu = show({ type: 'setStage', stage: 2 });
    const sigmoid = show({ type: 'setActivation', activation: 'sigmoid' }, { type: 'setStage', stage: 2 });
    expect(sigmoid.neurons[0].slope).toBeLessThanOrEqual(0.25);
    expect(Math.abs(sigmoid.neurons[1].delta)).toBeLessThan(Math.abs(relu.neurons[1].delta) * 0.5);
  });
});
