// The texts of the Neural networks lessons: wording that taught the wrong thing must not come back.
import { readFileSync } from 'node:fs';
import { describe, expect, test } from 'vitest';

const lesson = (path: string) => readFileSync(`src/content/topics/${path}.mdx`, 'utf8').replace(/\r\n/g, '\n').replace(/\s+/g, ' ');

describe('the neural lessons use plain words, no idioms', () => {
  test.each(['backpropagation', 'multi-layer-network', 'perceptron', 'training-tricks'])('%s', (slug) => {
    expect(lesson(`neural/${slug}`)).not.toMatch(/by heart|lean on|keep the signal alive|too good to be true/i);
  });
});

describe('Backpropagation, the fading signal: 0.25⁵ is what the slopes alone allow', () => {
  test('the sentence says that the weights also count', () => {
    const text = lesson('neural/backpropagation');
    expect(text).not.toMatch(/the signal is at most \$0\.25\^5/);
    expect(text).toContain('the slopes alone');
  });
});
