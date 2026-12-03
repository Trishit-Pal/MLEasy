import { describe, expect, it } from 'vitest';
import { parseOption, parseOptionKey } from '../../src/components/plot/select';

describe('runtime select option guards', () => {
  it('accepts values in the allowlist and rejects unknown or tampered strings', () => {
    const allowed = ['linear', 'rbf', 'poly'] as const;
    expect(parseOption('rbf', allowed)).toBe('rbf');
    expect(parseOption('unknown', allowed)).toBeNull();
    expect(parseOption('__proto__', allowed)).toBeNull();
  });

  it('accepts own keys of a lookup table and rejects inherited prototype keys', () => {
    const table = { bowl: 'Bowl', valley: 'Valley' } as const;
    expect(parseOptionKey('bowl', table)).toBe('bowl');
    expect(parseOptionKey('toString', table)).toBeNull();
    expect(parseOptionKey('constructor', table)).toBeNull();
  });
});
