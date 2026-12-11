import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  MAX_HASH_LENGTH,
  MAX_HASH_PARAMS,
  MAX_PARAM_VALUE_LENGTH,
  formatPlaygroundHash,
  parsePlaygroundHash,
  playgroundAnchorId,
} from '../../src/components/plot/playgroundUrlState';

describe('playgroundUrlState', () => {
  it('generates clean pg- anchor ids and produces unique ids across all 60 playgrounds', () => {
    expect(playgroundAnchorId('Four ways to count chance')).toBe('pg-four-ways-to-count-chance');
    expect(playgroundAnchorId('Two things at once: cars (X) and children (Y)')).toBe(
      'pg-two-things-at-once-cars-x-and-children-y',
    );

    const dir = join(process.cwd(), 'src', 'playgrounds');
    const files = readdirSync(dir).filter((name) => name.endsWith('Playground.tsx'));
    expect(files.length).toBeGreaterThanOrEqual(60);

    const seen = new Map<string, string>();
    for (const file of files) {
      const src = readFileSync(join(dir, file), 'utf8');
      const direct = src.match(/<PlaygroundFrame[\s\S]*?\btitle="([^"]+)"/)?.[1];
      const ident = src.match(/<PlaygroundFrame[\s\S]*?\btitle=\{([A-Za-z0-9_]+)\}/)?.[1];
      const fromConst = ident ? src.match(new RegExp(`const\\s+${ident}\\s*=\\s*['"]([^'"]+)['"]`))?.[1] : undefined;
      const title = direct ?? fromConst;
      expect(title, `missing PlaygroundFrame title in ${file}`).toBeDefined();
      const id = playgroundAnchorId(title!);
      expect(id).toMatch(/^pg-[a-z0-9-]+$/);
      expect(seen.get(id), `duplicate anchor id ${id} in ${file}`).toBeUndefined();
      seen.set(id, file);
    }
  });

  it('round-trips valid playground hashes and rejects unrelated or malformed hashes', () => {
    const params = new URLSearchParams({ g0: '2', 'r_rate-slider-input': '4.5', rad0: 'mistakes' });
    const hash = formatPlaygroundHash('pg-four-ways-to-count-chance', params);
    expect(hash).toBe('#pg-four-ways-to-count-chance?g0=2&r_rate-slider-input=4.5&rad0=mistakes');

    const parsed = parsePlaygroundHash(hash);
    expect(parsed?.anchorId).toBe('pg-four-ways-to-count-chance');
    expect(parsed?.params.get('g0')).toBe('2');
    expect(parsed?.params.get('r_rate-slider-input')).toBe('4.5');
    expect(parsed?.params.get('rad0')).toBe('mistakes');

    expect(parsePlaygroundHash('#pg-simple')).toEqual({ anchorId: 'pg-simple', params: new URLSearchParams() });
    expect(parsePlaygroundHash('#summary')).toBeNull();
    expect(parsePlaygroundHash('#pg-bad<script>')).toBeNull();
    expect(parsePlaygroundHash('')).toBeNull();
  });

  it('enforces hash length, parameter count, and value length bounds', () => {
    const oversizedHash = `#pg-simple?a=${'x'.repeat(MAX_HASH_LENGTH)}`;
    expect(parsePlaygroundHash(oversizedHash)).toBeNull();

    const manyParams = Array.from({ length: MAX_HASH_PARAMS + 10 }, (_, i) => `k${i}=1`).join('&');
    const parsedMany = parsePlaygroundHash(`#pg-simple?${manyParams}`);
    expect(parsedMany).not.toBeNull();
    expect([...parsedMany!.params.keys()].length).toBe(MAX_HASH_PARAMS);

    const longValue = 'v'.repeat(MAX_PARAM_VALUE_LENGTH + 1);
    const parsedLongVal = parsePlaygroundHash(`#pg-simple?ok=1&bad=${longValue}`);
    expect(parsedLongVal?.params.get('ok')).toBe('1');
    expect(parsedLongVal?.params.has('bad')).toBe(false);
  });

  it('keeps independent toggle sets in separate role="group" containers across multi-toggle playgrounds', () => {
    const dir = join(process.cwd(), 'src', 'playgrounds');
    for (const file of ['AbPitfallsPlayground.tsx', 'AbTestingPlayground.tsx', 'ResamplingPlayground.tsx']) {
      const src = readFileSync(join(dir, file), 'utf8');
      const roleGroupCount = [...src.matchAll(/role="group"/g)].length;
      expect(roleGroupCount, `${file} should have separate role="group" containers`).toBeGreaterThanOrEqual(3);
    }
  });
});
