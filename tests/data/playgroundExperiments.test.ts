import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { playgroundAnchorId } from '../../src/components/plot/playgroundUrlState';
import { PLAYGROUND_EXPERIMENTS } from '../../src/data/playgroundExperiments';

const PLAYGROUNDS_DIR = path.resolve(process.cwd(), 'src/playgrounds');

function collectAllPlaygroundFrameIds(): Set<string> {
  const ids = new Set<string>();
  for (const file of fs.readdirSync(PLAYGROUNDS_DIR)) {
    if (!file.endsWith('.tsx')) continue;
    const text = fs.readFileSync(path.join(PLAYGROUNDS_DIR, file), 'utf8');
    for (const match of text.matchAll(/<PlaygroundFrame[^>]*title="([^"]+)"/g)) {
      ids.add(playgroundAnchorId(match[1]));
    }
  }
  return ids;
}

describe('PLAYGROUND_EXPERIMENTS registry', () => {
  const validFrameIds = collectAllPlaygroundFrameIds();

  it('registers at least 20 flagship playgrounds with 2+ presets each', () => {
    const entries = Object.entries(PLAYGROUND_EXPERIMENTS);
    expect(entries.length).toBeGreaterThanOrEqual(20);
    for (const [frameId, list] of entries) {
      expect(list.length, `${frameId} should have at least 2 presets`).toBeGreaterThanOrEqual(2);
    }
  });

  it('matches real PlaygroundFrame anchor IDs in src/playgrounds', () => {
    const unknown = Object.keys(PLAYGROUND_EXPERIMENTS).filter((id) => !validFrameIds.has(id));
    expect(unknown).toEqual([]);
  });

  it('gives every preset a unique id, non-empty params, and concise takeaway', () => {
    for (const [frameId, list] of Object.entries(PLAYGROUND_EXPERIMENTS)) {
      const seen = new Set<string>();
      for (const exp of list) {
        expect(seen.has(exp.id), `duplicate preset id ${exp.id} in ${frameId}`).toBe(false);
        seen.add(exp.id);
        expect(exp.label.trim().length).toBeGreaterThan(2);
        expect(Object.keys(exp.params).length).toBeGreaterThan(0);
        expect(exp.takeaway.trim().length).toBeGreaterThan(15);
      }
    }
  });
});
