import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { allTopics } from '../../src/data/sections';
import { DATASET_SOURCES, SOURCES, VERIFICATION_LIBRARIES, sourcesForTopic } from '../../src/data/sources';

describe('sources and provenance registry', () => {
  it('provides at least two valid sources for every lesson in the course map', () => {
    const topics = allTopics();
    expect(topics.length).toBeGreaterThanOrEqual(47);

    for (const topic of topics) {
      const refs = sourcesForTopic(topic.slug);
      expect(refs.length, `missing sources for ${topic.slug}`).toBeGreaterThanOrEqual(2);
      const ids = new Set(refs.map((r) => r.id));
      expect(ids.size, `duplicate source ids for ${topic.slug}`).toBe(refs.length);
    }
  });

  it('uses https URLs and non-empty retrieval notes for every reference and dataset', () => {
    for (const [key, ref] of Object.entries(SOURCES)) {
      expect(ref.id).toBe(key);
      expect(ref.title.trim().length).toBeGreaterThan(0);
      expect(ref.authors.trim().length).toBeGreaterThan(0);
      expect(ref.url).toMatch(/^https:\/\//);
      expect(ref.retrieval.trim().length).toBeGreaterThan(0);
    }

    for (const ds of DATASET_SOURCES) {
      expect(ds.retrieval.trim().length).toBeGreaterThan(0);
      if (ds.url) expect(ds.url).toMatch(/^https:\/\//);
    }
  });

  it('keeps VERIFICATION_LIBRARIES versions synchronized with requirements.txt', () => {
    const reqText = readFileSync(join(process.cwd(), 'requirements.txt'), 'utf8');
    const pinned = new Map<string, string>();
    for (const line of reqText.split(/\r?\n/)) {
      const match = line.trim().match(/^([a-zA-Z0-9_-]+)==([0-9.]+)$/);
      if (match) pinned.set(match[1], match[2]);
    }

    expect(VERIFICATION_LIBRARIES.length).toBe(pinned.size);
    for (const lib of VERIFICATION_LIBRARIES) {
      expect(pinned.get(lib.packageName), `version mismatch for ${lib.packageName}`).toBe(lib.version);
      expect(lib.url).toMatch(/^https:\/\//);
    }
  });
});
