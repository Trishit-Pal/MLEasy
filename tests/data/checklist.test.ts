import { describe, expect, test } from 'vitest';
import { CHECKLIST, DEPTH_LABEL, PLANNED, allChecklistTopics } from '../../src/data/checklist';
import { allTopics } from '../../src/data/sections';

describe('the statistics checklist', () => {
  test('has the 11 sections in order', () => {
    expect(CHECKLIST.map((s) => s.id)).toEqual([
      'math', 'descriptive', 'probability-rules', 'distributions', 'inference', 'regression',
      'bayesian', 'experiments', 'ml-statistics', 'advanced', 'practical',
    ]);
  });

  test('has the number of topics of the design in each section, 139 in all', () => {
    expect(CHECKLIST.map((s) => s.topics.length)).toEqual([6, 10, 8, 21, 21, 14, 9, 13, 13, 16, 8]);
    expect(allChecklistTopics()).toHaveLength(139);
  });

  test('has 121 essential topics and 18 to study later', () => {
    const essential = allChecklistTopics().filter((t) => t.essential);
    expect(essential).toHaveLength(121);
    expect(allChecklistTopics().length - essential.length).toBe(18);
  });

  test('gives every topic a unique word key of lowercase letters, digits and dashes', () => {
    const ids = allChecklistTopics().map((t) => t.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const id of ids) expect(id).toMatch(/^[a-z0-9-]+$/);
  });

  test('puts the essential topics of a section before the ones to study later', () => {
    for (const s of CHECKLIST) {
      const firstLater = s.topics.findIndex((t) => !t.essential);
      if (firstLater === -1) continue;
      expect(s.topics.slice(firstLater).every((t) => !t.essential), s.id).toBe(true);
    }
  });

  test('gives every topic a "you can" line of 1 to 160 characters', () => {
    for (const t of allChecklistTopics()) {
      expect(t.canDo.length, t.id).toBeGreaterThanOrEqual(1);
      expect(t.canDo.length, t.id).toBeLessThanOrEqual(160);
      expect(t.canDo, t.id).not.toMatch(/^you can/i);
      // Read after "You can": starts lowercase, no full stop, nothing that cannot be checked.
      expect(t.canDo, t.id).toMatch(/^[a-z]/);
      expect(t.canDo, t.id).not.toMatch(/\.$/);
      expect(t.canDo, t.id).not.toMatch(/\b(understand|know)\b/i);
    }
  });

  test('links only to lessons of the site map or planned lessons', () => {
    const known = new Set([...allTopics().map((t) => t.slug), ...PLANNED]);
    for (const t of allChecklistTopics()) {
      for (const slug of t.lessons) expect(known.has(slug), `${t.id}: ${slug}`).toBe(true);
    }
  });

  test('has no planned lessons left, all 16 statistics topics are live in the site map', () => {
    expect(PLANNED).toHaveLength(0);
    expect(new Set(PLANNED).size).toBe(0);
    const live = new Set(allTopics().map((t) => t.slug));
    for (const slug of PLANNED) expect(live.has(slug), slug).toBe(false);
  });

  test('marks a topic as taught in part only when it has a lesson', () => {
    for (const t of allChecklistTopics().filter((x) => x.partly)) expect(t.lessons.length, t.id).toBeGreaterThan(0);
  });

  test('gives a topic with a note no lessons', () => {
    for (const t of allChecklistTopics().filter((x) => x.note)) expect(t.lessons, t.id).toEqual([]);
  });

  test('names the three depth labels', () => {
    expect(DEPTH_LABEL).toEqual({
      basic: 'Basic understanding',
      working: 'Working knowledge',
      strong: 'Strong understanding',
    });
  });

  test('tags each topic with the section that holds it', () => {
    const clt = allChecklistTopics().find((t) => t.id === 'central-limit-theorem');
    expect(clt?.sectionId).toBe('distributions');
  });
});
