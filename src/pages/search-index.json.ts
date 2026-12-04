import type { APIRoute } from 'astro';
import { getCollection, render } from 'astro:content';
import { CHECKLIST, DEPTH_LABEL } from '../data/checklist';
import { GLOSSARY } from '../data/glossary';
import { SECTIONS } from '../data/sections';
import type { SearchItem } from '../data/searchIndex';

const SKIP_HEADING_SLUGS = new Set(['in-one-line']);

export const GET: APIRoute = async () => {
  const entries = await getCollection('topics');
  const bySlug = new Map(entries.map((entry) => [entry.id, entry]));
  const items: SearchItem[] = [
    {
      kind: 'lesson',
      title: 'Compare the algorithms',
      subtitle: 'Side-by-side summary table of when to use each algorithm, strengths, weaknesses and key settings.',
      url: '/compare/',
      keywords: 'comparison table choose model summary',
    },
    {
      kind: 'lesson',
      title: 'Probability and statistics checklist',
      subtitle: '139 interview topics with depth labels and browser-saved ticks.',
      url: '/checklist/',
      keywords: 'interview study tracker progress statistics probability',
    },
    {
      kind: 'lesson',
      title: 'Glossary',
      subtitle: 'Every machine learning and statistics term on MLEasy explained in simple English.',
      url: '/glossary/',
      keywords: 'dictionary definitions vocabulary jargon',
    },
    {
      kind: 'lesson',
      title: 'Sources, datasets and verification',
      subtitle: 'Where every dataset, formula, pinned Python library and textbook reference comes from.',
      url: '/sources/',
      keywords: 'citations references provenance license',
    },
  ];

  for (const section of SECTIONS) {
    for (const topic of section.topics) {
      const entry = bySlug.get(topic.slug);
      if (!entry) continue;
      const lessonUrl = `/topics/${entry.id}/`;
      items.push({
        kind: 'lesson',
        title: entry.data.title,
        subtitle: `${section.title} · ${entry.data.oneLine}`,
        url: lessonUrl,
        keywords: entry.id.replace(/\//g, ' '),
      });

      const { headings } = await render(entry);
      for (const heading of headings) {
        if ((heading.depth !== 2 && heading.depth !== 3) || SKIP_HEADING_SLUGS.has(heading.slug)) continue;
        items.push({
          kind: 'heading',
          title: heading.text,
          subtitle: `${entry.data.title} (${section.title})`,
          url: `${lessonUrl}#${heading.slug}`,
        });
      }
    }
  }

  for (const [id, entry] of Object.entries(GLOSSARY).sort((a, b) => a[1].term.localeCompare(b[1].term))) {
    items.push({
      kind: 'glossary',
      title: entry.term,
      subtitle: entry.meaning,
      url: `/glossary/#${id}`,
      keywords: id,
    });
  }

  for (const section of CHECKLIST) {
    for (const topic of section.topics) {
      items.push({
        kind: 'checklist',
        title: topic.title,
        subtitle: `${section.title} · ${DEPTH_LABEL[topic.depth]} · You can: ${topic.canDo}`,
        url: `/checklist/#topic-${topic.id}`,
        keywords: `${topic.id} ${topic.essential ? 'essential' : 'study later'}`,
      });
    }
  }

  return new Response(JSON.stringify(items), {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
};
