import type { APIRoute } from 'astro';
import { getCollection, render } from 'astro:content';
import { CHECKLIST, DEPTH_LABEL } from '../data/checklist';
import { SYMBOL_KEY, extractLessonFormulas, type LessonSource } from '../data/formulas';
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
      title: 'Formula and notation quick reference',
      subtitle: 'Symbol key and every displayed formula across all lessons with plain-English summaries.',
      url: '/formulas/',
      keywords: 'equations notation cheat sheet math symbols katex',
    },
    {
      kind: 'lesson',
      title: 'Quiz review and missed-question practice',
      subtitle: 'Browser-saved quiz progress across all 61 lessons with inline missed-question practice.',
      url: '/review/',
      keywords: 'quiz score practice review missed questions',
    },
    {
      kind: 'lesson',
      title: 'Sources, datasets and verification',
      subtitle: 'Where every dataset, formula, pinned Python library and textbook reference comes from.',
      url: '/sources/',
      keywords: 'citations references provenance license',
    },
  ];

  const lessonSources: LessonSource[] = [];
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
      const headingSlugs = new Map<string, string>();
      for (const heading of headings) {
        if (heading.depth === 3 && !headingSlugs.has(heading.text)) {
          headingSlugs.set(heading.text, heading.slug);
        }
        if ((heading.depth !== 2 && heading.depth !== 3) || SKIP_HEADING_SLUGS.has(heading.slug)) continue;
        items.push({
          kind: 'heading',
          title: heading.text,
          subtitle: `${entry.data.title} (${section.title})`,
          url: `${lessonUrl}#${heading.slug}`,
        });
      }
      if (entry.body) {
        lessonSources.push({
          slug: entry.id,
          title: entry.data.title,
          sectionId: section.id,
          sectionTitle: section.title,
          body: entry.body,
          headingSlugs,
        });
      }
    }
  }

  for (const sym of SYMBOL_KEY) {
    items.push({
      kind: 'formula',
      title: sym.name,
      subtitle: `${sym.meaning} (${sym.lessonTitle})`,
      url: '/formulas/#symbols',
      keywords: `${sym.symbolTex} symbol notation`,
    });
  }
  for (const card of extractLessonFormulas(lessonSources)) {
    items.push({
      kind: 'formula',
      title: card.stepHeading,
      subtitle: `${card.lessonTitle} · ${card.inWords || card.sectionTitle}`,
      url: `/formulas/#${card.id}`,
      keywords: `${card.lessonSlug.replace('/', ' ')} formula equation`,
    });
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
