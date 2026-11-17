import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const quizQuestion = z
  .object({
    q: z.string(),
    options: z.array(z.string()).min(2).max(5),
    answer: z.number().int().min(0),
    why: z.string(),
  })
  .refine((question) => question.answer < question.options.length, {
    message: 'quiz "answer" must be the position of one of the options (starting at 0)',
  });

const topics = defineCollection({
  loader: glob({ base: './src/content/topics', pattern: '**/*.mdx' }),
  schema: z.object({
    title: z.string(),
    oneLine: z.string(),
    readFirst: z.array(z.string()).default([]),
    summary: z.object({
      useWhen: z.array(z.string()).min(1),
      strengths: z.array(z.string()).min(1),
      weaknesses: z.array(z.string()).min(1),
      keySettings: z.array(z.object({ name: z.string(), note: z.string() })).min(1),
    }),
    quiz: z.array(quizQuestion).length(5),
    libraries: z.array(z.string()).default([]),
  }),
});

export const collections = { topics };
