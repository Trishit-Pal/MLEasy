// The order in which a quiz shows the options of a question.
// Lesson files tend to put the right answer in the same place, so the options are shown in a shuffled order.
// The order depends only on the text of the question: the same quiz looks the same on every visit and for the whole class.

import { mulberry32 } from '../ml/rng';

type Orderable = { q: string; options: string[] };

/** A whole number made from a text (FNV-1a), used as the seed for the shuffle. */
function hashOf(text: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

/** True for options such as "0.25", "−4", "70%" or "About 78%": lists of numbers stay in the order they were written. */
const startsWithNumber = (option: string) => /^(about\s+)?[-−+]?\d/i.test(option.trim());

/** The indexes of the options in the order they are shown. */
export function displayOrder(question: Orderable): number[] {
  const order = question.options.map((_, index) => index);
  if (order.length < 2 || question.options.every(startsWithNumber)) return order;
  const rand = mulberry32(hashOf(question.q));
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}
