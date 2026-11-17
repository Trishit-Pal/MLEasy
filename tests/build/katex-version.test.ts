import { createRequire } from 'node:module';
import { expect, test } from 'vitest';

// Formulas are turned into HTML by the copy of KaTeX that rehype-katex uses,
// and styled by the KaTeX stylesheet the layout imports. If these are two different
// versions, class names differ and subscripts and fractions are drawn wrong.
test('the KaTeX stylesheet comes from the same KaTeX version that renders the formulas', () => {
  const fromProject = createRequire(import.meta.url);
  const fromRehypeKatex = createRequire(fromProject.resolve('rehype-katex'));

  const stylesheetVersion = fromProject('katex/package.json').version;
  const rendererVersion = fromRehypeKatex('katex/package.json').version;

  expect(stylesheetVersion).toBe(rendererVersion);
});
