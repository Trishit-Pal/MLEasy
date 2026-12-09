import katex from 'katex';

export type SymbolEntry = {
  symbolTex: string;
  symbolHtml: string;
  name: string;
  meaning: string;
  lessonSlug: string;
  lessonTitle: string;
};

export type FormulaCard = {
  id: string;
  sectionId: string;
  sectionTitle: string;
  lessonSlug: string;
  lessonTitle: string;
  stepHeading: string;
  stepAnchor: string;
  formulasTex: string[];
  formulasHtml: string[];
  inWords: string;
};

export type LessonSource = {
  slug: string;
  title: string;
  sectionId: string;
  sectionTitle: string;
  body: string;
  headingSlugs?: ReadonlyMap<string, string>;
};

const MATH_HEADING = /^## (The math, one step at a time|The rules, one at a time)[ \t]*$/m;
const DISPLAYED_FORMULA = /\$\$([\s\S]*?)\$\$/g;
const IN_WORDS_BLOCK = /<div class="in-words">([\s\S]*?)<\/div>/;

export function renderTexHtml(tex: string, displayMode: boolean): string {
  return katex.renderToString(tex.trim(), {
    displayMode,
    throwOnError: false,
    strict: 'ignore',
  });
}

export function slugifyHeading(text: string): string {
  return text
    .toLowerCase()
    .replace(/<[^>]+>/g, '')
    .replace(/[`*_~]/g, '')
    .replace(/[^a-z0-9\s-]/g, '')
    .trim()
    .replace(/\s+/g, '-');
}

function cleanInWords(raw: string): string {
  return raw
    .replace(/<Term\s+id=["'][^"']+["'][^>]*>([\s\S]*?)<\/Term>/g, '$1')
    .replace(/<[^>]+>/g, '')
    .replace(/\*\*In words:\*\*/i, '')
    .replace(/\*\*(.*?)\*\*/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\$([^$]+)\$/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();
}

function extractMathSection(body: string): string | null {
  const normalized = body.replace(/\r\n/g, '\n');
  const start = normalized.search(MATH_HEADING);
  if (start < 0) return null;
  const afterHeading = normalized.indexOf('\n', start) + 1;
  const next = normalized.slice(afterHeading).search(/^## /m);
  return next < 0 ? normalized.slice(start) : normalized.slice(start, afterHeading + next);
}

const RAW_SYMBOLS: Omit<SymbolEntry, 'symbolHtml'>[] = [
  { symbolTex: 'x, \\mathbf{x}', name: 'Input feature / vector', meaning: 'One measured input or a list of inputs for one example.', lessonSlug: 'starter/vectors-and-matrices', lessonTitle: 'Vectors and matrices' },
  { symbolTex: 'y, \\hat{y}', name: 'True value and prediction', meaning: 'y is the real answer; y-hat is what the model predicts.', lessonSlug: 'regression/linear-regression', lessonTitle: 'Linear regression' },
  { symbolTex: 'w, b, \\theta', name: 'Weights, bias, parameters', meaning: 'Numbers the model adjusts during training to fit data.', lessonSlug: 'regression/linear-regression', lessonTitle: 'Linear regression' },
  { symbolTex: 'L(\\theta), \\nabla L', name: 'Loss and gradient', meaning: 'How wrong the model is, and the uphill slope direction.', lessonSlug: 'starter/slopes-derivatives-gradients', lessonTitle: 'Slopes, derivatives and gradients' },
  { symbolTex: '\\alpha, \\eta', name: 'Learning rate', meaning: 'Step size taken downhill on each gradient descent update.', lessonSlug: 'optimization/gradient-descent', lessonTitle: 'Gradient descent' },
  { symbolTex: '\\lambda', name: 'Penalty / rate parameter', meaning: 'Regularization strength (Ridge/Lasso) or Poisson event rate.', lessonSlug: 'regression/ridge-lasso', lessonTitle: 'Ridge, Lasso and Elastic Net' },
  { symbolTex: '\\mu, \\bar{x}', name: 'Population and sample mean', meaning: 'True center of a distribution vs average of observed rows.', lessonSlug: 'probability/describing-data', lessonTitle: 'Describing data' },
  { symbolTex: '\\sigma^2, s^2', name: 'Population and sample variance', meaning: 'Average squared spread around the mean (n vs n - 1).', lessonSlug: 'probability/describing-data', lessonTitle: 'Describing data' },
  { symbolTex: '\\Sigma', name: 'Sum or covariance matrix', meaning: 'Adding terms together, or pairwise covariances across features.', lessonSlug: 'unsupervised/pca', lessonTitle: 'Principal component analysis (PCA)' },
  { symbolTex: 'P(A \\mid B)', name: 'Conditional probability', meaning: 'Chance of A happening once you already know B happened.', lessonSlug: 'starter/probability-basics', lessonTitle: 'Probability basics' },
  { symbolTex: '\\mathbb{E}[X]', name: 'Expected value', meaning: 'Long-run probability-weighted average of random variable X.', lessonSlug: 'probability/random-variables', lessonTitle: 'Random variables and expected value' },
  { symbolTex: '\\mathcal{N}(\\mu, \\sigma^2)', name: 'Normal (Gaussian) bell', meaning: 'Symmetric bell curve centered at μ with spread σ.', lessonSlug: 'probability/central-limit-theorem', lessonTitle: 'Law of large numbers and the Central Limit Theorem' },
  { symbolTex: '\\text{SE} = \\sigma / \\sqrt{n}', name: 'Standard error', meaning: 'Typical wobble of a sample mean across repeated samples of size n.', lessonSlug: 'probability/central-limit-theorem', lessonTitle: 'Law of large numbers and the Central Limit Theorem' },
  { symbolTex: '\\hat{\\theta}_{\\text{MLE}}', name: 'Maximum likelihood estimate', meaning: 'Parameter value that makes the observed data most probable.', lessonSlug: 'inference/maximum-likelihood', lessonTitle: 'Maximum likelihood estimation' },
  { symbolTex: 'p\\text{-value}', name: 'p-value', meaning: 'Chance of seeing data at least this extreme if the null hypothesis were true.', lessonSlug: 'inference/hypothesis-tests', lessonTitle: 'Hypothesis testing, power and multiple testing' },
  { symbolTex: '1 - \\beta', name: 'Statistical power', meaning: 'Chance a test catches a real effect of target size MDE.', lessonSlug: 'experiments/ab-testing', lessonTitle: 'A/B testing' },
  { symbolTex: 'H(P)', name: 'Shannon entropy', meaning: 'Average surprise in bits carried by probability distribution P.', lessonSlug: 'advanced/information-theory', lessonTitle: 'Information theory: entropy, KL, mutual information and MaxEnt' },
  { symbolTex: 'D_{\\text{KL}}(P \\Vert Q)', name: 'KL divergence', meaning: 'Asymmetric extra surprise from using Q when reality follows P.', lessonSlug: 'advanced/information-theory', lessonTitle: 'Information theory: entropy, KL, mutual information and MaxEnt' },
  { symbolTex: 'I(X; Y)', name: 'Mutual information', meaning: 'Uncertainty about Y removed by knowing X (captures curved links).', lessonSlug: 'advanced/information-theory', lessonTitle: 'Information theory: entropy, KL, mutual information and MaxEnt' },
  { symbolTex: 'r_k', name: 'Lag-k autocorrelation', meaning: 'Correlation between a time series and itself shifted k steps back.', lessonSlug: 'advanced/time-series-foundations', lessonTitle: 'Time series: stationarity, autocorrelation and forecasting' },
  { symbolTex: '\\text{ELBO}(q)', name: 'Evidence Lower Bound', meaning: 'Tractable lower bound maximized in variational inference to shrink KL(q || p).', lessonSlug: 'advanced/variational-multivariate', lessonTitle: 'Variational inference and multivariate methods' },
];

export const SYMBOL_KEY: SymbolEntry[] = RAW_SYMBOLS.map((item) => ({
  ...item,
  symbolHtml: renderTexHtml(item.symbolTex, false),
}));

/** Extracts all displayed formulas and plain-English "In words" summaries from lesson math sections. */
export function extractLessonFormulas(lessons: readonly LessonSource[]): FormulaCard[] {
  const cards: FormulaCard[] = [];

  for (const lesson of lessons) {
    const section = extractMathSection(lesson.body);
    if (!section) continue;
    const body = section.slice(section.indexOf('\n') + 1);
    const parts = body.split(/^(?=### )/m);

    let stepIndex = 0;
    for (const part of parts) {
      if (!part.startsWith('### ')) continue;
      const firstBreak = part.indexOf('\n');
      const heading = (firstBreak >= 0 ? part.slice(4, firstBreak) : part.slice(4)).trim();
      const formulasTex = [...part.matchAll(DISPLAYED_FORMULA)]
        .map((m) => (m[1] ?? '').trim())
        .filter(Boolean);
      if (formulasTex.length === 0) continue;

      stepIndex += 1;
      const inWordsMatch = part.match(IN_WORDS_BLOCK);
      const inWords = inWordsMatch ? cleanInWords(inWordsMatch[1] ?? '') : '';
      const stepAnchor = lesson.headingSlugs?.get(heading) ?? slugifyHeading(heading);

      cards.push({
        id: `${lesson.slug.replace('/', '-')}--${stepIndex}`,
        sectionId: lesson.sectionId,
        sectionTitle: lesson.sectionTitle,
        lessonSlug: lesson.slug,
        lessonTitle: lesson.title,
        stepHeading: heading,
        stepAnchor,
        formulasTex,
        formulasHtml: formulasTex.map((tex) => renderTexHtml(tex, true)),
        inWords,
      });
    }
  }

  return cards;
}
