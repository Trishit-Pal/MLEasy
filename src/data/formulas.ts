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
  inWordsHtml: string;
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
    throwOnError: true,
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

const TEX_SYMBOLS: Readonly<Record<string, string>> = {
  alpha: 'α',
  beta: 'β',
  gamma: 'γ',
  delta: 'δ',
  epsilon: 'ε',
  varepsilon: 'ε',
  zeta: 'ζ',
  eta: 'η',
  theta: 'θ',
  vartheta: 'θ',
  kappa: 'κ',
  lambda: 'λ',
  mu: 'μ',
  nu: 'ν',
  xi: 'ξ',
  pi: 'π',
  rho: 'ρ',
  sigma: 'σ',
  tau: 'τ',
  phi: 'φ',
  varphi: 'φ',
  chi: 'χ',
  psi: 'ψ',
  omega: 'ω',
  Gamma: 'Γ',
  Delta: 'Δ',
  Theta: 'Θ',
  Lambda: 'Λ',
  Pi: 'Π',
  Sigma: 'Σ',
  Phi: 'Φ',
  Psi: 'Ψ',
  Omega: 'Ω',
  ell: 'ℓ',
  nabla: '∇',
  partial: '∂',
  infty: '∞',
  div: '÷',
  times: '×',
  cdot: '·',
  cdots: '⋯',
  ldots: '…',
  dots: '…',
  pm: '±',
  mp: '∓',
  le: '≤',
  leq: '≤',
  ge: '≥',
  geq: '≥',
  ne: '≠',
  neq: '≠',
  approx: '≈',
  sim: '∼',
  propto: '∝',
  equiv: '≡',
  in: '∈',
  notin: '∉',
  subset: '⊂',
  subseteq: '⊆',
  cup: '∪',
  cap: '∩',
  mid: '|',
   '|': '|',
  Vert: '||',
  lVert: '||',
  rVert: '||',
  langle: '⟨',
  rangle: '⟩',
  to: '→',
  rightarrow: '→',
  Rightarrow: '⇒',
  leftarrow: '←',
  gets: '←',
  leftrightarrow: '↔',
  iff: '⇔',
  forall: '∀',
  exists: '∃',
  sum: '∑',
  prod: '∏',
  int: '∫',
  log: 'log',
  ln: 'ln',
  exp: 'exp',
  sin: 'sin',
  cos: 'cos',
  tan: 'tan',
  min: 'min',
  max: 'max',
  argmin: 'argmin',
  argmax: 'argmax',
  Var: 'Var',
  Cov: 'Cov',
  Corr: 'Corr',
  Pr: 'Pr',
  left: '',
  right: '',
  bigl: '',
  bigr: '',
  Bigl: '',
  Bigr: '',
  quad: ' ',
  qquad: ' ',
};

/** Converts an inline TeX snippet into clean readable plain text with zero raw backslash commands. */
export function texToPlainText(tex: string): string {
  let out = tex.trim();
  out = out.replace(/\\[,;:!]/g, ' ');
  out = out.replace(/\\([{}%_#$&])/g, '$1');
  // Iterative unwrapping for nested macros such as \hat{\theta}_{\text{MLE}} or \frac{\text{Cov}(X,Y)}{\sigma_X}
  for (let pass = 0; pass < 4; pass++) {
    const prev = out;
    out = out
      .replace(/\\(?:text|textrm|textbf|textit|texttt|mathrm|mathbf|mathbb|mathcal|operatorname)\s*\{([^{}]*)\}/g, '$1')
      .replace(/\\binom\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g, 'C($1, $2)')
      .replace(/\\(?:d|t)?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g, '($1 / $2)')
      .replace(/\\sqrt\s*\{([^{}]*)\}/g, '√($1)')
      .replace(/\\hat\s*\{([^{}]*)\}/g, '$1\u0302')
      .replace(/\\bar\s*\{([^{}]*)\}/g, '$1\u0304')
      .replace(/\\overline\s*\{([^{}]*)\}/g, '$1\u0304')
      .replace(/\\tilde\s*\{([^{}]*)\}/g, '$1\u0303')
      .replace(/\\vec\s*\{([^{}]*)\}/g, '$1\u20d7');
    if (out === prev) break;
  }
  out = out.replace(/\\hat\s+([A-Za-z0-9])/g, '$1\u0302');
  out = out.replace(/\\bar\s+([A-Za-z0-9])/g, '$1\u0304');
  out = out.replace(/\\([A-Za-z]+)/g, (_, cmd: string) => (cmd in TEX_SYMBOLS ? TEX_SYMBOLS[cmd]! : cmd));
  out = out.replace(/\{([^{}]*)\}/g, '$1');
  return out.replace(/\s+/g, ' ').trim();
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatProseHtml(prose: string): string {
  // Escape HTML first, then convert inline markdown **bold** and `code` spans safely.
  return escapeHtml(prose)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
}

function stripInWordsWrappers(raw: string): string {
  return raw
    .replace(/<Term\s+id=["'][^"']+["'][^>]*>([\s\S]*?)<\/Term>/g, '$1')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/<[^>]+>/g, '')
    .replace(/^\s*\*\*In words:?\*\*\s*/i, '')
    .trim();
}

function formatInWords(raw: string): { plain: string; html: string } {
  const stripped = stripInWordsWrappers(raw);
  if (!stripped) return { plain: '', html: '' };

  const plainParts: string[] = [];
  const htmlParts: string[] = [];
  let cursor = 0;
  const inlineMath = /\$([^$\n]+)\$/g;
  let match: RegExpExecArray | null;

  while ((match = inlineMath.exec(stripped)) !== null) {
    if (match.index > cursor) {
      const prose = stripped.slice(cursor, match.index);
      plainParts.push(prose);
      htmlParts.push(formatProseHtml(prose));
    }
    const tex = match[1] ?? '';
    plainParts.push(texToPlainText(tex));
    htmlParts.push(renderTexHtml(tex, false));
    cursor = match.index + match[0].length;
  }
  if (cursor < stripped.length) {
    const tail = stripped.slice(cursor);
    plainParts.push(tail);
    htmlParts.push(formatProseHtml(tail));
  }

  const plain = plainParts
    .join('')
    .replace(/\*\*(.*?)\*\*/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();

  const html = htmlParts.join('').replace(/\s+/g, ' ').trim();
  return { plain, html };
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
      const { plain: inWords, html: inWordsHtml } = inWordsMatch ? formatInWords(inWordsMatch[1] ?? '') : { plain: '', html: '' };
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
        inWordsHtml,
      });
    }
  }

  return cards;
}
