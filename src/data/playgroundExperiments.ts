export type PlaygroundExperiment = {
  id: string;
  label: string;
  params: Record<string, string>;
  takeaway: string;
};

/**
 * Curated 1-click guided experiments keyed by playgroundAnchorId(title).
 * Params use the same control keys as playgroundUrlState.ts (r_<sliderId>-input, g0, s0, c0, rad0).
 */
export const PLAYGROUND_EXPERIMENTS: Record<string, readonly PlaygroundExperiment[]> = {
  // Starter
  'pg-the-bell-curve': [
    {
      id: 'tight-bell',
      label: 'Tight spread',
      params: { 'r_spread-slider-input': '0.5' },
      takeaway: 'Halving the standard deviation makes the bell twice as tall and pulls nearly all area close to the mean.',
    },
    {
      id: 'wide-bell',
      label: 'Wide spread',
      params: { 'r_spread-slider-input': '2.5' },
      takeaway: 'A larger spread flattens the peak and pushes much more probability into the tails.',
    },
  ],
  'pg-the-slope-of-a-curve-at-one-point': [
    {
      id: 'big-gap',
      label: 'Wide step (secant)',
      params: { 'r_gap-slider-input': '1.5' },
      takeaway: 'A wide step only averages the slope across a long stretch, missing the exact tilt at the point.',
    },
    {
      id: 'tiny-gap',
      label: 'Tiny step (tangent)',
      params: { 'r_gap-slider-input': '0.05' },
      takeaway: 'Shrinking the gap brings the secant line right onto the tangent — that limit is the derivative.',
    },
  ],

  // Probability
  'pg-averages-turn-bell-shaped-as-samples-grow': [
    {
      id: 'small-n',
      label: 'Small sample (n = 2)',
      params: { 'r_sample-size-slider-input': '2' },
      takeaway: 'With only 2 draws per average, the histogram still echoes the skewed shape of the raw population.',
    },
    {
      id: 'large-n',
      label: 'Larger sample (n = 30)',
      params: { 'r_sample-size-slider-input': '30' },
      takeaway: 'Averaging 30 draws turns even a skewed source into a tight, symmetric bell curve.',
    },
  ],
  'pg-markov-chain-states-and-monte-carlo-darts': [
    {
      id: 'early-step',
      label: 'After 1 step',
      params: { 'r_mk-step-slider-input': '1' },
      takeaway: 'After a single transition, the weather forecast still depends heavily on today’s starting state.',
    },
    {
      id: 'steady-state',
      label: 'Long-run steady state',
      params: { 'r_mk-step-slider-input': '25' },
      takeaway: 'After many steps the starting state washes out and the probabilities settle onto the stationary distribution.',
    },
  ],

  // Inference
  'pg-find-the-peak-of-the-log-likelihood': [
    {
      id: 'small-sample',
      label: 'Small sample (n = 10)',
      params: { 'r_mle-n-slider-input': '10', 'r_mle-k-slider-input': '7' },
      takeaway: 'With 10 trials, the log-likelihood dome is broad — many nearby probabilities remain plausible.',
    },
    {
      id: 'large-sample',
      label: 'Large sample (n = 100)',
      params: { 'r_mle-n-slider-input': '100', 'r_mle-k-slider-input': '70' },
      takeaway: 'With 100 trials at the same 70% rate, the peak stays at 0.70 but becomes sharply concentrated.',
    },
  ],
  'pg-confidence-intervals-across-repeated-samples': [
    {
      id: 'small-n-ci',
      label: 'Small sample (n = 10)',
      params: { 'r_ci-n-slider-input': '10' },
      takeaway: 'Small samples produce wide intervals, though roughly 95% still trap the true mean.',
    },
    {
      id: 'large-n-ci',
      label: '4x larger sample (n = 40)',
      params: { 'r_ci-n-slider-input': '40' },
      takeaway: 'Quadrupling n cuts interval width in half because standard error shrinks as 1 / sqrt(n).',
    },
  ],
  'pg-null-curve-power-and-multiple-testing': [
    {
      id: 'borderline-null',
      label: 'Noise near null',
      params: { 'r_ht-xbar-slider-input': '101', 'r_ht-n-slider-input': '25' },
      takeaway: 'A small shift sits well inside the null curve, giving a large p-value and no reason to reject.',
    },
    {
      id: 'clear-signal',
      label: 'Clear tail signal',
      params: { 'r_ht-xbar-slider-input': '106', 'r_ht-n-slider-input': '25' },
      takeaway: 'Pushing the sample mean far into the tail shrinks the shaded p-value well below 0.05.',
    },
  ],
  'pg-update-a-beta-prior-into-a-posterior': [
    {
      id: 'flat-prior',
      label: 'Flat prior (MAP = MLE)',
      params: { 'r_bay-a0-slider-input': '1', 'r_bay-b0-slider-input': '1', 'r_bay-n-slider-input': '20', 'r_bay-k-slider-input': '14' },
      takeaway: 'With a flat Beta(1, 1) prior, the posterior peak matches the raw data rate 14/20 = 0.70 exactly.',
    },
    {
      id: 'strong-prior',
      label: 'Strong sceptical prior',
      params: { 'r_bay-a0-slider-input': '12', 'r_bay-b0-slider-input': '12', 'r_bay-n-slider-input': '10', 'r_bay-k-slider-input': '8' },
      takeaway: 'A strong prior pulls a small 8/10 sample back toward 0.50 until more observations arrive.',
    },
  ],

  // Experiments
  'pg-size-an-a-b-test-and-read-the-result': [
    {
      id: 'two-pp-mde',
      label: '+2 pp MDE',
      params: { 'r_ab-p0-slider-input': '0.1', 'r_ab-mde-slider-input': '0.02' },
      takeaway: 'Detecting a +2 percentage-point lift from 10% needs under 4,000 users per arm at 80% power.',
    },
    {
      id: 'one-pp-mde',
      label: 'Half MDE (+1 pp)',
      params: { 'r_ab-p0-slider-input': '0.1', 'r_ab-mde-slider-input': '0.01' },
      takeaway: 'Halving the minimum detectable effect multiplies required traffic by nearly 4x.',
    },
  ],
  'pg-how-peeking-and-multiple-metrics-inflate-false-wins': [
    {
      id: 'single-look',
      label: '1 planned check',
      params: { g0: '0', 'r_ap-looks-slider-input': '1' },
      takeaway: 'Checking one metric once at the end keeps false alarms right at the nominal 5% budget.',
    },
    {
      id: 'daily-peeking',
      label: '10 daily peeks',
      params: { g0: '0', 'r_ap-looks-slider-input': '10' },
      takeaway: 'Peeking 10 times on an A/A test turns a 5% false-alarm budget into ~20% false wins.',
    },
    {
      id: 'ten-metrics',
      label: '10 metrics at once',
      params: { g0: '1', 'r_ap-metrics-slider-input': '10' },
      takeaway: 'Scanning 10 unrelated metrics at alpha = 0.05 gives a 40.1% chance of at least one false win.',
    },
  ],
  'pg-calibration-curves-brier-score-and-class-imbalance': [
    {
      id: 'raw-overconfident',
      label: 'Raw over-confident (T = 1.0)',
      params: { g0: '0', 'r_rc-temp-slider-input': '1' },
      takeaway: 'Raw scores rank well (same AUC) but push probabilities too close to 0 and 1, hurting log loss.',
    },
    {
      id: 'calibrated-t2',
      label: 'Temperature scaled (T = 2.0)',
      params: { g0: '0', 'r_rc-temp-slider-input': '2' },
      takeaway: 'Dividing logits by 2 keeps ROC AUC untouched while sharply cutting Brier score and log loss.',
    },
    {
      id: 'rare-fraud',
      label: '1% rare positives',
      params: { g0: '1', 'r_rc-prev-slider-input': '0.01' },
      takeaway: 'At 1% prevalence, precision collapses to 15.4% even when sensitivity (90%) and FPR (5%) stay fixed.',
    },
  ],

  // Core ML
  'pg-how-flexible-should-the-model-be': [
    {
      id: 'underfit',
      label: 'Underfit (degree 1)',
      params: { 'r_degree-slider-input': '1' },
      takeaway: 'A straight line is too stiff for the curve, so both training and test errors stay high.',
    },
    {
      id: 'sweet-spot',
      label: 'Balanced (degree 3)',
      params: { 'r_degree-slider-input': '3' },
      takeaway: 'Degree 3 matches the true curve smoothly and reaches the lowest test error.',
    },
    {
      id: 'overfit',
      label: 'Overfit (degree 9)',
      params: { 'r_degree-slider-input': '9' },
      takeaway: 'Degree 9 chases every noisy training point and swings wildly on unseen test points.',
    },
  ],
  'pg-where-to-draw-the-line-between-yes-and-no': [
    {
      id: 'low-cutoff',
      label: 'Catch more positives (0.25)',
      params: { 'r_threshold-slider-input': '0.25' },
      takeaway: 'Lowering the threshold boosts recall (fewer misses) at the cost of extra false alarms.',
    },
    {
      id: 'high-cutoff',
      label: 'Fewer false alarms (0.75)',
      params: { 'r_threshold-slider-input': '0.75' },
      takeaway: 'Raising the threshold improves precision, but more true positives slip past unflagged.',
    },
  ],

  // Regression
  'pg-fit-a-line-to-the-points': [
    {
      id: 'steady-fit',
      label: 'Steady descent',
      params: { 'r_lr-slider-input': '0.02', 'r_steps-slider-input': '120', 'r_noise-slider-input': '3' },
      takeaway: 'A moderate learning rate walks smoothly down the loss curve onto the best-fit line.',
    },
    {
      id: 'overshoot-lr',
      label: 'Step too large',
      params: { 'r_lr-slider-input': '0.14', 'r_steps-slider-input': '60' },
      takeaway: 'Too large a learning rate bounces across the valley instead of settling at the bottom.',
    },
  ],
  'pg-a-penalty-on-big-weights': [
    {
      id: 'no-penalty',
      label: 'No penalty (alpha = 0)',
      params: { 'r_alpha-slider-input': '0' },
      takeaway: 'Without regularisation, weights grow freely to fit training noise.',
    },
    {
      id: 'strong-penalty',
      label: 'Strong shrinkage',
      params: { 'r_alpha-slider-input': '4' },
      takeaway: 'Raising alpha pulls noisy weights toward zero, trading a little training fit for steadier predictions.',
    },
  ],

  // Classification
  'pg-ask-the-nearest-neighbours': [
    {
      id: 'knn-1',
      label: 'k = 1 (jagged)',
      params: { 'r_k-slider-input': '1' },
      takeaway: 'With k = 1, every isolated outlier carves out its own island — classic overfitting.',
    },
    {
      id: 'knn-15',
      label: 'k = 15 (smooth)',
      params: { 'r_k-slider-input': '15' },
      takeaway: 'Polling 15 neighbours smooths away single-point noise, though very large k blurs sharp borders.',
    },
  ],
  'pg-the-widest-street-between-two-groups': [
    {
      id: 'soft-margin',
      label: 'Wide street (low C)',
      params: { 'r_c-slider-input': '-1' },
      takeaway: 'A low C allows a few margin violations in exchange for a wider, calmer boundary.',
    },
    {
      id: 'hard-margin',
      label: 'Strict boundary (high C)',
      params: { 'r_c-slider-input': '2' },
      takeaway: 'High C punishes every misclassified training point, bending tightly around border outliers.',
    },
  ],

  // Trees
  'pg-a-tree-of-questions': [
    {
      id: 'stump',
      label: 'Single split (depth 1)',
      params: { 'r_depth-slider-input': '1' },
      takeaway: 'A depth-1 stump makes only one axis-aligned cut — simple to read, but often too coarse.',
    },
    {
      id: 'deep-tree',
      label: 'Deep tree (depth 6)',
      params: { 'r_depth-slider-input': '6', 'r_leaf-slider-input': '1' },
      takeaway: 'Allowing deep splits with 1-point leaves carves tiny boxes around individual training points.',
    },
  ],
  'pg-gradient-boosting-tree-by-tree': [
    {
      id: 'few-trees',
      label: 'Early stage (3 trees)',
      params: { 'r_boost-trees-slider-input': '3', 'r_boost-rate-slider-input': '0.1' },
      takeaway: 'After 3 small trees, residuals are still large because each tree only nudges the prediction slightly.',
    },
    {
      id: 'many-trees',
      label: 'Mature ensemble (25 trees)',
      params: { 'r_boost-trees-slider-input': '25', 'r_boost-rate-slider-input': '0.15' },
      takeaway: 'Stacking many shallow trees steadily shrinks the remaining residuals into a smooth fit.',
    },
  ],

  // Unsupervised
  'pg-k-means-step-by-step': [
    {
      id: 'k-too-small',
      label: 'Too few groups (k = 2)',
      params: { 'r_k-slider-input': '2' },
      takeaway: 'With k = 2, two distinct clouds get merged under a single centroid sitting between them.',
    },
    {
      id: 'k-just-right',
      label: 'Natural groups (k = 3)',
      params: { 'r_k-slider-input': '3' },
      takeaway: 'At k = 3, each centroid settles near the centre of one real cluster.',
    },
  ],
  'pg-clusters-are-the-dense-regions': [
    {
      id: 'tight-eps',
      label: 'Tight radius (many noise points)',
      params: { 'r_eps-slider-input': '0.25' },
      takeaway: 'When eps is too small, points cannot find enough neighbours and most get marked as noise.',
    },
    {
      id: 'wide-eps',
      label: 'Wide radius (merged blobs)',
      params: { 'r_eps-slider-input': '1.2' },
      takeaway: 'When eps is too large, separate dense clouds bridge together into one giant cluster.',
    },
  ],

  // Optimisation
  'pg-three-ways-to-take-a-step': [
    {
      id: 'tiny-batch',
      label: 'Mini-batch (noisy steps)',
      params: { 'r_batch-slider-input': '4', 'r_updates-slider-input': '40' },
      takeaway: 'Small batches zig-zag because each gradient is estimated from just a few points, yet make fast progress.',
    },
    {
      id: 'large-batch',
      label: 'Large batch (smooth steps)',
      params: { 'r_batch-slider-input': '40', 'r_updates-slider-input': '40' },
      takeaway: 'Larger batches average out noise and follow a steadier path down the slope.',
    },
  ],

  // Neural networks
  'pg-train-a-small-network': [
    {
      id: 'tiny-net',
      label: 'Small network (1 layer, 3 units)',
      params: { 'r_layers-slider-input': '1', 'r_neurons-slider-input': '3' },
      takeaway: 'A tiny network can only bend the boundary gently — enough for simple shapes, tight on spirals.',
    },
    {
      id: 'richer-net',
      label: 'Wider network (2 layers, 8 units)',
      params: { 'r_layers-slider-input': '2', 'r_neurons-slider-input': '8' },
      takeaway: 'Extra hidden units combine into curved regions that separate tangled classes cleanly.',
    },
  ],

  // Advanced
  'pg-fit-a-simple-curve-to-a-tough-posterior-variational-inference': [
    {
      id: 'mode-seeking',
      label: 'Mode-seeking (high ELBO)',
      params: { 'r_vi-mu-slider-input': '2', 'r_vi-sigma-slider-input': '0.55' },
      takeaway: 'Maximising ELBO hugs the taller peak tightly (reverse KL = 0.51) while ignoring the smaller peak.',
    },
    {
      id: 'mass-covering',
      label: 'Mass-covering (wide bell)',
      params: { 'r_vi-mu-slider-input': '0.39', 'r_vi-sigma-slider-input': '2.36' },
      takeaway: 'Stretching across both peaks cuts forward KL, but puts mass into the empty valley and lowers ELBO.',
    },
  ],
};
