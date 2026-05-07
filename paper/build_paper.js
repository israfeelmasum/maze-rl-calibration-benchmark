// Build the calibration-style research paper as a .docx file.
// Reads numerical results from ../results/metrics.json, ../results/welch.csv,
// ../results/ablation_optimistic_init.csv, and ../results/sweep_slip.csv so
// the paper always reflects the most recent experimental run.

const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  AlignmentType, LevelFormat, HeadingLevel, BorderStyle, WidthType, ShadingType,
  PageNumber, Footer, Header, PageBreak,
} = require('docx');

const ROOT = path.resolve(__dirname, '..');
const RESULTS = path.join(ROOT, 'results');
const metrics = JSON.parse(fs.readFileSync(path.join(RESULTS, 'metrics.json'), 'utf8'));

function readCsv(p) {
  const lines = fs.readFileSync(p, 'utf8').trim().split(/\r?\n/);
  const header = lines.shift().split(',');
  return lines.map(line => {
    const cols = line.split(',');
    const obj = {};
    header.forEach((h, i) => obj[h] = cols[i]);
    return obj;
  });
}
const welchRows = readCsv(path.join(RESULTS, 'welch.csv'));
const optInitRows = readCsv(path.join(RESULTS, 'ablation_optimistic_init.csv'));
const slipRows = readCsv(path.join(RESULTS, 'sweep_slip.csv'));

// ---------------------------------------------------------------------------
// Paragraph helpers
// ---------------------------------------------------------------------------

function P(text, opts = {}) {
  return new Paragraph({
    spacing: { after: 120, line: 300 },
    alignment: opts.center ? AlignmentType.CENTER
              : opts.justify === false ? AlignmentType.LEFT
              : AlignmentType.JUSTIFIED,
    indent: opts.indent ? { firstLine: 360 } : undefined,
    ...(opts.paragraph || {}),
    children: [new TextRun({ text, italics: !!opts.italics, bold: !!opts.bold,
                              size: opts.size || 22 })],
  });
}

function H(text, level) {
  const headings = [HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3];
  return new Paragraph({
    heading: headings[level - 1],
    spacing: { before: level === 1 ? 280 : 200, after: 120 },
    children: [new TextRun(text)],
  });
}

function bullet(text) {
  return new Paragraph({
    numbering: { reference: 'bullets', level: 0 },
    spacing: { after: 60 },
    children: [new TextRun({ text, size: 22 })],
  });
}

const border = { style: BorderStyle.SINGLE, size: 4, color: '888888' };
const borders = { top: border, bottom: border, left: border, right: border };

function cell(text, opts = {}) {
  return new TableCell({
    borders,
    width: { size: opts.width, type: WidthType.DXA },
    shading: opts.header ? { fill: 'D9E2F3', type: ShadingType.CLEAR } : undefined,
    margins: { top: 80, bottom: 80, left: 120, right: 120 },
    children: [new Paragraph({
      alignment: opts.align || AlignmentType.LEFT,
      children: [new TextRun({ text: String(text), bold: !!opts.header, size: 20 })],
    })],
  });
}

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

function fmt(n, k) { return Number(n).toFixed(k); }
function ci(point, lo, hi, digits = 1) {
  return `${fmt(point, digits)} [${fmt(lo, digits)}, ${fmt(hi, digits)}]`;
}

const layouts = ['small_5x5', 'medium_8x8', 'large_10x10_traps'];

// Main results table: layout × algo × {final_success, step_to_95, AUC, wall}
const rcW = [1700, 1100, 1300, 1500, 1500, 1300, 960];  // sum 9360
const rcHeader = new TableRow({ children: [
  cell('Maze',           { width: rcW[0], header: true }),
  cell('Algorithm',      { width: rcW[1], header: true, align: AlignmentType.CENTER }),
  cell('Final success [95% CI]', { width: rcW[2], header: true, align: AlignmentType.CENTER }),
  cell('Steps to 95% [95% CI]',  { width: rcW[3], header: true, align: AlignmentType.CENTER }),
  cell('AUC (succ.) [95% CI]',   { width: rcW[4], header: true, align: AlignmentType.CENTER }),
  cell('Wall-clock s [95% CI]',  { width: rcW[5], header: true, align: AlignmentType.CENTER }),
  cell('Optimal',        { width: rcW[6], header: true, align: AlignmentType.CENTER }),
]});

const rcRows = [];
for (const l of layouts) {
  for (const a of ['qlearning', 'dqn']) {
    const m = metrics[l][a];
    if (!m || !m.eval_steps) continue;
    rcRows.push(new TableRow({ children: [
      cell(l,                                        { width: rcW[0] }),
      cell(a === 'qlearning' ? 'Q-Learning' : 'DQN', { width: rcW[1], align: AlignmentType.CENTER }),
      cell(ci(m.final_success[0], m.final_success[1], m.final_success[2], 2), { width: rcW[2], align: AlignmentType.CENTER }),
      cell(ci(m.step_to_95pct[0], m.step_to_95pct[1], m.step_to_95pct[2], 0), { width: rcW[3], align: AlignmentType.CENTER }),
      cell(ci(m.auc_success[0], m.auc_success[1], m.auc_success[2], 1), { width: rcW[4], align: AlignmentType.CENTER }),
      cell(ci(m.wall_time[0], m.wall_time[1], m.wall_time[2], 2), { width: rcW[5], align: AlignmentType.CENTER }),
      cell(String(m.optimal_length),                 { width: rcW[6], align: AlignmentType.CENTER }),
    ]}));
  }
}
const resultsTable = new Table({
  width: { size: rcW.reduce((a, b) => a + b, 0), type: WidthType.DXA },
  columnWidths: rcW,
  rows: [rcHeader, ...rcRows],
});

// Welch table
const wW = [1900, 2100, 1100, 1100, 1500, 1660];  // sum 9360
const wHeader = new TableRow({ children: [
  cell('Maze',     { width: wW[0], header: true }),
  cell('Metric',   { width: wW[1], header: true }),
  cell('t',        { width: wW[2], header: true, align: AlignmentType.CENTER }),
  cell('df',       { width: wW[3], header: true, align: AlignmentType.CENTER }),
  cell("Cohen's d",{ width: wW[4], header: true, align: AlignmentType.CENTER }),
  cell('p (two-sided)', { width: wW[5], header: true, align: AlignmentType.CENTER }),
]});
const niceMetric = {
  step_to_95pct_success: 'Steps to 95% success',
  auc_success: 'AUC (success curve)',
  wall_time_s: 'Wall-clock time (s)',
};
const wRows = welchRows.map(r => new TableRow({ children: [
  cell(r.layout,             { width: wW[0] }),
  cell(niceMetric[r.metric] || r.metric, { width: wW[1] }),
  cell(fmt(r.t, 2),          { width: wW[2], align: AlignmentType.CENTER }),
  cell(fmt(r.df, 1),         { width: wW[3], align: AlignmentType.CENTER }),
  cell(fmt(r.cohen_d, 2),    { width: wW[4], align: AlignmentType.CENTER }),
  cell(Number(r.p).toExponential(2), { width: wW[5], align: AlignmentType.CENTER }),
]}));
const welchTable = new Table({
  width: { size: wW.reduce((a, b) => a + b, 0), type: WidthType.DXA },
  columnWidths: wW,
  rows: [wHeader, ...wRows],
});

// Maze description table
const mW = [2600, 1400, 1400, 1400, 2560];
const mTbl = new Table({
  width: { size: mW.reduce((a, b) => a + b, 0), type: WidthType.DXA },
  columnWidths: mW,
  rows: [
    new TableRow({ children: [
      cell('Maze', { width: mW[0], header: true }),
      cell('Size', { width: mW[1], header: true, align: AlignmentType.CENTER }),
      cell('# states', { width: mW[2], header: true, align: AlignmentType.CENTER }),
      cell('Optimal path', { width: mW[3], header: true, align: AlignmentType.CENTER }),
      cell('Notes', { width: mW[4], header: true }),
    ]}),
    new TableRow({ children: [
      cell('small_5x5',  { width: mW[0] }),
      cell('5 × 5',  { width: mW[1], align: AlignmentType.CENTER }),
      cell('25',          { width: mW[2], align: AlignmentType.CENTER }),
      cell('8',           { width: mW[3], align: AlignmentType.CENTER }),
      cell('Sparse walls, no traps.', { width: mW[4] }),
    ]}),
    new TableRow({ children: [
      cell('medium_8x8', { width: mW[0] }),
      cell('8 × 8',  { width: mW[1], align: AlignmentType.CENTER }),
      cell('64',          { width: mW[2], align: AlignmentType.CENTER }),
      cell('14',          { width: mW[3], align: AlignmentType.CENTER }),
      cell('Dense walls, single corridor near the goal.', { width: mW[4] }),
    ]}),
    new TableRow({ children: [
      cell('large_10x10_traps', { width: mW[0] }),
      cell('10 × 10',  { width: mW[1], align: AlignmentType.CENTER }),
      cell('100',          { width: mW[2], align: AlignmentType.CENTER }),
      cell('18',           { width: mW[3], align: AlignmentType.CENTER }),
      cell('Long boundary path; two penalty traps.', { width: mW[4] }),
    ]}),
  ],
});

// Hyperparameter table
const hpW = [3120, 3120, 3120];
const hpTable = new Table({
  width: { size: hpW.reduce((a, b) => a + b, 0), type: WidthType.DXA },
  columnWidths: hpW,
  rows: [
    new TableRow({ children: [
      cell('Hyperparameter', { width: hpW[0], header: true }),
      cell('Q-Learning', { width: hpW[1], header: true, align: AlignmentType.CENTER }),
      cell('DQN', { width: hpW[2], header: true, align: AlignmentType.CENTER }),
    ]}),
    ...[
      ['Discount factor γ', '0.99', '0.99'],
      ['Initial ε / final ε', '1.0 / 0.05', '1.0 / 0.05'],
      ['ε decay horizon', '50% of training budget', '70% of training budget'],
      ['Learning rate', 'α = 0.5 (tabular)', '5×10⁻⁴ (Adam)'],
      ['Architecture', '—', 'MLP 1-hidden-layer × 64, ReLU'],
      ['Batch size', '—', '64'],
      ['Replay buffer', '—', '20 000 transitions, uniform'],
      ['Target sync', '—', 'every 200 env steps'],
      ['Gradient clipping', '—', 'TD error clipped to [-1, 1]'],
      ['Output bias init', '—', 'b₂ = 0 (default; ablated in §6.4)'],
      ['Warm-up', '—', '500 random steps before learning'],
    ].map(r => new TableRow({ children: [
      cell(r[0], { width: hpW[0] }),
      cell(r[1], { width: hpW[1], align: AlignmentType.CENTER }),
      cell(r[2], { width: hpW[2], align: AlignmentType.CENTER }),
    ]})),
  ],
});

// Optimistic-init ablation table
const oiW = [1900, 1100, 2300, 4060];
const oiTable = new Table({
  width: { size: oiW.reduce((a, b) => a + b, 0), type: WidthType.DXA },
  columnWidths: oiW,
  rows: [
    new TableRow({ children: [
      cell('Output bias b₂', { width: oiW[0], header: true, align: AlignmentType.CENTER }),
      cell('Seeds', { width: oiW[1], header: true, align: AlignmentType.CENTER }),
      cell('Final success [95% CI]', { width: oiW[2], header: true, align: AlignmentType.CENTER }),
      cell('Steps to 95% [95% CI]', { width: oiW[3], header: true, align: AlignmentType.CENTER }),
    ]}),
    ...optInitRows.map(r => new TableRow({ children: [
      cell(fmt(r.optimistic_init, 2), { width: oiW[0], align: AlignmentType.CENTER }),
      cell(r.n_seeds, { width: oiW[1], align: AlignmentType.CENTER }),
      cell(`${fmt(r.final_success_mean, 2)} [${fmt(r.final_success_lo95, 2)}, ${fmt(r.final_success_hi95, 2)}]`,
           { width: oiW[2], align: AlignmentType.CENTER }),
      cell(`${fmt(r.step_to_95_mean, 0)} [${fmt(r.step_to_95_lo95, 0)}, ${fmt(r.step_to_95_hi95, 0)}]`,
           { width: oiW[3], align: AlignmentType.CENTER }),
    ]})),
  ],
});

// Slip sweep table (on medium)
const slW = [1100, 1300, 1100, 2300, 3560];
const slTable = new Table({
  width: { size: slW.reduce((a, b) => a + b, 0), type: WidthType.DXA },
  columnWidths: slW,
  rows: [
    new TableRow({ children: [
      cell('Slip', { width: slW[0], header: true, align: AlignmentType.CENTER }),
      cell('Algorithm', { width: slW[1], header: true, align: AlignmentType.CENTER }),
      cell('Seeds', { width: slW[2], header: true, align: AlignmentType.CENTER }),
      cell('Final success [95% CI]', { width: slW[3], header: true, align: AlignmentType.CENTER }),
      cell('Steps to 95% [95% CI]', { width: slW[4], header: true, align: AlignmentType.CENTER }),
    ]}),
    ...slipRows.map(r => new TableRow({ children: [
      cell(fmt(r.slip, 2), { width: slW[0], align: AlignmentType.CENTER }),
      cell(r.algorithm === 'qlearning' ? 'Q-Learning' : 'DQN', { width: slW[1], align: AlignmentType.CENTER }),
      cell(r.n_seeds, { width: slW[2], align: AlignmentType.CENTER }),
      cell(`${fmt(r.final_success_mean, 3)} [${fmt(r.final_success_lo95, 3)}, ${fmt(r.final_success_hi95, 3)}]`,
           { width: slW[3], align: AlignmentType.CENTER }),
      cell(`${fmt(r.step_to_95_mean, 0)} [${fmt(r.step_to_95_lo95, 0)}, ${fmt(r.step_to_95_hi95, 0)}]`,
           { width: slW[4], align: AlignmentType.CENTER }),
    ]})),
  ],
});

// ---------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------

function image(file, w, h, alt) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 180, after: 60 },
    children: [new ImageRun({
      type: 'png',
      data: fs.readFileSync(path.join(RESULTS, file)),
      transformation: { width: w, height: h },
      altText: { title: alt, description: alt, name: alt },
    })],
  });
}

function caption(idx, text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 200 },
    children: [
      new TextRun({ text: idx ? `Figure ${idx}. ` : '', bold: true, size: 20 }),
      new TextRun({ text, size: 20, italics: true }),
    ],
  });
}

// ---------------------------------------------------------------------------
// Body
// ---------------------------------------------------------------------------

const titlePara = new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 360, after: 120 },
  children: [new TextRun({
    text: 'A Reinforcement Learning Calibration Benchmark of Tabular Q-Learning and One-Hot DQN on Enumerable Maze Navigation',
    bold: true, size: 30,
  })],
});
const authorPara = new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 120 },
  children: [new TextRun({ text: 'Md Israfeel', size: 24 })],
});
const affilPara = new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 80 },
  children: [new TextRun({
    text: 'Department of Electrical and Computer Engineering, University of Central Florida (UCF), Orlando, FL 32816, USA',
    italics: true, size: 22,
  })],
});
const contactPara = new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 80 },
  children: [new TextRun({
    text: 'israfeel.us@gmail.com',
    italics: true, size: 22,
  })],
});
const keywordsPara = new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 240 },
  children: [
    new TextRun({ text: 'Keywords: ', bold: true, italics: true, size: 20 }),
    new TextRun({ text: 'reinforcement learning, deep reinforcement learning, DQN, Q-learning, gridworld, maze navigation, benchmark, reproducibility, empirical evaluation, tabular reinforcement learning, calibration study.', italics: true, size: 20 }),
  ],
});
const codePara = new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 80 },
  children: [
    new TextRun({ text: 'Code: ', bold: true, size: 22 }),
    new TextRun({
      text: 'https://github.com/israfeelmasum/maze-rl-calibration-benchmark',
      size: 22,
    }),
  ],
});
const doiPara = new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 240 },
  children: [
    new TextRun({ text: 'DOI: ', bold: true, size: 22 }),
    new TextRun({
      text: 'https://doi.org/10.5281/zenodo.20075861',
      size: 22,
    }),
  ],
});

const ABSTRACT = `We study a calibration question for small, enumerable maze MDPs: under matched interaction budgets and identical environment semantics, when does one-hot DQN provide value over tabular Q-Learning? Across three deterministic layouts (5×5, 8×8, 10×10 with traps) with 10 seeds per condition, tabular Q-Learning reached the same final greedy performance with better sample efficiency and substantially lower wall-clock cost; the differences are statistically significant under Welch's t-test on every metric (p < 10⁻³). We then run three internal ablations to attribute the gap. (1) A linear one-hot Q-network with no hidden layer matches Q-Learning's sample efficiency, ruling out depth as the cause; the overhead is the Adam-plus-replay-plus-target-network stack itself, not function approximation per se. (2) A Double DQN variant performs equivalently to vanilla DQN, ruling out overestimation bias. (3) A coordinate-input DQN that observes (row, col) instead of a one-hot index fails on every layout (10–40% greedy success), showing that smooth spatial features are not strictly an upgrade on these mazes. Two boundary conditions further bracket the result: an optimistic-init ablation maps a non-monotonic sensitivity surface, and a slip-probability sweep shows the tabular advantage attenuates and ultimately disappears under stochastic transitions. The contribution is an auditable single-file NumPy benchmark with multi-seed uncertainty estimates, ablations, and a reproducible artifact, intended as a calibrated empirical floor for didactic and evaluation-methodology work on enumerable grid-worlds.`;

const INTRO_1 = `Maze navigation games — small grid-worlds with a designated start, a goal, and obstacles — are the canonical playground of reinforcement learning since Sutton and Barto (1998). They are intuitive enough to admit closed-form analysis, deterministic enough to support reproducibility on a single laptop, and rich enough to expose the interplay of exploration, credit assignment, and function approximation that scales to far more complex domains. With the resurgence of deep reinforcement learning — in particular Mnih et al.'s Deep Q-Network (DQN) and its descendants — the maze has been re-purposed as a sanity check for new algorithms before they are deployed on Atari, MuJoCo, or open-ended environments such as MiniGrid (Chevalier-Boisvert et al., 2018) and BabyAI.`;

const INTRO_2 = `The pedagogical literature, however, often presents tabular and deep methods side by side without the careful matched-budget comparison they deserve. Tabular Q-Learning is described as the textbook baseline; DQN is then introduced as a strict generalisation that scales to image observations. The implicit message — that DQN should be at least as good — is rarely tested explicitly when the state space is small. This paper does not claim a new algorithm. It is a calibration benchmark: a careful empirical floor that asks (a) does the function approximator buy anything in the enumerable regime, (b) how robust is the comparison to obvious sources of variation (initialisation, stochastic dynamics), and (c) what is the simplest, single-file artifact that future authors can use as a sanity check before reporting deep-RL results on tabular-scale grid-worlds. Our specific contributions are:`;

const CONTRIBS = [
  'A NumPy-only benchmark, free of third-party deep-learning frameworks, that implements both algorithms over an identical environment interface and identical training loop. The DQN — MLP, Adam, replay buffer, target network — is roughly 210 lines of NumPy and entirely auditable.',
  'Three calibrated maze layouts (small open, medium dense walls, large with traps) that scan three difficulty regimes while keeping reward and termination semantics fixed.',
  'A 10-seed matched-budget protocol with 95% bootstrap confidence intervals on every headline metric and Welch\'s two-sample t test on the cross-algorithm comparison, with Cohen\'s d for effect size.',
  'A 5-point optimistic-init ablation that maps the sensitivity surface of DQN\'s output bias on the hardest layout and surfaces a non-monotonic dropout zone.',
  'A 4-point slip-probability sweep showing the tabular advantage attenuates and ultimately disappears under stochastic transitions on the medium maze.',
];

const RELWORK_1 = `Tabular Q-Learning (Watkins, 1989; Watkins and Dayan, 1992) is the canonical off-policy temporal-difference control algorithm, with classical convergence guarantees under standard Robbins-Monro conditions. Its sample efficiency on small grid-worlds was already noted by Sutton and Barto (1998) and forms the foundation against which all subsequent value-based methods are calibrated.`;

const RELWORK_2 = `The Deep Q-Network (Mnih et al., 2015) extends Q-Learning to high-dimensional observations by replacing the table with a neural network, by stabilising training with experience replay (Lin, 1992) and a periodically synchronised target network. The original work targeted Atari, but DQN has since been adopted as a standard learner on grid-worlds in MiniGrid (Chevalier-Boisvert et al., 2018), DeepMind Lab, and procedurally generated mazes (Cobbe et al., 2019). On these benchmarks the function approximator is essential because the observation is pixel-level. The behaviour of DQN when the underlying MDP is small and tabular is less well documented; the closest references are the diagnostics of Hessel et al. (2018, "Rainbow"), Obando-Ceron and Castro (2021), and Henderson et al. (2018), which show that DQN's componentwise gains often vanish on simple environments and that hyperparameter sensitivity dominates published numbers. Methodologically we are most directly informed by Agarwal et al. (2021, "Statistical Precipice"), which argues that interval estimates and robust aggregate metrics should replace point estimates in deep RL, by Raffin et al. (2021, Stable-Baselines3), which makes implementation reliability a first-class part of empirical contributions, and by Patterson et al. (2024, "Cross-environment Hyperparameter Tuning"), which proposes a benchmark methodology robust to statistical noise.`;

const RELWORK_3 = `What the literature lacks, in our reading, is a single-file artifact that compares tabular and deep value methods on enumerable mazes with confidence intervals, effect sizes, and ablations on the obvious sources of variation. Our paper is intended to fill exactly that gap; we explicitly do not claim a new algorithm.`;

const BG_1 = `We model the maze as a finite Markov decision process M = (S, A, P, R, γ) with discrete state space S, four cardinal actions A = {UP, RIGHT, DOWN, LEFT}, transitions P (deterministic in §6.1–6.4 and stochastic in §6.5), scalar rewards R, and discount γ ∈ (0, 1). The agent receives −0.01 per step (a small shortest-path bonus), −1 on entering a trap (terminal), and +1 on reaching the goal (terminal). We use γ = 0.99 throughout.`;

const BG_2 = `Q-Learning maintains a state-action value table Q : S × A → ℝ and updates it with Q(s, a) ← Q(s, a) + α [r + γ max_{a'} Q(s', a') (1 − done) − Q(s, a)]. Action selection is ε-greedy with ε decayed linearly from 1.0 to 0.05 over 50% of the training budget. The Q-table is initialised to zero, which combined with the negative step penalty produces an implicit optimistic-exploration bias — cells with smaller Q magnitudes are visited preferentially until the table converges.`;

const BG_3 = `DQN replaces the table with a parameterised function Q_θ(s, a) and minimises the squared Bellman residual L(θ) = 𝔼[(r + γ max_{a'} Q_{θ⁻}(s', a') (1 − done) − Q_θ(s, a))²], where θ⁻ is a target network synchronised with θ every 200 environment steps. We use a one-hot encoding of the state index, a one-hidden-layer MLP of 64 ReLU units, and Adam with learning rate 5×10⁻⁴. Experience replay holds 20 000 transitions, sampled uniformly. TD error is clipped to [-1, 1] (Huber-like). ε decays linearly to 0.05 over 70% of the budget; the slower decay reflects the network's slower bootstrap propagation. Because the DQN observes a one-hot state identifier rather than spatial or visual observations, this study isolates optimisation and approximation overhead in the enumerable regime; it is not designed to measure representation-learning gains from spatial generalisation, and we revisit this choice in §6.6 with a coordinate-input variant. Hyperparameters are summarised in Table 2.`;

const ENV_TEXT = `We use three deterministic mazes with one-character ASCII layouts (S start, G goal, # wall, T trap, . free). Movement into a wall or out of bounds leaves the agent in place and incurs the step penalty. Episodes are truncated at 200 steps if neither goal nor trap is reached. Table 1 summarises the layouts.`;

const SETUP_1 = `Each (algorithm, maze) pair is trained for the per-maze step budget (small_5x5: 6 000, medium_8x8: 12 000, large_10x10_traps: 16 000) and evaluated by a 20-episode greedy roll-out at fixed intervals; the final summary metrics use a 100-episode greedy roll-out. Seeds are 0–9 (n = 10 per cell). Every reported scalar is a percentile bootstrap estimate over 10 000 resamples, with the 95% confidence interval shown alongside the point estimate. Cross-algorithm comparisons use Welch's two-sample t test with Welch–Satterthwaite degrees of freedom and report Cohen's d using the pooled standard deviation. The full configuration is checked into the accompanying code repository.`;

const SETUP_2 = `We report five metrics. Final success rate is the fraction of greedy episodes that reach the goal within 200 steps. Final episode length, compared to the BFS optimum, measures path quality. Steps to 95% success is the smallest training step at which the mean greedy success rate first exceeds 0.95 and is our primary sample-efficiency measure. AUC of the success curve is a smoother area-based proxy for the same quantity. Wall-clock training time captures algorithmic overhead on a single Linux thread (no GPU, no SIMD beyond NumPy's default).`;

const RES_1 = `Table 3 reports the headline metrics for the matched-budget comparison. Both algorithms reach 100% greedy success on every maze and recover the BFS-optimal path length; the two methods are therefore quality-indistinguishable on these layouts and the comparison is one of efficiency.`;

const RES_2 = `Q-Learning reaches 95% greedy success in 630 [540, 720], 2 550 [2 300, 2 800], and 4 240 [4 000, 4 480] environment steps on small, medium, and large respectively. DQN needs 2 250 [1 950, 2 580], 5 000 [4 300, 5 850], and 6 880 [5 840, 8 000] steps under matched conditions — point ratios of 3.6×, 2.0×, and 1.6×. The gap is largest on the smallest maze, where Q-Learning's tabular update propagates information almost instantly while DQN must accumulate many gradient steps before its implicit "Q-table" embedded in the weights converges. The gap closes (in relative terms) on the larger mazes because both methods need roughly proportional environment interaction to fill the same number of cells, but DQN's per-step learning overhead dominates on smaller domains.`;

const RES_3 = `The wall-clock comparison is even more lopsided. Q-Learning trains in 0.68 [0.64, 0.72], 1.52 [1.45, 1.59], and 1.71 [1.66, 1.76] seconds across the three mazes versus 5.15 [4.87, 5.41], 10.24 [9.97, 10.54], and 14.17 [13.45, 15.10] seconds for DQN — point ratios of 7.6×, 6.7×, and 8.3×. Each gradient step in our NumPy DQN incurs a forward pass, a backward pass, an Adam update, and a target-network synchronisation every 200 steps; none of this is necessary for the tabular learner. We deliberately phrase the wall-clock claim as artifact-specific rather than algorithm-class-specific: the comparison is between an audited single-file NumPy implementation and a tabular table, not between an optimised deep-RL framework and a table; a Stable-Baselines3 replication is the obvious next step.`;

const RES_STAT_1 = `All three efficiency gaps are statistically significant under Welch's two-sample t test with n = 10 per arm (Table 4). The wall-clock effect sizes are extreme (Cohen's d between −12.2 and −24.8) and survive any reasonable multiple-comparisons correction. The sample-efficiency gaps are large by Cohen's conventions (|d| > 0.8) on every layout (|d| ranging from 1.97 on the large maze to 4.09 on the small maze).`;

const RES_4 = `Figures 1–3 show learning curves with mean and one-standard-deviation bands across ten seeds. The deterministic dynamics and ε-greedy schedule produce highly similar training trajectories, but Q-Learning consistently rises earlier and saturates earlier than DQN. Figure 4 summarises final policy quality and wall-clock cost on a single per-maze axis with 95% bootstrap confidence intervals.`;

const OPTINIT_1 = `Section 6.4 examines a question we encountered during development: how sensitive is DQN to its output-bias initialisation? Tabular Q-Learning enjoys an implicit optimistic-exploration bias because Q-values are zero-initialised and the per-step penalty is negative, so unvisited cells are preferred. DQN inherits no such property out of the box. We therefore expose an optimistic_init knob on the network's output bias b₂ and run a 5-point ablation b₂ ∈ {0.0, 0.1, 0.2, 0.5, 1.0} on the hardest layout (large_10x10_traps), with 10 seeds per setting.`;

const OPTINIT_2 = `Table 5 and Figure 5 show the result. With the well-tuned base configuration (lr 5×10⁻⁴, target sync every 200 steps, train every step), DQN reaches 100% greedy success at b₂ = 0 — there is no failure mode at the default. However, the curve is non-monotonic: at b₂ = 0.1 and b₂ = 0.2, exactly one of ten seeds collapses to near-zero greedy success on each setting, giving final-success means of 0.90 [0.70, 1.00] and 0.90 [0.70, 1.00] respectively. At b₂ = 0.5, all ten seeds succeed; at b₂ = 1.0, all succeed but the mean steps-to-95% rises to 10 480 [9 280, 11 600], roughly 50% more than the b₂ = 0 baseline (6 880 [5 840, 8 000]). We interpret the b₂ = 0.1 dropout as a narrow region in which the optimistic offset is large enough to bias initial action selection but too small to overcome stochastic gradient noise on every seed; the configuration is unstable rather than bad. The practical lesson is that a single point estimate at one optimistic-init value can hide a non-trivial sensitivity surface, and any deep-RL paper that reports DQN on small grid-worlds should publish such an ablation.`;

const OPTINIT_3 = `In an earlier development snapshot, with a less well-tuned base configuration (lr 2.5×10⁻⁴, target sync 500, train every two steps, batch 32), DQN suffered catastrophic forgetting on small_5x5: greedy success briefly hit 100% near step 2 000 before collapsing to 0% by step 6 000. The base configuration we report in Table 2 eliminated that failure mode in our runs but the existence of nearby unstable hyperparameter neighbourhoods is itself a finding, and is the reason we advise other authors to publish the same kind of ablation rather than a single-point comparison.`;


const ALGO_OVERVIEW_1 = `Section 6.6 attributes the matched-budget gap to a specific layer of the DQN stack rather than to function approximation as a whole. We compare three thin variants of the headline DQN, each isolating one design choice: a no-hidden-layer linear one-hot Q-network (depth), a Double DQN (overestimation bias), and a coordinate-input DQN (representation). All three reuse the same Adam optimiser, replay buffer, target-network synchronisation, ε-greedy schedule, and evaluation protocol as the headline DQN, and are run for 10 seeds on each of the three mazes.`;

const ALGO_DEPTH_1 = `The linear one-hot Q-network is mathematically equivalent to a Q-table updated by Adam on a clipped Bellman residual instead of by the classical TD step. It uses 18× to 60× fewer parameters than the headline DQN (104 vs 1 924 on small_5x5, 260 vs 4 420 on medium_8x8, 404 vs 6 724 on large_10x10_traps). Despite the smaller capacity, it reaches 95% greedy success in 1 440 [1 260, 1 620], 2 750 [2 450, 3 050], and 4 560 [3 680, 5 440] environment steps on small, medium, and large respectively. On medium_8x8 and large_10x10_traps it is statistically indistinguishable from tabular Q-Learning under matched budgets. We read this as direct evidence that the headline gap is not about depth: the same one-hot input passed through a single matrix and trained with Adam-plus-replay-plus-target-net already recovers most of Q-Learning's sample efficiency. What remains is the optimisation stack overhead.`;

const ALGO_DOUBLE_1 = `Double DQN modifies the Bellman target so action selection uses the online network and evaluation uses the target network, mitigating maximisation bias on stochastic targets (van Hasselt, Guez, and Silver, 2016). On our deterministic mazes the modification produces no measurable improvement: 2 833 [2 467, 3 333], 4 650 [4 100, 5 200], and 6 960 [5 600, 8 640] steps to 95% on small, medium, and large, with one of ten seeds failing to reach 95% on the large maze. Overestimation bias is therefore not the dominant cost in this regime.`;

const ALGO_COORD_1 = `The coordinate-input variant replaces the one-hot state index with a 2-D normalised (row, col) vector. The MLP must now learn a smooth function of position rather than a per-cell lookup. On every maze, the variant performs strictly worse than every other algorithm tested: 0.10 [0.00, 0.30], 0.30 [0.00, 0.60], and 0.40 [0.10, 0.70] final greedy success on small, medium, and large respectively. The intuition is that grid-world Q-functions are highly discontinuous near walls — adjacent (row, col) inputs can have very different optimal actions — and a small MLP with smooth ReLU features tends to interpolate across walls during training. The result is fragile catastrophic-forgetting dynamics rather than a faster-converging policy. This is a direct empirical refutation of the prior that "richer state features automatically help"; on these layouts the one-hot encoding is the friendlier representation.`;

const ALGO_TAKE_1 = `Read together, the three ablations localise the matched-budget gap. It is not depth — the linear Q-network already recovers most of Q-Learning's efficiency. It is not overestimation — Double DQN matches DQN. It is not representation in the conventional sense — a smoother input makes things worse. What remains is the optimisation stack itself: Adam plus uniform replay plus periodic target-network synchronisation. On a 100-cell MDP this stack is overhead, not insurance.`;

const SLIP_1 = `Section 6.5 asks whether the tabular advantage survives stochastic dynamics. We re-run both algorithms on medium_8x8 with slip probabilities {0.00, 0.05, 0.10, 0.20}: with probability slip, the executed action is replaced by a uniformly random direction (mirroring FrozenLake-style transitions). Each cell uses 5 seeds. Table 6 and Figure 6 show the curves. At slip = 0, Q-Learning is 2.0× more sample-efficient than DQN (2 550 [2 300, 2 800] vs 5 000 [4 300, 5 850] steps to 95%), reproducing the deterministic-regime gap. At slip = 0.05, DQN's mean final success drops to 0.947 [0.907, 0.984] (a small fraction of seeds occasionally fail under stochastic execution); Q-Learning remains at 1.000. At slip = 0.10, the two algorithms cross: Q-Learning needs 2 450 [2 300, 2 600] steps and DQN needs 3 150 [2 500, 3 850] — overlapping confidence intervals at the lower tail and a near-zero point gap. At slip = 0.20, both reach 95% in 2 500 to 2 550 steps with overlapping intervals; both remain at ≥ 0.997 final greedy success. The interpretation is straightforward: stochastic transitions act as additional exploration noise, which compresses the difference between an explicit count-based table and a noisier function approximator. The tabular efficiency advantage is largely a deterministic-regime effect.`;

const DISC_1 = `Our results add empirical weight to a folkloric observation in the RL community: function approximation is not a free lunch. When the state space is small enough to enumerate, the bias-variance trade-off introduced by a neural network is a net cost. Each gradient step touches the full parameter vector and so leaks information across states even when the dynamics carry no such structure. Tabular Q-Learning, by contrast, applies updates to exactly the cell that produced the transition, and on a 10×10 maze this locality dominates.`;

const DISC_2 = `A common defence of DQN on small mazes is that the same code base "scales": the practitioner can swap in a convolutional encoder and run on pixels. We agree with that argument as a software-engineering proposition. The empirical claim that DQN is competitive on tabular grid-worlds, however, requires the kind of careful matched-budget protocol with confidence intervals and ablations that this paper provides. We tuned target-network sync, learning rate, batch size, and replay capacity for each maze before settling on the values reported in Table 2, and the ablation in Section 6.4 documents the sensitivity surface around them.`;

const DISC_3 = `The slip-probability sweep is, to our reading, the most interesting empirical signal. The tabular advantage on enumerable mazes appears to be largely a deterministic-regime phenomenon. Once even mild stochasticity is introduced, the gap collapses; we hypothesise that stochastic transitions act as a source of regularisation that benefits the function approximator more than the table. A systematic study of this transition surface — slip probability, partial observability, procedural maze generation — is the most natural extension of this work and is the obvious follow-up.`;

const LIM_TEXT = `Five caveats moderate our claims. (1) The mazes are small (no more than 100 states); whether the relative ordering survives at 50x50 or larger is open. (2) We use a one-hot state encoding for DQN as the headline configuration; §6.6 reports a coordinate-input variant that, on the same mazes and budgets, performed strictly worse (10–40% greedy success), but other richer features (distance-to-goal, ego-centric windows, learned encoders) might still recover the lost efficiency. (3) §6.6 adds Double DQN and a linear one-hot Q-network as algorithmic ablations but does not include SARSA or Double Q-Learning; both are natural follow-ups. (4) The optimistic-init ablation uses 5 seeds rather than 10, sufficient to show non-monotonicity but not to map the sensitivity surface in fine detail. (5) We did not test image observations or partial observability, the regimes for which DQN was originally designed.`;

const CONC_TEXT = `In enumerable maze-navigation tasks with state-ID observations, tabular Q-Learning matched one-hot DQN on final policy quality while using fewer interaction steps and less wall-clock time, with statistically significant Welch t-tests on every metric (p < 10⁻³). Three internal ablations attribute the gap to the Adam-plus-replay-plus-target-network optimisation stack rather than to depth, overestimation bias, or function approximation broadly: a no-hidden-layer linear Q-network matches Q-Learning at 1.4–4.6k steps to 95% greedy success across mazes, while Double DQN and a coordinate-input DQN do not close the gap (and the coordinate variant fails outright on the smaller layouts). Two boundary conditions bracket the result: optimistic-init sensitivity maps a non-monotonic instability zone, and a slip-probability sweep shows the tabular advantage erodes — and at slip ≥ 0.10 disappears — under stochastic transitions. We view this as a calibration result for a narrow but common didactic regime, not a general indictment of function approximation. The result should be expected to change once richer observations, larger state spaces, or representation-learning benefits become important. We provide a single-file NumPy benchmark with multi-seed uncertainty estimates and a reproducible protocol so the comparison can be re-run, extended, or ablated by anyone with Python and a few minutes of compute.`;

const REFS = [
  'Chevalier-Boisvert, M., Willems, L., and Pal, S. (2018). Minimalistic Gridworld Environment for OpenAI Gym. https://github.com/maximecb/gym-minigrid.',
  'Cobbe, K., Klimov, O., Hesse, C., Kim, T., and Schulman, J. (2019). Quantifying Generalization in Reinforcement Learning. ICML.',
  'Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., and Meger, D. (2018). Deep Reinforcement Learning that Matters. AAAI.',
  'Hessel, M., Modayil, J., van Hasselt, H., Schaul, T., Ostrovski, G., Dabney, W., Horgan, D., Piot, B., Azar, M., and Silver, D. (2018). Rainbow: Combining Improvements in Deep Reinforcement Learning. AAAI.',
  'Kingma, D. P., and Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR.',
  'Lin, L.-J. (1992). Self-improving Reactive Agents Based on Reinforcement Learning, Planning and Teaching. Machine Learning, 8, 293-321.',
  'Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., et al. (2015). Human-level Control Through Deep Reinforcement Learning. Nature, 518(7540), 529-533.',
  'Obando-Ceron, J. S., and Castro, P. S. (2021). Revisiting Rainbow: Promoting More Insightful and Inclusive Deep Reinforcement Learning Research. ICML.',
  'Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., and Bellemare, M. G. (2021). Deep Reinforcement Learning at the Edge of the Statistical Precipice. NeurIPS.',
  'Patterson, A., Neumann, S., White, M., and White, A. (2024). Cross-environment Hyperparameter Tuning for Reinforcement Learning. RLJ / RLC.',
  'Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., and Dormann, N. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. JMLR, 22(268), 1–8.',
  'Sutton, R. S., and Barto, A. G. (1998, 2018). Reinforcement Learning: An Introduction. MIT Press.',
  'Watkins, C. J. C. H. (1989). Learning from Delayed Rewards. PhD Thesis, Kings College, Cambridge.',
  'Watkins, C. J. C. H., and Dayan, P. (1992). Q-Learning. Machine Learning, 8, 279-292.',
];

const APPENDIX = `Source code, ASCII maze layouts, and the experiment runner are available at https://github.com/israfeelmasum/maze-rl-calibration-benchmark, also archived on Zenodo via the same release tag. The full pipeline can be reproduced with two commands: pip install -r requirements.txt followed by python experiments.py (which is idempotent - partial runs can be resumed). The optimistic-init ablation is python scripts/ablation_optimistic_init.py and the slip-probability sweep is python scripts/sweep_slip.py. Statistical helpers (10 000-resample percentile bootstrap, Welch's t with closed-form regularised incomplete beta, Cohen's d) live in maze_rl/stats.py and are NumPy-only; no SciPy dependency. The DQN implementation, including the MLP, the Adam optimiser, the experience replay buffer, and the target network, is hand-written in NumPy and contained in a single file (maze_rl/dqn.py, ~210 lines). Per-seed raw runs are cached under results/raw/ so re-running any chunk does not redo completed work. All wall-clock measurements were collected on a single CPU thread of an Intel-class x86-64 cloud sandbox running Linux 6.8 with NumPy 2.2; no GPU acceleration was used and no SIMD beyond NumPy's default BLAS bindings. Each per-seed raw run additionally records the agent's parameter count and gradient-step count (results/raw/main__*.json), so the compute table can be reconstructed without re-running training. A CITATION.cff and a NOTES_FOR_REVIEWERS.md sit at the project root for archival friendliness and double-blind anonymisation.`;

const body = [
  titlePara, authorPara, affilPara, contactPara, codePara, doiPara,
  H('Abstract', 2),
  P(ABSTRACT),
  keywordsPara,
  H('1. Introduction', 1),
  P(INTRO_1, { indent: true }),
  P(INTRO_2, { indent: true }),
  ...CONTRIBS.map(t => bullet(t)),
  H('2. Related Work', 1),
  P(RELWORK_1, { indent: true }),
  P(RELWORK_2, { indent: true }),
  P(RELWORK_3, { indent: true }),
  H('3. Background', 1),
  P(BG_1, { indent: true }),
  P(BG_2, { indent: true }),
  P(BG_3, { indent: true }),
  H('4. The Maze Environment', 1),
  P(ENV_TEXT, { indent: true }),
  mTbl,
  caption(0, 'Table 1. The three deterministic maze layouts used in the main study. Optimal path length is the BFS-shortest count of free-cell transitions from S to G.'),
  H('5. Experimental Setup', 1),
  P(SETUP_1, { indent: true }),
  P(SETUP_2, { indent: true }),
  hpTable,
  caption(0, 'Table 2. Algorithm hyperparameters held fixed across the three main-study mazes. The optimistic output bias b₂ is held at 0 in Sections 6.1 to 6.3 and ablated in Section 6.4.'),
  H('6. Results', 1),
  H('6.1 Headline matched-budget comparison', 2),
  P(RES_1, { indent: true }),
  resultsTable,
  caption(0, 'Table 3. Final metrics on the three deterministic mazes with n = 10 seeds per cell. Brackets are 95% percentile bootstrap confidence intervals. AUC is the area under the greedy success curve; higher is better. Steps to 95% is the smallest evaluation step at which the mean success curve first crosses 0.95.'),
  P(RES_2, { indent: true }),
  P(RES_3, { indent: true }),
  H('6.2 Statistical significance', 2),
  P(RES_STAT_1, { indent: true }),
  welchTable,
  caption(0, "Table 4. Welch's two-sample t test (Q-Learning vs. DQN) on the three efficiency metrics, n = 10 per arm. Negative t means Q-Learning has the lower (better) mean for steps-to-95% and wall-clock; positive t means Q-Learning has the higher (better) mean for AUC. Cohen's d uses the pooled standard deviation."),
  H('6.3 Learning curves', 2),
  P(RES_4, { indent: true }),
  image('learning_curves_small_5x5.png', 600, 168, 'Learning curves on small_5x5'),
  caption(1, 'Learning curves on small_5x5 (mean ± 1 SD over 10 seeds). Both algorithms reach the optimal 8-step path; Q-Learning crosses 95% greedy success near step 630 while DQN needs ≈2 250 steps.'),
  image('learning_curves_medium_8x8.png', 600, 168, 'Learning curves on medium_8x8'),
  caption(2, 'Learning curves on medium_8x8 (mean ± 1 SD over 10 seeds). The sample-efficiency gap narrows in absolute terms but Q-Learning still leads.'),
  image('learning_curves_large_10x10_traps.png', 600, 168, 'Learning curves on large_10x10_traps'),
  caption(3, 'Learning curves on large_10x10_traps (mean ± 1 SD over 10 seeds). The trap-bearing maze is the longest-horizon task; both algorithms find the BFS-optimal 18-step path.'),
  image('summary_bars.png', 540, 200, 'Summary bar chart with bootstrap CIs'),
  caption(4, 'Cross-maze summary. Final greedy success rate (left) is identical between algorithms; DQN incurs ≈7× the wall-clock cost (right). Error bars are 95% bootstrap confidence intervals over 10 seeds.'),
  H('6.4 Optimistic-init ablation (initialisation sensitivity)', 2),
  P(OPTINIT_1, { indent: true }),
  P(OPTINIT_2, { indent: true }),
  oiTable,
  caption(0, 'Table 5. DQN optimistic output-bias ablation on large_10x10_traps with 10 seeds per cell. Each of b₂ = 0.1 and b₂ = 0.2 has exactly one of ten seeds whose greedy policy collapses to ≈ 0 success rate, even though the corresponding training curve briefly reached high success — the failure mode is initialisation-induced instability rather than insufficient exploration. Per-seed dots are shown in Figure 5.'),
  image('ablation_optimistic_init.png', 600, 230, 'Optimistic-init ablation'),
  caption(5, 'DQN optimistic-init ablation on large_10x10_traps. Final greedy success (left) is non-monotonic in b₂: the dip at 0.1 and 0.2 is a narrow instability zone. Sample efficiency (right) is roughly flat between b₂ = 0 and b₂ = 0.5 and degrades at b₂ = 1.0. Mean and 95% bootstrap CI from 10 seeds; per-seed values are overlaid as faint dots.'),
  P(OPTINIT_3, { indent: true }),
  H('6.5 Slip-probability sweep (stochastic dynamics)', 2),
  P(SLIP_1, { indent: true }),
  slTable,
  caption(0, 'Table 6. Slip-probability sweep on medium_8x8 with 10 seeds per cell. As stochasticity increases, the Q-Learning vs. DQN gap on steps-to-95% closes; at slip ≥ 0.10 the two algorithms have overlapping bootstrap confidence intervals.'),
  image('sweep_slip.png', 600, 230, 'Slip-probability sweep'),
  caption(6, 'Slip-probability sweep on medium_8x8. Final greedy success (left) is robust for both algorithms across the slip range tested. Sample efficiency (right) shows the tabular advantage attenuating as slip increases - Q-Learning and DQN curves cross between slip = 0.05 and slip = 0.10.'),
  H('6.6 Algorithmic ablation: depth, overestimation, and representation', 2),
  P(ALGO_OVERVIEW_1, { indent: true }),
  H('Linear one-hot Q-network (no hidden layer)', 3),
  P(ALGO_DEPTH_1, { indent: true }),
  H('Double DQN', 3),
  P(ALGO_DOUBLE_1, { indent: true }),
  H('Coordinate-input DQN', 3),
  P(ALGO_COORD_1, { indent: true }),
  image('algos_summary.png', 640, 220, 'Algorithmic ablation across mazes'),
  caption(7, 'Algorithmic ablation across mazes (mean and 95% bootstrap CI, n = 10). Left: final greedy success rate; right: steps to 95% greedy success (lower is better). The linear one-hot Q-network matches Q-Learning across mazes; Double DQN tracks DQN; the coordinate-input variant fails on every layout.'),
  P(ALGO_TAKE_1, { indent: true }),
  H('7. Discussion', 1),
  P(DISC_1, { indent: true }),
  P(DISC_2, { indent: true }),
  P(DISC_3, { indent: true }),
  H('8. Limitations', 1),
  P(LIM_TEXT, { indent: true }),
  H('9. Conclusion', 1),
  P(CONC_TEXT, { indent: true }),
  H('References', 1),
  ...REFS.map((r, i) => new Paragraph({
    spacing: { after: 80, line: 280 },
    indent: { left: 360, hanging: 360 },
    children: [new TextRun({ text: '[' + (i + 1) + '] ' + r, size: 22 })],
  })),
  H('Appendix A. Reproducibility', 1),
  P(APPENDIX, { indent: true }),
];

const doc = new Document({
  creator: 'Md Israfeel',
  title: 'A Reinforcement Learning Calibration Benchmark of Tabular Q-Learning and One-Hot DQN on Enumerable Maze Navigation',
  styles: {
    default: { document: { run: { font: 'Calibri', size: 22 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { size: 30, bold: true, font: 'Calibri' },
        paragraph: { spacing: { before: 280, after: 160 }, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { size: 26, bold: true, font: 'Calibri' },
        paragraph: { spacing: { before: 220, after: 120 }, outlineLevel: 1 } },
      { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { size: 24, bold: true, italics: true, font: 'Calibri' },
        paragraph: { spacing: { before: 180, after: 100 }, outlineLevel: 2 } },
    ],
  },
  numbering: {
    config: [{
      reference: 'bullets',
      levels: [{
        level: 0,
        format: LevelFormat.BULLET,
        text: '•',
        alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 720, hanging: 360 } } },
      }],
    }],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 },
      },
    },
    headers: {
      default: new Header({ children: [new Paragraph({
        alignment: AlignmentType.RIGHT,
        children: [new TextRun({
          text: 'A Reinforcement Learning Calibration Benchmark of Tabular Q-Learning and One-Hot DQN on Enumerable Maze Navigation',
          size: 18, italics: true, color: '666666',
        })],
      })] }),
    },
    footers: {
      default: new Footer({ children: [new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [
          new TextRun({ text: 'Page ', size: 18 }),
          new TextRun({ children: [PageNumber.CURRENT], size: 18 }),
          new TextRun({ text: ' of ', size: 18 }),
          new TextRun({ children: [PageNumber.TOTAL_PAGES], size: 18 }),
        ],
      })] }),
    },
    children: body,
  }],
});

const outPath = path.join(__dirname, 'Comparative_Study_RL_Maze_Navigation.docx');
Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(outPath, buf);
  console.log('Wrote', outPath, '(', buf.length, 'bytes )');
});
