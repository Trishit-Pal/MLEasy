---
name: MLEasy
description: Crisp, flat, high-contrast interactive teaching instrument for machine learning, probability, and statistics.
colors:
  paper-white: "#ffffff"
  paper-tint: "#f5f6f8"
  paper-well: "#e9ecf1"
  ink-primary: "#14181f"
  ink-muted: "#47505e"
  rule-border: "#cfd5de"
  cobalt-accent: "#0b5cad"
  cobalt-wash: "#e3effb"
  emerald-good: "#0a6b4f"
  emerald-wash: "#dff3ec"
  rust-warn: "#a33a00"
  rust-wash: "#fbe9df"
  series-blue: "#0072b2"
  series-vermilion: "#d55e00"
  series-green: "#009e73"
  series-mauve: "#cc79a7"
  series-ochre: "#b07c00"
  series-slate: "#555e6b"
  scrim: "rgba(0, 0, 0, 0.55)"
typography:
  display:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
    fontSize: "2rem"
    fontWeight: 700
    lineHeight: 1.25
  headline:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
    fontSize: "1.45rem"
    fontWeight: 700
    lineHeight: 1.25
  title:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
    fontSize: "1.15rem"
    fontWeight: 700
    lineHeight: 1.25
  body:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
    fontSize: "1.0625rem"
    fontWeight: 400
    lineHeight: 1.65
  label:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
    fontSize: "0.85rem"
    fontWeight: 600
    lineHeight: 1.35
  mono:
    fontFamily: "ui-monospace, 'Cascadia Code', 'SF Mono', Consolas, 'Liberation Mono', monospace"
    fontSize: "0.9rem"
    fontWeight: 400
    lineHeight: 1.55
  math:
    fontFamily: "KaTeX_Main, 'Times New Roman', serif"
    fontSize: "1.0625rem"
    fontWeight: 400
    lineHeight: 1.35
rounded:
  sm: "0.25rem"
  md: "0.375rem"
  lg: "0.5rem"
  pill: "1rem"
spacing:
  xs: "0.25rem"
  sm: "0.5rem"
  md: "0.75rem"
  lg: "1rem"
  xl: "1.5rem"
  section: "2.75rem"
components:
  button-default:
    backgroundColor: "{colors.paper-tint}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.md}"
    padding: "0.35rem 0.75rem"
  button-default-hover:
    backgroundColor: "{colors.paper-well}"
    textColor: "{colors.ink-primary}"
  button-toggle-active:
    backgroundColor: "{colors.cobalt-wash}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.md}"
    padding: "0.35rem 0.75rem"
  card-surface:
    backgroundColor: "{colors.paper-tint}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.lg}"
    padding: "0.75rem 1rem"
  playground-frame:
    backgroundColor: "{colors.paper-white}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.lg}"
    padding: "0.9rem 1rem 1rem"
  metric-tile:
    backgroundColor: "{colors.paper-tint}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.md}"
    padding: "0.5rem 0.7rem"
  readout-bar:
    backgroundColor: "{colors.paper-tint}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.md}"
    padding: "0.45rem 0.7rem"
  chip-depth:
    backgroundColor: "{colors.paper-well}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.pill}"
    padding: "0 0.55rem"
---

# Design System: MLEasy

## Overview

**Creative North Star: "The Classroom Lab Notebook"**

MLEasy treats every lesson page as a clean, glare-free lab notebook designed to be equally legible from the back row of a lecture room at `1024x768` and on a phone held offline on a commute. Surfaces rely on disciplined tonal paper steps and crisp hairline borders rather than decorative shadows or gradients, keeping mathematical formulas, plotted data, and live numeric readouts as the visual centerpiece.

Color carries strict semantic work: one cobalt accent identifies interactive affordances, green and rust-orange signal correctness and warnings, and the Okabe-Ito six-color ink set distinguishes plotted curves and categories—always reinforced by dash patterns or marker shapes so meaning survives monochrome projection and color-vision differences.

**Key Characteristics:**
- Completely flat elevation model using tonal paper fills and `1px`–`2px` borders (`box-shadow` is absent across the system).
- System UI sans-serif and system monospace typography for zero-latency, zero-network offline rendering.
- Built-in light mode, dark mode (`[data-theme="dark"]`), and `137.5%` Classroom Mode (`[data-classroom="on"]`) with `1.6x` graph stroke scaling.
- Reserved plot heights and aspect-ratio containers so interactive widgets hydrate without shifting surrounding prose.

## Colors

The palette pairs high-contrast neutral ink and paper tones with a single interactive cobalt accent and the color-blind-safe Okabe-Ito chart series.

### Primary
- **Cobalt Accent** (`cobalt-accent`): Interactive links, active navigation borders, slider thumbs, checkboxes, focus outlines (`3px`), and the `Easy` half of the header wordmark.
- **Cobalt Wash** (`cobalt-wash`): Active state fill for pressed header toggles, current sidebar topic highlights, active comparison filter pills, callout boxes, and default info banners.

### Secondary
- **Emerald Good** (`emerald-good`) / **Emerald Wash** (`emerald-wash`): Correct quiz answers, true-prediction confusion matrix cells, and the left rule of `.in-words` math explanations (using `series-green`).
- **Rust Warn** (`rust-warn`) / **Rust Wash** (`rust-wash`): Incorrect quiz answers, warning playground banners, storage-unavailable notices, CSV error banners, and active cross-validation fold buttons.

### Tertiary
- **Okabe-Ito Series Ink** (`series-blue`, `series-vermilion`, `series-green`, `series-mauve`, `series-ochre`, `series-slate`): Reserved exclusively for plotted lines, paths, bars, arrows, and data points. Paired dark-mode equivalents (`#56b4e9`, `#ff9a4d`, `#3ed6a8`, `#eba6cd`, `#f0c24b`, `#c8ced8`) maintain high contrast on `#12151a` paper.

### Neutral
- **Paper White** (`paper-white`, dark `#12151a`): Primary page canvas, playground frame interior, and quiz option buttons.
- **Paper Tint** (`paper-tint`, dark `#1b2028`): Cards, table headers, code-block headers, metric tiles, readout bars, and default buttons.
- **Paper Well** (`paper-well`, dark `#262c37`): Button hover fills, inline code pills, slider value badges, and checklist depth chips.
- **Ink Primary** (`ink-primary`, dark `#eceef2`) & **Ink Muted** (`ink-muted`, dark `#b3bac6`): Body copy, axis labels, tick marks, captions, and secondary metadata.
- **Rule Border** (`rule-border`, dark `#3a4250`): Structural `1px`–`2px` dividers, frame outlines, and table cell borders.

### Named Rules
**The Redundant Signal Rule.** Never encode meaning in graph color alone; every `series-*` line uses a distinct `stroke-dasharray` (`9 5`, `2 5`, `12 4 2 4`, `16 6`, `5 3`), and every class uses a distinct marker shape (`circle`, `diamond`, `square`, `triangle`, `triangle-down`, `star`, `cross`).

**The Semantic Restraint Rule.** Keep `cobalt-accent` strictly for navigation, controls, and focus indicators; reserve `emerald-*` and `rust-*` for validation feedback so learners read status at a glance.

## Typography

**Display Font:** System UI sans-serif stack (zero external webfont requests)
**Body Font:** System UI sans-serif stack
**Label/Mono Font:** System monospace stack (`ui-monospace`, `Cascadia Code`, `SF Mono`, Consolas, `Liberation Mono`)

**Character:** Utilitarian, fast, and mathematically crisp. Prose flows comfortably at `1.65` line height inside a `54rem` reading column, while numeric readouts, slider values, and code blocks switch to monospace for exact digit alignment.

### Hierarchy
- **Display** (`700`, `2rem`, `1.25` line-height, `1.65rem` below `56rem`): Page `h1` title.
- **Headline** (`700`, `1.45rem`, `1.25` line-height): Major lesson `h2` sections, separated by a `1px` top border and `2.75rem` top margin.
- **Title** (`700`, `1.15rem`, `1.25` line-height): Math step `h3` headings and playground card headers (`1.05rem`).
- **Body** (`400`, `1.0625rem`, `1.65` line-height): Lesson prose, `.one-line` intro (`1.2rem` muted), lists, and quiz explanations (`0.95rem`).
- **Label** (`600`–`700`, `0.85rem`–`0.9rem`, `1.35` line-height): Buttons, slider names, metric tile titles, and uppercase sidebar/checklist subheadings (`0.06em` letter-spacing).
- **Mono** (`400`–`600`, `0.875rem`–`1.35rem` in metric tiles): `.playground-readout`, `.slider-value`, `.metric-value`, `code`, and table numbers.

### Named Rules
**The Zero-Network Font Rule.** Never import remote fonts (`@font-face` or CDN links); rely solely on system UI and local npm-bundled KaTeX fonts so offline rendering is instant and identical.

## Layout

The application uses a two-region CSS Grid shell (`.shell`) with a sticky `17rem` left sidebar (`nav`) and a fluid main reading column (`minmax(0, 1fr)`) capped at `--content-width` (`54rem`) with `1.5rem` horizontal padding (`1rem` on phones).

- **Responsive Breakpoints:**
  - `<= 56rem` (phones and narrow tablets): `.shell` collapses to a single column (`main` above `nav`), displays `.toc-mobile`, shows `.nav-jump` in the sticky header, and reduces `h1` to `1.65rem`.
  - `<= 40rem` (small phones): Glossary `.term-tip` docks as a fixed bottom bar (`0.75rem` inset) so definitions never clip off-screen.
  - `<= 34rem` (compact controls): `.playback` stacks transport buttons above the range scrubber.
- **Classroom Mode (`[data-classroom="on"]`):** Scales root `font-size` to `137.5%`, sets `--stroke-scale: 1.6`, moves the sidebar to the bottom so the lesson occupies full projector width, and exposes `.toc-mobile` and `.nav-jump`.
- **Overflow Containment:** Wide tables wrap in `.table-scroll` (`overflow-x: auto`), KaTeX `.katex-display` blocks scroll within their own box, and `code` uses `overflow-wrap: anywhere`.

### Named Rules
**The Reserved-Frame Rule.** Every `.plot2d-box` locks an explicit `aspect-ratio` (`8 / 5` default, `16 / 6` medium, `16 / 5` small, `1 / 1` square) with `min-height` (`9rem`–`15rem`) and `max-height` (`60vh`) so lazy-hydrated React islands never cause layout shift.

## Elevation & Depth

MLEasy uses **zero drop shadows** (`box-shadow` is never applied). Depth and grouping are communicated strictly through tonal surface shifts (`paper-white` -> `paper-tint` -> `paper-well`), structural borders (`1px` standard on `.read-first`, `.in-words`, `.checklist-note`, summary cards, and tiles; `2px` on `.playground` frames and active fold buttons), and modal backdrop `--scrim`. Sticky headers (`.site-header` at `z-index: 20`) and popovers (`.term-tip` at `z-index: 30`, `.offline-status--news` at `z-index: 25`) separate from scrolling content with a crisp `1px solid` border.

### Named Rules
**The Flat-By-Default Rule.** Never add `box-shadow`, blur backdrops, or gradients to cards, buttons, or plots; separate layers using surface contrast and `1px`–`2px` borders alone.

## Shapes

Corners follow a restrained, technical radius scale:
- **Subtle (`0.25rem` / `sm`):** Inline `code`, sidebar links, and `.slider-value` chips.
- **Control (`0.375rem` / `md`):** Buttons, selects, readout bars, `.metric-tile`, `.csv-upload`, and `.playground-message` banners.
- **Container (`0.5rem` / `lg`):** `.playground` frames, `.section-card`, `.summary-card`, `.code-block`, `.quiz > li`, and `.tree-diagram`.
- **Pill (`1rem` / `pill`):** `.soon small` badges, `.checklist-row .depth` chips, and `.compare-filter a` pills.

## Components

### Buttons
- **Shape:** `0.375rem` radius, `1px solid` `rule-border`.
- **Default:** `paper-tint` background, `0.35rem 0.75rem` padding, `ink-primary` text.
- **Hover / Focus:** Background shifts to `paper-well` on hover; `:focus-visible` draws a `3px solid` `cobalt-accent` outline with `2px` offset.
- **Pressed / Toggle Active (`[aria-pressed="true"]`):** `cobalt-wash` fill with `cobalt-accent` border (or `rust-wash` with `2px` `series-vermilion` border for active `.fold-strip` buttons).

### Cards / Containers (`.playground`, `.section-card`, `.summary-card section`, `.metric-tile`)
- **Corner Style:** `0.5rem` (`0.375rem` for `.metric-tile`).
- **Background:** `paper-white` for `.playground` outer frame; `paper-tint` for summary cards, section cards, and metric tiles.
- **Border:** `2px solid` `rule-border` for `.playground`; `1px solid` `rule-border` for cards and tiles.
- **Internal Padding:** `0.9rem 1rem 1rem` on `.playground`, `0.5rem 0.7rem` on `.metric-tile`.

### Inputs / Fields (`.slider`, `select`, `input[type="checkbox"]`)
- **Style:** Range sliders (`height: 1.5rem`, `accent-color: cobalt-accent`) pair a bold `.slider-name`, a monospace `.slider-value` badge (`paper-well`), and a muted `(default ...)` hint. Checkboxes are `1.4rem × 1.4rem` on `/checklist/` (`1.1rem` inside playgrounds) with `accent-color: cobalt-accent`.
- **Focus:** Targeted sliders (`:target`) show a `3px solid` `series-vermilion` ring (`4px` offset) when jumped to from a lesson's settings table.

### Navigation (`.site-header`, `.sidebar`)
- **Style:** Sticky single-row wrapping header (`border-bottom: 1px solid`) with bold wordmark (`1.2rem`), horizontal utility links (`Glossary`, `Compare`, `Checklist`), and right-aligned `Classroom mode` / `Dark theme` toggles. Collapsible `<details>` sections in the `17rem` left sidebar highlight the active page with `cobalt-wash` and `font-weight: 600`.

### Metric Tile & Readout Bar (Signature Teaching Primitives)
- `.metric-tile` stacks a `0.9rem` bold label, a `1.35rem` monospace `font-weight: 600` value (`not defined` when undefined), and a `0.8rem` muted one-line meaning.
- `.playground-readout` presents live status lines (`role="status"`) on `paper-tint` in `0.9rem` monospace with `overflow-wrap: anywhere`.

## Do's and Don'ts

### Do:
- **Do** use CSS custom properties (`--bg`, `--surface`, `--surface-strong`, `--text`, `--muted`, `--border`, `--accent`, `--s0`..`--s5`) so light, dark, and classroom modes work automatically.
- **Do** wrap wide tables in `.table-scroll` and use `.metric-tiles` / `.playground-controls` auto-fit grids so `390px` phones and `1024x768` classroom views never scroll horizontally.
- **Do** pair every plotted series with a distinct dash pattern or marker shape, and show `"not defined"` via `shortOrNotDefined` whenever a calculation is undefined.

### Don't:
- **Don't** introduce drop shadows, glass blur, decorative gradients, or external webfont imports.
- **Don't** print `NaN`, `Infinity`, `undefined`, or e-notation in any readout, SVG label, or table cell.
- **Don't** omit reserved heights/aspect ratios on graph containers or shrink touch targets (`checkbox`, stepper buttons, sliders) below comfortable tap sizes.
