/** Builds a stable DOM id from a playground's visible heading. */
export function playgroundAnchorId(title: string): string {
  const slug = title
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return `pg-${slug || 'graph'}`;
}

export type ParsedPlaygroundHash = {
  anchorId: string;
  params: URLSearchParams;
};

export const MAX_HASH_LENGTH = 2048;
export const MAX_HASH_PARAMS = 32;
export const MAX_PARAM_VALUE_LENGTH = 64;

/** Parses "#pg-some-slug" or "#pg-some-slug?g0=1&r0=0.5", returning null for unrelated or oversized hashes. */
export function parsePlaygroundHash(hash: string): ParsedPlaygroundHash | null {
  if (hash.length > MAX_HASH_LENGTH) return null;
  const raw = hash.startsWith('#') ? hash.slice(1) : hash;
  if (!raw.startsWith('pg-')) return null;
  const qIndex = raw.indexOf('?');
  const anchorId = qIndex === -1 ? raw : raw.slice(0, qIndex);
  if (!/^pg-[a-z0-9-]+$/.test(anchorId)) return null;
  const query = qIndex === -1 ? '' : raw.slice(qIndex + 1);
  const rawParams = new URLSearchParams(query);
  const params = new URLSearchParams();
  let count = 0;
  for (const [key, value] of rawParams.entries()) {
    if (count >= MAX_HASH_PARAMS) break;
    if (key.length > 64 || value.length > MAX_PARAM_VALUE_LENGTH) continue;
    params.set(key, value);
    count += 1;
  }
  return { anchorId, params };
}

export function formatPlaygroundHash(anchorId: string, params: URLSearchParams): string {
  const query = params.toString();
  return query ? `#${anchorId}?${query}` : `#${anchorId}`;
}

function controlGroupsOf(root: HTMLElement): HTMLElement[] {
  return [...root.querySelectorAll<HTMLElement>('[role="group"]')].filter(
    (el) =>
      !el.classList.contains('playback') &&
      !el.classList.contains('playground-experiments') &&
      !el.closest('.plot2d') &&
      el.querySelector('button[aria-pressed]'),
  );
}

function selectsOf(root: HTMLElement): HTMLSelectElement[] {
  return [...root.querySelectorAll<HTMLSelectElement>('select')].filter((el) => !el.closest('.csv-upload'));
}

function rangesOf(root: HTMLElement): HTMLInputElement[] {
  return [...root.querySelectorAll<HTMLInputElement>('input[type="range"]')];
}

function checkboxesOf(root: HTMLElement): HTMLInputElement[] {
  return [...root.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].filter((el) => !el.closest('.csv-upload'));
}

function radioGroupsOf(root: HTMLElement): { name: string; radios: HTMLInputElement[] }[] {
  const radios = [...root.querySelectorAll<HTMLInputElement>('input[type="radio"]')];
  const groups: { name: string; radios: HTMLInputElement[] }[] = [];
  const byName = new Map<string, HTMLInputElement[]>();

  radios.forEach((radio, idx) => {
    const key = radio.name || `__unnamed_${idx}`;
    let list = byName.get(key);
    if (!list) {
      list = [];
      byName.set(key, list);
      groups.push({ name: radio.name, radios: list });
    }
    list.push(radio);
  });
  return groups;
}

/** Captures the active toggle buttons, dropdowns, sliders, checkboxes and radios inside a playground. */
export function capturePlaygroundControls(root: HTMLElement): URLSearchParams {
  const params = new URLSearchParams();

  controlGroupsOf(root).forEach((group, gIndex) => {
    const buttons = [...group.querySelectorAll<HTMLButtonElement>('button[aria-pressed]')];
    const pressedIndexes = buttons.flatMap((btn, idx) => (btn.getAttribute('aria-pressed') === 'true' ? [idx] : []));
    if (pressedIndexes.length > 0) {
      params.set(`g${gIndex}`, pressedIndexes.join(','));
    } else if (buttons.length === 1) {
      params.set(`g${gIndex}`, 'none');
    }
  });

  selectsOf(root).forEach((select, sIndex) => {
    params.set(`s${sIndex}`, select.value);
  });

  rangesOf(root).forEach((range, rIndex) => {
    const key = range.id ? `r_${range.id}` : `r${rIndex}`;
    params.set(key, range.value);
  });

  checkboxesOf(root).forEach((box, cIndex) => {
    params.set(`c${cIndex}`, box.checked ? '1' : '0');
  });

  radioGroupsOf(root).forEach((group, groupIndex) => {
    const checked = group.radios.find((r) => r.checked);
    if (checked) {
      params.set(`rad${groupIndex}`, checked.value);
    }
  });

  return params;
}

function setNativeValue(element: HTMLInputElement | HTMLSelectElement, value: string): void {
  const proto = element instanceof HTMLSelectElement ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
  const descriptor = Object.getOwnPropertyDescriptor(proto, 'value');
  if (descriptor?.set) descriptor.set.call(element, value);
  else element.value = value;
}

function applyControlGroupAt(group: HTMLElement, raw: string | null): void {
  if (raw === null) return;
  const buttons = [...group.querySelectorAll<HTMLButtonElement>('button[aria-pressed]')];
  if (raw === 'none') {
    if (buttons.length === 1) {
      const btn = buttons[0];
      if (btn && !btn.disabled && btn.getAttribute('aria-pressed') === 'true') {
        btn.click();
      }
    }
    return;
  }
  const wanted = new Set(
    raw
      .split(',')
      .map((s) => Number(s))
      .filter((n) => Number.isInteger(n) && n >= 0),
  );
  for (const idx of wanted) {
    const target = buttons[idx];
    if (target && !target.disabled && target.getAttribute('aria-pressed') !== 'true') {
      target.click();
    }
  }
}

function applySelectAt(select: HTMLSelectElement, raw: string | null): void {
  if (raw === null || select.disabled || select.value === raw) return;
  const exists = [...select.options].some((opt) => opt.value === raw);
  if (!exists) return;
  setNativeValue(select, raw);
  select.dispatchEvent(new Event('change', { bubbles: true }));
}

function applyRadios(root: HTMLElement, params: URLSearchParams): void {
  radioGroupsOf(root).forEach((group, groupIndex) => {
    const raw = params.get(`rad${groupIndex}`) ?? (group.name ? params.get(`rad_${group.name}`) : null);
    if (raw === null) return;
    const match = group.radios.find((r) => !r.disabled && r.value === raw);
    if (match && !match.checked) {
      match.click();
    }
  });
}

function applyRanges(root: HTMLElement, params: URLSearchParams): void {
  rangesOf(root).forEach((range, rIndex) => {
    const key = range.id ? `r_${range.id}` : `r${rIndex}`;
    const raw = params.get(key);
    if (raw === null || range.disabled) return;
    const numeric = Number(raw);
    if (!Number.isFinite(numeric)) return;
    const clamped = Math.min(Number(range.max), Math.max(Number(range.min), numeric));
    const next = String(clamped);
    if (range.value === next) return;
    setNativeValue(range, next);
    range.dispatchEvent(new Event('input', { bubbles: true }));
    range.dispatchEvent(new Event('change', { bubbles: true }));
  });
}

function applyCheckboxes(root: HTMLElement, params: URLSearchParams): void {
  checkboxesOf(root).forEach((box, cIndex) => {
    const raw = params.get(`c${cIndex}`);
    if ((raw === '0' || raw === '1') && !box.disabled && box.checked !== (raw === '1')) {
      box.click();
    }
  });
}

/**
 * Replays a parsed playground hash onto the controls inside `root` across three stages:
 * - Stage 0 (sync): top-level mode switches (`g0`, `s0`, `rad*`) so conditional views mount first.
 * - Stage 1 (`0ms`): all toggle groups, dropdowns, sliders, checkboxes and radios.
 * - Stage 2 (`20ms`): re-applies sliders and toggle groups after primary slider commits update dependent `max` bounds or fold strips.
 */
export function applyPlaygroundControls(root: HTMLElement, params: URLSearchParams): () => void {
  const initialGroups = controlGroupsOf(root);
  if (initialGroups[0]) applyControlGroupAt(initialGroups[0], params.get('g0'));

  const initialSelects = selectsOf(root);
  if (initialSelects[0]) applySelectAt(initialSelects[0], params.get('s0'));

  applyRadios(root, params);

  let timer2: number | null = null;
  const timer1 = window.setTimeout(() => {
    controlGroupsOf(root).forEach((group, gIndex) => applyControlGroupAt(group, params.get(`g${gIndex}`)));
    selectsOf(root).forEach((select, sIndex) => applySelectAt(select, params.get(`s${sIndex}`)));
    applyRadios(root, params);
    applyRanges(root, params);
    applyCheckboxes(root, params);

    timer2 = window.setTimeout(() => {
      applyRanges(root, params);
      controlGroupsOf(root).forEach((group, gIndex) => applyControlGroupAt(group, params.get(`g${gIndex}`)));
    }, 20);
  }, 0);

  return () => {
    window.clearTimeout(timer1);
    if (timer2 !== null) window.clearTimeout(timer2);
  };
}
