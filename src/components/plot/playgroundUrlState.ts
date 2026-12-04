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

/** Parses "#pg-some-slug" or "#pg-some-slug?g0=1&r0=0.5", returning null for unrelated hashes. */
export function parsePlaygroundHash(hash: string): ParsedPlaygroundHash | null {
  const raw = hash.startsWith('#') ? hash.slice(1) : hash;
  if (!raw.startsWith('pg-')) return null;
  const qIndex = raw.indexOf('?');
  const anchorId = qIndex === -1 ? raw : raw.slice(0, qIndex);
  if (!/^pg-[a-z0-9-]+$/.test(anchorId)) return null;
  const query = qIndex === -1 ? '' : raw.slice(qIndex + 1);
  return { anchorId, params: new URLSearchParams(query) };
}

export function formatPlaygroundHash(anchorId: string, params: URLSearchParams): string {
  const query = params.toString();
  return query ? `#${anchorId}?${query}` : `#${anchorId}`;
}

function controlGroupsOf(root: HTMLElement): HTMLElement[] {
  return [...root.querySelectorAll<HTMLElement>('[role="group"]')].filter(
    (el) => !el.classList.contains('playback') && !el.closest('.plot2d') && el.querySelector('button[aria-pressed]'),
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

function radiosOf(root: HTMLElement): HTMLInputElement[] {
  return [...root.querySelectorAll<HTMLInputElement>('input[type="radio"]')];
}

/** Captures the active toggle buttons, dropdowns, sliders, checkboxes and radios inside a playground. */
export function capturePlaygroundControls(root: HTMLElement): URLSearchParams {
  const params = new URLSearchParams();

  controlGroupsOf(root).forEach((group, gIndex) => {
    const buttons = [...group.querySelectorAll<HTMLButtonElement>('button[aria-pressed]')];
    const pressedIndex = buttons.findIndex((btn) => btn.getAttribute('aria-pressed') === 'true');
    if (pressedIndex >= 0) params.set(`g${gIndex}`, String(pressedIndex));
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

  const seenRadioNames = new Set<string>();
  radiosOf(root).forEach((radio, radIndex) => {
    if (!radio.checked) return;
    const key = radio.name ? `rad_${radio.name}` : `rad${radIndex}`;
    if (!seenRadioNames.has(key)) {
      seenRadioNames.add(key);
      params.set(key, radio.value);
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

/**
 * Replays a parsed playground hash onto the controls inside `root`.
 * Pass 1 triggers mode/distribution buttons and selects; Pass 2 updates sliders and checkboxes
 * after React renders any conditional controls unlocked by Pass 1.
 */
export function applyPlaygroundControls(root: HTMLElement, params: URLSearchParams): () => void {
  controlGroupsOf(root).forEach((group, gIndex) => {
    const raw = params.get(`g${gIndex}`);
    if (raw === null) return;
    const idx = Number(raw);
    const buttons = [...group.querySelectorAll<HTMLButtonElement>('button[aria-pressed]')];
    const target = Number.isInteger(idx) ? buttons[idx] : undefined;
    if (target && !target.disabled && target.getAttribute('aria-pressed') !== 'true') {
      target.click();
    }
  });

  selectsOf(root).forEach((select, sIndex) => {
    const raw = params.get(`s${sIndex}`);
    if (raw === null || select.disabled || select.value === raw) return;
    const exists = [...select.options].some((opt) => opt.value === raw);
    if (!exists) return;
    setNativeValue(select, raw);
    select.dispatchEvent(new Event('change', { bubbles: true }));
  });

  radiosOf(root).forEach((radio, radIndex) => {
    const key = radio.name ? `rad_${radio.name}` : `rad${radIndex}`;
    const raw = params.get(key);
    if (raw !== null && !radio.disabled && radio.value === raw && !radio.checked) {
      radio.click();
    }
  });

  const timer = window.setTimeout(() => {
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

    checkboxesOf(root).forEach((box, cIndex) => {
      const raw = params.get(`c${cIndex}`);
      if ((raw === '0' || raw === '1') && !box.disabled && box.checked !== (raw === '1')) {
        box.click();
      }
    });
  }, 0);

  return () => window.clearTimeout(timer);
}
