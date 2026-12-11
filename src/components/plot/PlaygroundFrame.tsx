import { useEffect, useRef, useState, type PointerEvent, type ReactNode } from 'react';
import { PLAYGROUND_EXPERIMENTS, type PlaygroundExperiment } from '../../data/playgroundExperiments';
import { canExportPlayground, exportPlaygroundPng } from './exportPlotPng';
import {
  applyPlaygroundControls,
  capturePlaygroundControls,
  formatPlaygroundHash,
  parsePlaygroundHash,
  playgroundAnchorId,
} from './playgroundUrlState';

export type PlaygroundMessage = { tone: 'info' | 'warning'; text: string };

type Props = {
  title: string;
  onReset(): void;
  message?: PlaygroundMessage | null;
  children: ReactNode;
};

/**
 * The box around every interactive graph: title, share link, image save, reset, full screen and one message line.
 * Errors are caught one level up, around the whole playground (withPlaygroundBoundary), so its state and math are covered too.
 */
export function PlaygroundFrame({ title, onReset, message, children }: Props) {
  const frameId = playgroundAnchorId(title);
  const experiments = PLAYGROUND_EXPERIMENTS[frameId];
  const boxRef = useRef<HTMLElement>(null);
  const copyTimerRef = useRef<number | null>(null);
  const expCleanupRef = useRef<(() => void) | null>(null);
  const expTimerRef = useRef<number | null>(null);
  const expApplyingTimerRef = useRef<number | null>(null);
  const isApplyingExpRef = useRef(false);
  const [isHydrated, setIsHydrated] = useState(false);
  const [canFullscreen, setCanFullscreen] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [canExport, setCanExport] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [copyLabel, setCopyLabel] = useState('Copy link');
  const [isSharedTarget, setIsSharedTarget] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [activeExperiment, setActiveExperiment] = useState<PlaygroundExperiment | null>(null);

  useEffect(() => {
    setIsHydrated(true);
    setCanFullscreen(Boolean(document.fullscreenEnabled));
    const onChange = () => setIsFullscreen(document.fullscreenElement === boxRef.current);
    document.addEventListener('fullscreenchange', onChange);
    return () => {
      document.removeEventListener('fullscreenchange', onChange);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      if (expTimerRef.current !== null) window.clearTimeout(expTimerRef.current);
      if (expApplyingTimerRef.current !== null) window.clearTimeout(expApplyingTimerRef.current);
      expCleanupRef.current?.();
    };
  }, []);

  useEffect(() => {
    setCanExport(canExportPlayground(boxRef.current));
  }, [children]);

  useEffect(() => {
    const applyFromLocation = () => {
      const box = boxRef.current;
      if (!box) return undefined;
      const parsed = parsePlaygroundHash(window.location.hash);
      if (!parsed || parsed.anchorId !== frameId) {
        setIsSharedTarget(false);
        return undefined;
      }
      setIsSharedTarget(true);
      box.scrollIntoView({ block: 'start' });
      if ([...parsed.params.keys()].length > 0) {
        return applyPlaygroundControls(box, parsed.params);
      }
      return undefined;
    };

    let cleanup = applyFromLocation();
    const onHashChange = () => {
      cleanup?.();
      cleanup = applyFromLocation();
    };
    window.addEventListener('hashchange', onHashChange);
    return () => {
      cleanup?.();
      window.removeEventListener('hashchange', onHashChange);
    };
  }, [frameId]);

  useEffect(() => {
    if (!isDragging) return;
    const stop = () => setIsDragging(false);
    window.addEventListener('pointerup', stop, { passive: true });
    window.addEventListener('pointercancel', stop, { passive: true });
    return () => {
      window.removeEventListener('pointerup', stop);
      window.removeEventListener('pointercancel', stop);
    };
  }, [isDragging]);

  function onPointerDownCapture(event: PointerEvent<HTMLElement>) {
    if (event.target instanceof Element && event.target.closest('svg, input[type="range"]')) {
      setIsDragging(true);
    }
  }

  function toggleFullscreen() {
    const request = isFullscreen ? document.exitFullscreen() : boxRef.current?.requestFullscreen();
    // The browser can refuse (for example inside some embedded views). The graph still works at normal size.
    request?.catch(() => setCanFullscreen(false));
  }

  async function handleCopyLink() {
    const box = boxRef.current;
    if (!box) return;
    const params = capturePlaygroundControls(box);
    const hash = formatPlaygroundHash(frameId, params);
    const fullUrl = `${window.location.origin}${window.location.pathname}${window.location.search}${hash}`;
    try {
      window.history.replaceState(null, '', hash);
    } catch {
      // Ignore history restrictions in sandboxed contexts.
    }
    try {
      await navigator.clipboard.writeText(fullUrl);
      setCopyLabel('Copied link');
    } catch {
      setCopyLabel('Link in address bar');
    }
    if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    copyTimerRef.current = window.setTimeout(() => setCopyLabel('Copy link'), 2000);
  }

  async function handleSavePng() {
    const box = boxRef.current;
    if (!box || isExporting) return;
    setIsExporting(true);
    try {
      await exportPlaygroundPng(box, title);
    } finally {
      setIsExporting(false);
    }
  }

  function clearActiveExperimentIfManual(target: EventTarget | null) {
    if (isApplyingExpRef.current || !activeExperiment) return;
    if (target instanceof Element && target.closest('.playground-experiments, .playground-actions')) return;
    setActiveExperiment(null);
  }

  function handleExperiment(exp: PlaygroundExperiment) {
    const box = boxRef.current;
    if (!box) return;
    if (expTimerRef.current !== null) window.clearTimeout(expTimerRef.current);
    if (expApplyingTimerRef.current !== null) window.clearTimeout(expApplyingTimerRef.current);
    expCleanupRef.current?.();
    isApplyingExpRef.current = true;
    setActiveExperiment(exp);
    onReset();
    expTimerRef.current = window.setTimeout(() => {
      const currentBox = boxRef.current;
      if (!currentBox) {
        isApplyingExpRef.current = false;
        return;
      }
      expCleanupRef.current = applyPlaygroundControls(currentBox, new URLSearchParams(exp.params));
      expApplyingTimerRef.current = window.setTimeout(() => {
        isApplyingExpRef.current = false;
      }, 120);
    }, 0);
  }

  function handleReset() {
    if (expTimerRef.current !== null) window.clearTimeout(expTimerRef.current);
    if (expApplyingTimerRef.current !== null) window.clearTimeout(expApplyingTimerRef.current);
    isApplyingExpRef.current = false;
    expCleanupRef.current?.();
    expCleanupRef.current = null;
    setActiveExperiment(null);
    if (isSharedTarget) {
      setIsSharedTarget(false);
      try {
        window.history.replaceState(null, '', `${window.location.pathname}${window.location.search}`);
      } catch {
        // Ignore history restrictions.
      }
    }
    onReset();
  }

  return (
    <section
      id={frameId}
      className="playground"
      ref={boxRef}
      data-shared-target={isSharedTarget ? 'true' : undefined}
      data-dragging={isDragging ? 'true' : undefined}
      aria-label={title}
      aria-busy={isDragging || undefined}
      onPointerDownCapture={onPointerDownCapture}
      onInputCapture={(event) => clearActiveExperimentIfManual(event.target)}
      onChangeCapture={(event) => clearActiveExperimentIfManual(event.target)}
      onClickCapture={(event) => {
        if (event.target instanceof Element && event.target.closest('button')) {
          clearActiveExperimentIfManual(event.target);
        }
      }}
    >
      <header className="playground-head">
        <h3>{title}</h3>
        <div className="playground-actions">
          {isHydrated && (
            <button type="button" onClick={handleCopyLink}>
              {copyLabel}
            </button>
          )}
          {isHydrated && canExport && (
            <button type="button" onClick={handleSavePng} disabled={isExporting}>
              {isExporting ? 'Saving…' : 'Save PNG'}
            </button>
          )}
          <button type="button" onClick={handleReset}>
            Reset
          </button>
          {canFullscreen && (
            <button type="button" onClick={toggleFullscreen}>
              {isFullscreen ? 'Exit full screen' : 'Full screen'}
            </button>
          )}
        </div>
      </header>
      <noscript>
        <p className="playground-message" data-tone="info">
          The interactive graph needs JavaScript. The text, math and code below still work.
        </p>
      </noscript>
      <p className="playground-message" role="status" aria-live={isDragging ? 'off' : 'polite'} aria-atomic="true" data-tone={message?.tone} hidden={!message}>
        {message?.text}
      </p>
      {experiments && experiments.length > 0 && (
        <div className="playground-experiments" role="group" aria-label="Guided experiments">
          <span className="playground-experiments-label">Try this:</span>
          {experiments.map((exp) => (
            <button
              key={exp.id}
              type="button"
              className="playground-exp-btn"
              disabled={!isHydrated}
              aria-pressed={activeExperiment?.id === exp.id}
              onClick={() => handleExperiment(exp)}
            >
              {exp.label}
            </button>
          ))}
        </div>
      )}
      {activeExperiment && (
        <p className="playground-takeaway" role="status" aria-live="polite">
          {activeExperiment.takeaway}
        </p>
      )}
      {children}
    </section>
  );
}
