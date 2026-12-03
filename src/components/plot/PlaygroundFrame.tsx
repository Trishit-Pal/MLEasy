import { useEffect, useRef, useState, type PointerEvent, type ReactNode } from 'react';

export type PlaygroundMessage = { tone: 'info' | 'warning'; text: string };

type Props = {
  title: string;
  onReset(): void;
  message?: PlaygroundMessage | null;
  children: ReactNode;
};

/**
 * The box around every interactive graph: title, reset, full screen and one message line.
 * Errors are caught one level up, around the whole playground (withPlaygroundBoundary), so its state and math are covered too.
 */
export function PlaygroundFrame({ title, onReset, message, children }: Props) {
  const boxRef = useRef<HTMLElement>(null);
  const [canFullscreen, setCanFullscreen] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  useEffect(() => {
    setCanFullscreen(Boolean(document.fullscreenEnabled));
    const onChange = () => setIsFullscreen(document.fullscreenElement === boxRef.current);
    document.addEventListener('fullscreenchange', onChange);
    return () => document.removeEventListener('fullscreenchange', onChange);
  }, []);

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

  return (
    <section
      className="playground"
      ref={boxRef}
      aria-label={title}
      aria-busy={isDragging || undefined}
      onPointerDownCapture={onPointerDownCapture}
    >
      <header className="playground-head">
        <h3>{title}</h3>
        <div className="playground-actions">
          <button type="button" onClick={onReset}>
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
      <p className="playground-message" role="status" aria-atomic="true" data-tone={message?.tone} hidden={!message}>
        {message?.text}
      </p>
      {children}
    </section>
  );
}
