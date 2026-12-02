import { useEffect, useRef, useState, type ReactNode } from 'react';
import { PlaygroundErrorBoundary } from '../PlaygroundErrorBoundary';

export type PlaygroundMessage = { tone: 'info' | 'warning'; text: string };

type Props = {
  title: string;
  onReset(): void;
  message?: PlaygroundMessage | null;
  children: ReactNode;
};

/** The box around every interactive graph: title, reset, full screen and one message line. */
export function PlaygroundFrame({ title, onReset, message, children }: Props) {
  const boxRef = useRef<HTMLElement>(null);
  const boundaryRef = useRef<PlaygroundErrorBoundary>(null);
  const [canFullscreen, setCanFullscreen] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);

  useEffect(() => {
    setCanFullscreen(Boolean(document.fullscreenEnabled));
    const onChange = () => setIsFullscreen(document.fullscreenElement === boxRef.current);
    document.addEventListener('fullscreenchange', onChange);
    return () => document.removeEventListener('fullscreenchange', onChange);
  }, []);

  function toggleFullscreen() {
    const request = isFullscreen ? document.exitFullscreen() : boxRef.current?.requestFullscreen();
    // The browser can refuse (for example inside some embedded views). The graph still works at normal size.
    request?.catch(() => setCanFullscreen(false));
  }

  function handleReset() {
    onReset();
    boundaryRef.current?.clearError();
  }

  return (
    <section className="playground" ref={boxRef} aria-label={title}>
      <header className="playground-head">
        <h3>{title}</h3>
        <div className="playground-actions">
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
      <p className="playground-message" role="status" data-tone={message?.tone} hidden={!message}>
        {message?.text}
      </p>
      <PlaygroundErrorBoundary ref={boundaryRef} onReset={onReset} resetLabel="Reset graph">
        {children}
      </PlaygroundErrorBoundary>
    </section>
  );
}
