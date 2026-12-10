import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { playbackTickMs } from './playbackTiming';

type Props = {
  /** number of frames; index runs from 0 to length - 1 */
  length: number;
  index: number;
  onIndex(index: number): void;
  stepLabel?(index: number): string;
};

const MAX_PLAY_TICKS = 200; // a full replay never takes longer than about 10 seconds

/** Play, pause and step through training. It never starts playing by itself. */
export function Playback({ length, index, onIndex, stepLabel }: Props) {
  const [isPlaying, setIsPlaying] = useState(false);
  const last = Math.max(0, length - 1);
  const latest = useRef({ index, last, onIndex });
  latest.current = { index, last, onIndex };
  const expectedTickRef = useRef<number>(index);

  // Pause automatically if an outside slider or control moved `index` away from the playback cursor.
  useEffect(() => {
    if (isPlaying && index !== expectedTickRef.current) {
      setIsPlaying(false);
    }
  }, [index, isPlaying]);

  useEffect(() => {
    if (!isPlaying) return;
    if (last <= 0) {
      setIsPlaying(false);
      return;
    }
    const jump = Math.max(1, Math.ceil(last / MAX_PLAY_TICKS));
    const timer = setInterval(() => {
      const { index: now, last: end, onIndex: move } = latest.current;
      if (now >= end) {
        setIsPlaying(false);
        return;
      }
      const next = Math.min(end, now + jump);
      expectedTickRef.current = next;
      move(next);
    }, playbackTickMs(last));
    return () => clearInterval(timer);
  }, [isPlaying, last]);

  function go(to: number) {
    const clamped = Math.min(last, Math.max(0, to));
    expectedTickRef.current = clamped;
    setIsPlaying(false);
    onIndex(clamped);
  }

  function togglePlay() {
    if (!isPlaying) {
      if (index >= last) {
        expectedTickRef.current = 0;
        onIndex(0); // at the end: start again from the beginning
      } else {
        expectedTickRef.current = index;
      }
      setIsPlaying(true);
    } else {
      setIsPlaying(false);
    }
  }

  function onKeyDown(event: KeyboardEvent) {
    const onScrubber = (event.target as HTMLElement).tagName === 'INPUT';
    if (event.key === ' ' && onScrubber) togglePlay();
    else if (onScrubber) return; // the scrubber already handles arrows, Home and End itself
    else if (event.key === 'ArrowLeft') go(index - 1);
    else if (event.key === 'ArrowRight') go(index + 1);
    else if (event.key === 'Home') go(0);
    else if (event.key === 'End') go(last);
    else return;
    event.preventDefault();
  }

  return (
    <div className="playback" role="group" aria-label="Training playback" onKeyDown={onKeyDown}>
      <div className="playback-buttons">
        <button type="button" onClick={() => go(0)} disabled={index <= 0}>
          First
        </button>
        <button type="button" onClick={() => go(index - 1)} disabled={index <= 0}>
          Back
        </button>
        <button type="button" className="playback-play" onClick={togglePlay} disabled={last === 0} aria-pressed={isPlaying}>
          {isPlaying ? 'Pause' : 'Play'}
        </button>
        <button type="button" onClick={() => go(index + 1)} disabled={index >= last}>
          Next
        </button>
        <button type="button" onClick={() => go(last)} disabled={index >= last}>
          Last
        </button>
      </div>
      <input
        type="range"
        aria-label="Training step"
        min={0}
        max={last}
        step={1}
        value={Math.min(index, last)}
        disabled={last === 0}
        onChange={(event) => go(Number(event.target.value))}
      />
      {/* a plain paragraph, not <output>: a live region that changes 20 times a second floods screen readers */}
      <p className="playback-label">{stepLabel ? stepLabel(index) : `Step ${index} of ${last}`}</p>
    </div>
  );
}
