import { useState } from 'react';
import { parseOption } from './select';

type SourceAction<D extends string> = { type: 'clearCsv' } | { type: 'setDataset'; dataset: D };

/**
 * The part of the data row that the classification and the unsupervised playgrounds share: built-in data or
 * "my own file", and the note about the file.
 */
export function useDataSource<D extends string>(
  dispatch: (action: SourceAction<D>) => void,
  cap: number,
  allowed: readonly D[],
) {
  const [isCsvOpen, setIsCsvOpen] = useState(false);
  const [notice, setNotice] = useState('');

  function pickSource(value: string) {
    setNotice('');
    if (value === 'csv') {
      setIsCsvOpen(true);
      dispatch({ type: 'clearCsv' });
      return;
    }
    const dataset = parseOption(value, allowed);
    if (!dataset) return;
    setIsCsvOpen(false);
    dispatch({ type: 'setDataset', dataset });
  }

  /** A file was read: keep its note, and say so when the graph uses only some of its rows. */
  function noteFile(fileNotice: string, rows: number) {
    setNotice(rows > cap ? `${fileNotice} This graph uses ${cap} of the rows, taken evenly from the whole file.`.trim() : fileNotice);
  }

  function clearFile() {
    setNotice('');
    dispatch({ type: 'clearCsv' });
  }

  return { isCsvOpen, notice, pickSource, noteFile, clearFile };
}

/** Shown when the graph holds as many points as it may. */
export function FullNote({ cap }: { cap: number }) {
  return (
    <p className="playground-note" role="status">
      The graph is full: it holds at most {cap} points. Press Reset to start again.
    </p>
  );
}
