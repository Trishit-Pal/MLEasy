import { useId, useState, type ChangeEvent } from 'react';
import { MAX_BYTES, MAX_ROWS, extractXY, parseCsv, type CsvTable } from '../../ml/csv';
import type { Point } from '../../ml/linearRegression';

export type CsvData = { points: Point[]; xName: string; yName: string; notice: string };

type Props = {
  onData(data: CsvData): void;
  /** called when the file is removed or turns out to be unusable */
  onClear(): void;
};

const count = (n: number) => n.toLocaleString('en-US');

/** Lets a learner load their own CSV file and pick the input and answer columns. Nothing leaves the device. */
export function CsvUpload({ onData, onClear }: Props) {
  const id = useId();
  const [table, setTable] = useState<CsvTable | null>(null);
  const [xName, setXName] = useState('');
  const [yName, setYName] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [inputKey, setInputKey] = useState(0); // changing the key empties the file input

  const numberColumns = table?.columns.filter((c) => c.kind === 'number').map((c) => c.name) ?? [];

  function reject(message: string) {
    setError(message);
    onClear();
  }

  function use(nextTable: CsvTable, nextX: string, nextY: string) {
    setXName(nextX);
    setYName(nextY);
    const result = extractXY(nextTable, nextX, nextY);
    if (!result.ok) return reject(result.message);

    const notes: string[] = [];
    if (nextTable.truncated) notes.push(`Using the first ${count(MAX_ROWS)} of ${count(nextTable.totalRows)} rows.`);
    if (result.value.skipped > 0) {
      const rows = result.value.skipped === 1 ? 'row' : 'rows';
      notes.push(`Skipped ${count(result.value.skipped)} ${rows} with empty or non-number cells.`);
    }
    setError(null);
    onData({ points: result.value.points, xName: nextX, yName: nextY, notice: notes.join(' ') });
  }

  async function onFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    setTable(null);
    if (file.size > MAX_BYTES) return reject('This file is too big. Please use a file smaller than 5 MB.');

    let text: string;
    try {
      text = await file.text();
    } catch {
      return reject('This file could not be read. Please try another file.');
    }
    const parsed = parseCsv(text);
    if (!parsed.ok) return reject(parsed.message);

    const numbers = parsed.value.columns.filter((c) => c.kind === 'number').map((c) => c.name);
    setTable(parsed.value);
    use(parsed.value, numbers[0], numbers[1]);
  }

  function pickX(name: string) {
    if (table) use(table, name, name === yName ? xName : yName); // picking the other column's name swaps the two
  }

  function pickY(name: string) {
    if (table) use(table, name === xName ? yName : xName, name);
  }

  function remove() {
    setTable(null);
    setError(null);
    setInputKey((key) => key + 1);
    onClear();
  }

  return (
    <div className="csv-upload">
      <div className="playground-row">
        <label htmlFor={`${id}-file`}>Choose a CSV file</label>
        <input key={inputKey} id={`${id}-file`} type="file" accept=".csv,.tsv,.txt,text/csv,text/plain" onChange={onFile} />
        {(table || error) && (
          <button type="button" onClick={remove}>
            Remove file
          </button>
        )}
      </div>

      {table && (
        <div className="playground-row">
          <span className="field">
            <label htmlFor={`${id}-x`}>Input (x)</label>
            <select id={`${id}-x`} value={xName} onChange={(event) => pickX(event.target.value)}>
              {numberColumns.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </span>
          <span className="field">
            <label htmlFor={`${id}-y`}>Answer (y)</label>
            <select id={`${id}-y`} value={yName} onChange={(event) => pickY(event.target.value)}>
              {numberColumns.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </span>
        </div>
      )}

      <p className="csv-error" role="alert" hidden={!error}>
        {error}
      </p>
      <p className="playground-note">
        Your file stays on this device. It is not sent anywhere. The file needs a column of numbers for the input and a
        column of numbers for the answer.
      </p>
    </div>
  );
}
