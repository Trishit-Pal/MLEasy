import { useId, useRef, useState, type ChangeEvent, type ReactNode } from 'react';
import { MAX_BYTES, MAX_ROWS, defaultClassColumns, extractClasses, extractXY, parseCsv, pickClassColumn, type CsvTable } from '../../ml/csv';
import type { Point } from '../../ml/linearRegression';

export type CsvData = { points: Point[]; xName: string; yName: string; notice: string };
export type CsvClassData = {
  points: (Point & { label: number })[];
  names: [string, string, string];
  classNames: string[];
  notice: string;
};

const count = (n: number) => n.toLocaleString('en-US');

/** The notes shown after a file was read: rows that were cut off, and rows that were skipped. */
function noticeFor(table: CsvTable, skipped: number, skippedWhy: string): string {
  const notes: string[] = [];
  if (table.truncated) notes.push(`Using the first ${count(MAX_ROWS)} of ${count(table.totalRows)} rows.`);
  if (skipped > 0) notes.push(`Skipped ${count(skipped)} ${skipped === 1 ? 'row' : 'rows'} with ${skippedWhy}.`);
  return notes.join(' ');
}

/** Reading the chosen file into a table. Shared by the two upload forms below. Nothing leaves the device. */
function useCsvFile(onTable: (table: CsvTable) => void, onClear: () => void) {
  const [table, setTable] = useState<CsvTable | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [inputKey, setInputKey] = useState(0); // changing the key empties the file input
  const requestIdRef = useRef(0);

  function reject(message: string) {
    setError(message);
    onClear();
  }

  async function onFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    const requestId = ++requestIdRef.current;
    setTable(null);
    if (file.size > MAX_BYTES) return reject('This file is too big. Please use a file smaller than 5 MB.');

    let text: string;
    try {
      text = await file.text();
    } catch {
      if (requestId !== requestIdRef.current) return;
      return reject('This file could not be read. Please try another file.');
    }
    if (requestId !== requestIdRef.current) return;
    const parsed = parseCsv(text);
    if (!parsed.ok) return reject(parsed.message);
    setTable(parsed.value);
    onTable(parsed.value);
  }

  function remove() {
    requestIdRef.current += 1;
    setTable(null);
    setError(null);
    setInputKey((key) => key + 1);
    onClear();
  }

  return { table, error, setError, reject, inputKey, onFile, remove };
}

function ColumnPicker(props: { id: string; label: string; value: string; names: string[]; onPick(name: string): void }) {
  return (
    <span className="field">
      <label htmlFor={props.id}>{props.label}</label>
      <select id={props.id} value={props.value} onChange={(event) => props.onPick(event.target.value)}>
        {props.names.map((name) => (
          <option key={name} value={name}>
            {name}
          </option>
        ))}
      </select>
    </span>
  );
}

function UploadFrame(props: { file: ReturnType<typeof useCsvFile>; note: string; children: ReactNode }) {
  const id = useId();
  const { file } = props;
  return (
    <div className="csv-upload">
      <div className="playground-row">
        <label htmlFor={`${id}-file`}>Choose a CSV file</label>
        <input key={file.inputKey} id={`${id}-file`} type="file" accept=".csv,.tsv,.txt,text/csv,text/plain" onChange={file.onFile} />
        {(file.table || file.error) && (
          <button type="button" onClick={file.remove}>
            Remove file
          </button>
        )}
      </div>
      {file.table && <div className="playground-row">{props.children}</div>}
      <p className="csv-error" role="alert" hidden={!file.error}>
        {file.error}
      </p>
      <p className="playground-note">Your file stays on this device. It is not sent anywhere. {props.note}</p>
    </div>
  );
}

type Props = {
  onData(data: CsvData): void;
  /** called when the file is removed or turns out to be unusable */
  onClear(): void;
  /** the names shown for the two columns; by default an input and an answer */
  labels?: [string, string];
  /** which columns the file needs, in one sentence */
  note?: string;
};

const XY_LABELS: [string, string] = ['Input (x)', 'Answer (y)'];
const XY_NOTE = 'The file needs a column of numbers for the input and a column of numbers for the answer.';

/** Lets a learner load their own CSV file and pick two number columns: an input and an answer, or two inputs. */
export function CsvUpload({ onData, onClear, labels = XY_LABELS, note = XY_NOTE }: Props) {
  const id = useId();
  const [xName, setXName] = useState('');
  const [yName, setYName] = useState('');

  /** Reads the two chosen columns of the table and hands the points on. It runs only after the file below has been read. */
  function applyColumns(table: CsvTable, nextX: string, nextY: string) {
    setXName(nextX);
    setYName(nextY);
    const result = extractXY(table, nextX, nextY);
    if (!result.ok) return file.reject(result.message);
    file.setError(null);
    onData({ points: result.value.points, xName: nextX, yName: nextY, notice: noticeFor(table, result.value.skipped, 'empty or non-number cells') });
  }

  const file = useCsvFile((table) => {
    const numbers = table.columns.filter((c) => c.kind === 'number').map((c) => c.name);
    const [first, second] = numbers;
    if (first && second) applyColumns(table, first, second);
  }, onClear);
  const numberColumns = file.table?.columns.filter((c) => c.kind === 'number').map((c) => c.name) ?? [];

  // picking the other column's name swaps the two
  const pickX = (name: string) => file.table && applyColumns(file.table, name, name === yName ? xName : yName);
  const pickY = (name: string) => file.table && applyColumns(file.table, name === xName ? yName : xName, name);

  return (
    <UploadFrame file={file} note={note}>
      <ColumnPicker id={`${id}-x`} label={labels[0]} value={xName} names={numberColumns} onPick={pickX} />
      <ColumnPicker id={`${id}-y`} label={labels[1]} value={yName} names={numberColumns} onPick={pickY} />
    </UploadFrame>
  );
}

type ClassProps = {
  onData(data: CsvClassData): void;
  onClear(): void;
};

/** Lets a learner load their own CSV file and pick two input columns and the column that names the group of each row. */
export function CsvClassUpload({ onData, onClear }: ClassProps) {
  const id = useId();
  const [names, setNames] = useState<[string, string, string]>(['', '', '']);

  /** Reads the three chosen columns of the table and hands the points on. It runs only after the file below has been read. */
  function applyColumns(table: CsvTable, next: [string, string, string]) {
    setNames(next);
    const result = extractClasses(table, ...next);
    if (!result.ok) return file.reject(result.message);
    file.setError(null);
    const { points, classNames, skipped } = result.value;
    onData({ points, names: next, classNames, notice: noticeFor(table, skipped, 'an empty cell or an input that is not a number') });
  }

  const file = useCsvFile((table) => {
    const guess = defaultClassColumns(table);
    if (!guess.ok) return file.reject(guess.message);
    applyColumns(table, guess.value);
  }, onClear);
  const allColumns = file.table?.columns.map((c) => c.name) ?? [];
  const numberColumns = file.table?.columns.filter((c) => c.kind === 'number').map((c) => c.name) ?? [];

  /** Puts `name` in one of the three slots (see pickClassColumn for what happens to the column it replaces). */
  function pick(slot: 0 | 1 | 2, name: string) {
    if (file.table) applyColumns(file.table, pickClassColumn(file.table, names, slot, name));
  }

  return (
    <UploadFrame file={file} note="The file needs two columns of numbers for the inputs, and one column that says which group each row belongs to (at most 4 groups).">
      <ColumnPicker id={`${id}-x1`} label="First input" value={names[0]} names={numberColumns} onPick={(name) => pick(0, name)} />
      <ColumnPicker id={`${id}-x2`} label="Second input" value={names[1]} names={numberColumns} onPick={(name) => pick(1, name)} />
      <ColumnPicker id={`${id}-label`} label="Group" value={names[2]} names={allColumns} onPick={(name) => pick(2, name)} />
    </UploadFrame>
  );
}
