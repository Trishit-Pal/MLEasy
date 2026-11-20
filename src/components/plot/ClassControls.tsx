import { useId, useState } from 'react';
import { CLASS_DATASETS, type ClassDatasetId } from '../../ml/classData';
import { classesOf, pointsOf, type DataAction, type DataState } from '../../playgrounds/classDataState';
import { CsvClassUpload } from './CsvUpload';

const SHAPE_NAMES = ['circles', 'squares', 'triangles', 'diamonds'];
const COLOUR_NAMES = ['blue', 'orange', 'green', 'pink'];

/** The name of a class as shown to the learner: the text from an uploaded file, or "group A (blue circles)". */
export function className(data: DataState, label: number): string {
  const marks = `${COLOUR_NAMES[label]} ${SHAPE_NAMES[label]}`;
  return data.csv ? `${data.csv.classNames[label]} (${marks})` : `group ${'ABCD'[label]} (${marks})`;
}

type Props = {
  data: DataState;
  dispatch(action: DataAction): void;
  /** which built-in datasets this lesson offers; by default all */
  datasets?: ClassDatasetId[];
  cap: number;
};

/** The data row of every classification playground: which data, which group a click adds to, and "my own file". */
export function ClassControls({ data, dispatch, datasets, cap }: Props) {
  const id = useId();
  const [isCsvOpen, setIsCsvOpen] = useState(false);
  const [notice, setNotice] = useState('');
  const offered = datasets ?? (Object.keys(CLASS_DATASETS) as ClassDatasetId[]);
  const isFull = pointsOf(data).length >= cap;

  function pickSource(value: string) {
    setNotice('');
    setIsCsvOpen(value === 'csv');
    if (value === 'csv') dispatch({ type: 'clearCsv' });
    else dispatch({ type: 'setDataset', dataset: value as ClassDatasetId });
  }

  return (
    <>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-data`}>Data</label>
          <select id={`${id}-data`} value={isCsvOpen ? 'csv' : data.dataset} onChange={(event) => pickSource(event.target.value)}>
            {offered.map((key) => (
              <option key={key} value={key}>
                {CLASS_DATASETS[key].label}
              </option>
            ))}
            <option value="csv">My own file (CSV)</option>
          </select>
        </span>
        <span className="field">
          <label htmlFor={`${id}-add`}>A click adds a point to</label>
          <select id={`${id}-add`} value={data.addLabel} onChange={(event) => dispatch({ type: 'setAddLabel', label: Number(event.target.value) })}>
            {Array.from({ length: classesOf(data) }, (_, label) => (
              <option key={label} value={label}>
                {className(data, label)}
              </option>
            ))}
          </select>
        </span>
      </div>

      {isCsvOpen && (
        <CsvClassUpload
          onData={({ notice: fileNotice, ...csv }) => {
            setNotice(csv.points.length > cap ? `${fileNotice} This graph uses ${cap} of the rows, taken evenly from the whole file.`.trim() : fileNotice);
            dispatch({ type: 'setCsv', csv });
          }}
          onClear={() => {
            setNotice('');
            dispatch({ type: 'clearCsv' });
          }}
        />
      )}
      {notice && <p className="playground-note">{notice}</p>}
      {isFull && (
        <p className="playground-note" role="status">
          The graph is full: it holds at most {cap} points. Press Reset to start again.
        </p>
      )}
    </>
  );
}
