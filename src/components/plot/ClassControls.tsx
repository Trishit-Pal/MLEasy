import { useId } from 'react';
import { CLASS_DATASETS, type ClassDatasetId } from '../../ml/classData';
import { className, classesOf, pointsOf, type DataAction, type DataState } from '../../playgrounds/classDataState';
import { CsvClassUpload } from './CsvUpload';
import { FullNote, useDataSource } from './useDataSource';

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
  const offered = datasets ?? (Object.keys(CLASS_DATASETS) as ClassDatasetId[]);
  const { isCsvOpen, notice, pickSource, noteFile, clearFile } = useDataSource(dispatch, cap, offered);
  const isFull = pointsOf(data).length >= cap;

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
            noteFile(fileNotice, csv.points.length);
            dispatch({ type: 'setCsv', csv });
          }}
          onClear={clearFile}
        />
      )}
      {notice && <p className="playground-note">{notice}</p>}
      {isFull && <FullNote cap={cap} />}
    </>
  );
}
