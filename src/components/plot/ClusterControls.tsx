import { useId, useState } from 'react';
import { CLUSTER_DATASETS, type ClusterDatasetId } from '../../ml/clusterData';
import { clusterPointsOf, isCsvScaled, type ClusterDataAction, type ClusterDataState } from '../../playgrounds/clusterDataState';
import { CsvUpload } from './CsvUpload';

type Props = {
  data: ClusterDataState;
  dispatch(action: ClusterDataAction): void;
  /** which built-in datasets this lesson offers; by default all */
  datasets?: ClusterDatasetId[];
  cap: number;
};

/** The data row of every unsupervised playground: which data, or "my own file" with two columns of numbers. */
export function ClusterControls({ data, dispatch, datasets, cap }: Props) {
  const id = useId();
  const [isCsvOpen, setIsCsvOpen] = useState(false);
  const [notice, setNotice] = useState('');
  const offered = datasets ?? (Object.keys(CLUSTER_DATASETS) as ClusterDatasetId[]);
  const isFull = clusterPointsOf(data).length >= cap;

  function pickSource(value: string) {
    setNotice('');
    setIsCsvOpen(value === 'csv');
    if (value === 'csv') dispatch({ type: 'clearCsv' });
    else dispatch({ type: 'setDataset', dataset: value as ClusterDatasetId });
  }

  return (
    <>
      <div className="playground-row">
        <span className="field">
          <label htmlFor={`${id}-data`}>Data</label>
          <select id={`${id}-data`} value={isCsvOpen ? 'csv' : data.dataset} onChange={(event) => pickSource(event.target.value)}>
            {offered.map((key) => (
              <option key={key} value={key}>
                {CLUSTER_DATASETS[key].label}
              </option>
            ))}
            <option value="csv">My own file (CSV)</option>
          </select>
        </span>
      </div>

      {isCsvOpen && (
        <CsvUpload
          labels={['First input', 'Second input']}
          note="The file needs two columns of numbers. No answer column is needed."
          onData={({ points, xName, yName, notice: fileNotice }) => {
            setNotice(points.length > cap ? `${fileNotice} This graph uses ${cap} of the rows, taken evenly from the whole file.`.trim() : fileNotice);
            dispatch({ type: 'setCsv', csv: { points, names: [xName, yName] } });
          }}
          onClear={() => {
            setNotice('');
            dispatch({ type: 'clearCsv' });
          }}
        />
      )}
      {notice && <p className="playground-note">{notice}</p>}
      {isCsvScaled(data) && (
        <p className="playground-note">
          Both columns of your file were stretched to the same range, 1 to 9. This method measures distances, so a column with big numbers
          would otherwise decide everything.
        </p>
      )}
      {isFull && (
        <p className="playground-note" role="status">
          The graph is full: it holds at most {cap} points. Press Reset to start again.
        </p>
      )}
    </>
  );
}
