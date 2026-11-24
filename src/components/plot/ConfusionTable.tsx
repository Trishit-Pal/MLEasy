import type { ReactNode } from 'react';
import type { Confusion } from '../../ml/metrics';

type Props = {
  caption: ReactNode;
  /** the headings of the two columns: what the model said, "yes" first */
  columnLabels: [string, string];
  /** the headings of the two rows: the real answer, "yes" first */
  rowLabels: [string, string];
  table: Confusion;
};

/** The 2 x 2 confusion matrix: right answers marked is-right, wrong answers is-wrong (the words say it too, not only the colour). */
export function ConfusionTable({ caption, columnLabels, rowLabels, table }: Props) {
  return (
    <div className="table-scroll">
      <table className="confusion-table">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <td />
            <th scope="col">{columnLabels[0]}</th>
            <th scope="col">{columnLabels[1]}</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">{rowLabels[0]}</th>
            <td className="is-right">
              <strong>{table.tp}</strong> true positives
            </td>
            <td className="is-wrong">
              <strong>{table.fn}</strong> false negatives
            </td>
          </tr>
          <tr>
            <th scope="row">{rowLabels[1]}</th>
            <td className="is-wrong">
              <strong>{table.fp}</strong> false positives
            </td>
            <td className="is-right">
              <strong>{table.tn}</strong> true negatives
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}
