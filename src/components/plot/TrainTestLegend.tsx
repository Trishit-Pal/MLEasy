/** Explains the two kinds of points on graphs that split data: round training points and triangle test points. */
export function TrainTestLegend({ trainText, testText }: { trainText: string; testText: string }) {
  return (
    <ul className="plot-legend">
      <li>
        <svg width="14" height="14" aria-hidden="true">
          <circle className="plot-mark plot-legend-train" cx="7" cy="7" r="5" />
        </svg>
        {trainText}
      </li>
      <li className="series-1">
        <svg width="14" height="14" aria-hidden="true">
          <polygon className="plot-legend-test" points="7,1 1,12 13,12" />
        </svg>
        {testText}
      </li>
    </ul>
  );
}
