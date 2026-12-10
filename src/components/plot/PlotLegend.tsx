import type { ReactNode } from 'react';
import type { PlotLine, PlotPath } from './plotTypes';

function LegendItem({ children, swatch }: { children: ReactNode; swatch: ReactNode }) {
  return (
    <li>
      <svg width="34" height="12" aria-hidden="true">
        {swatch}
      </svg>
      {children}
    </li>
  );
}

/** The list under a 2D graph that names its lines, its named paths and the points the learner added. */
export function PlotLegend({ lines, paths, hasAdded }: { lines: PlotLine[]; paths: PlotPath[]; hasAdded: boolean }) {
  const namedPaths = paths.filter((path) => path.label);
  if (lines.length === 0 && namedPaths.length === 0 && !hasAdded) return null;

  return (
    <ul className="plot-legend">
      {lines.map((line) => (
        <LegendItem key={line.id} swatch={<line className={`plot-line plot-line--${line.style}`} x1="1" y1="6" x2="33" y2="6" />}>
          {line.label}
        </LegendItem>
      ))}
      {namedPaths.map((path) => (
        <LegendItem
          key={path.id}
          swatch={
            <g className={`plot-path series-${path.series}`}>
              <line className="plot-path-line" x1="1" y1="6" x2="33" y2="6" />
            </g>
          }
        >
          {path.label}
        </LegendItem>
      ))}
      {hasAdded && (
        <LegendItem swatch={<rect className="plot-legend-added" x="13" y="2" width="8" height="8" transform="rotate(45 17 6)" />}>
          Points you added
        </LegendItem>
      )}
    </ul>
  );
}
