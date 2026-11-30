import type { ScaleLinear } from 'd3-scale';

const TICK_COUNT = 6;

type Props = {
  xScale: ScaleLinear<number, number>;
  yScale: ScaleLinear<number, number>;
  margin: { top: number; left: number };
  plotWidth: number;
  plotHeight: number;
  height: number;
  xLabel: string;
  yLabel: string;
  /** grid lines are left out on a colour map */
  showGrid: boolean;
  /** false on a graph whose up-down position means nothing (points on one line): no numbers and no grid up the side */
  showYTicks: boolean;
};

/** Grid, tick labels, the frame around the plot area and the two axis names. */
export function PlotAxes({ xScale, yScale, margin, plotWidth, plotHeight, height, xLabel, yLabel, showGrid, showYTicks }: Props) {
  const xFormat = xScale.tickFormat(TICK_COUNT);
  const yFormat = yScale.tickFormat(TICK_COUNT);
  return (
    <>
      {xScale.ticks(TICK_COUNT).map((tick) => (
        <g key={`x${tick}`}>
          {showGrid && <line className="plot-grid" x1={xScale(tick)} x2={xScale(tick)} y1={margin.top} y2={margin.top + plotHeight} />}
          <text className="plot-tick" x={xScale(tick)} y={margin.top + plotHeight + 16} textAnchor="middle">
            {xFormat(tick)}
          </text>
        </g>
      ))}
      {(showYTicks ? yScale.ticks(TICK_COUNT) : []).map((tick) => (
        <g key={`y${tick}`}>
          {showGrid && <line className="plot-grid" x1={margin.left} x2={margin.left + plotWidth} y1={yScale(tick)} y2={yScale(tick)} />}
          <text className="plot-tick" x={margin.left - 7} y={yScale(tick)} textAnchor="end" dominantBaseline="middle">
            {yFormat(tick)}
          </text>
        </g>
      ))}
      <rect className="plot-frame" x={margin.left} y={margin.top} width={plotWidth} height={plotHeight} />
      <text className="plot-axis-label" x={margin.left + plotWidth / 2} y={height - 6} textAnchor="middle">
        {xLabel}
      </text>
      <text className="plot-axis-label" transform={`translate(13 ${margin.top + plotHeight / 2}) rotate(-90)`} textAnchor="middle">
        {yLabel}
      </text>
    </>
  );
}
