import { scaleLinear } from 'd3-scale';
import { useEffect, useId, useRef } from 'react';
import { paintHeatmap } from './paintHeatmap';
import { PlotAxes } from './PlotAxes';
import { ArrowsLayer, BarsLayer, ErrorsLayer, LinesLayer, PathsLayer } from './plotLayers';
import { PlotLegend } from './PlotLegend';
import { PlotPoints } from './PlotPoints';
import type { Plot2DProps } from './plotTypes';
import { useBoxSize } from './useBoxSize';
import { usePlotInteraction } from './usePlotInteraction';
import { useDarkTheme } from './useTheme';

export type { PlotArrow, PlotBar, PlotHeatmap, PlotLine, PlotPath, PlotPoint, PointShape } from './plotTypes';

const POINT_CLIP_PAD = 13; // room for RING_RADIUS (11px) + stroke at domain edges without spilling over axis labels

/** A 2D graph: an optional colour map, bars, lines, paths, arrows and points that can be added, dragged and moved by keyboard. */
export function Plot2D(props: Plot2DProps) {
  const { xDomain, xLabel, yLabel, ariaLabel, points = [], lines = [], paths = [], arrows = [], bars = [], heatmap } = props;
  const { showErrorsFor, lockAspect, movable, hint, showYTicks = true, onAddPoint, onMovePoint } = props;
  const clipId = useId();
  const pointsClipId = `${clipId}-pts`;
  const boxRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const { width, height } = useBoxSize(boxRef);
  const isDark = useDarkTheme();

  const margin = { top: 12, right: 14, bottom: 44, left: !showYTicks && !yLabel ? 14 : width < 420 ? 42 : 54 };
  const plotWidth = Math.max(1, width - margin.left - margin.right);
  const plotHeight = Math.max(1, height - margin.top - margin.bottom);

  // With a locked aspect, the up-down range is widened or narrowed around its middle
  // until one unit is the same number of pixels in both directions.
  let yDomain = props.yDomain;
  if (lockAspect) {
    const middle = (yDomain[0] + yDomain[1]) / 2;
    const half = ((xDomain[1] - xDomain[0]) * plotHeight) / plotWidth / 2;
    yDomain = [middle - half, middle + half];
  }

  const xScale = scaleLinear().domain(xDomain).range([margin.left, margin.left + plotWidth]);
  const yScale = scaleLinear().domain(yDomain).range([margin.top + plotHeight, margin.top]);
  const scales = { xScale, yScale };

  const { movableIndexes, canMove, focusIndex, svgHandlers, onPointKeyDown } = usePlotInteraction({
    svgRef,
    points,
    xDomain,
    yDomain,
    xScale,
    yScale,
    area: { left: margin.left, top: margin.top, width: plotWidth, height: plotHeight },
    movable,
    onAddPoint,
    onMovePoint,
  });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas && heatmap) paintHeatmap(canvas, heatmap, isDark);
  }, [heatmap, isDark]);

  const defaultHint = [
    onAddPoint ? 'Click on the graph to add a point.' : '',
    movableIndexes.length > 0 ? 'Drag a point to move it. With a keyboard: press N or P to pick a point, then the arrow keys to move it.' : '',
  ]
    .filter(Boolean)
    .join(' ');
  const shownHint = hint ?? defaultHint;

  return (
    <div className="plot2d">
      <div className="plot2d-box" ref={boxRef}>
        {heatmap && (
          <canvas
            ref={canvasRef}
            className="plot-heat"
            aria-hidden="true"
            // sized from the box, not in fixed pixels, so it is right even before the box has been measured
            style={{
              left: margin.left,
              top: margin.top,
              width: `calc(100% - ${margin.left + margin.right}px)`,
              height: `calc(100% - ${margin.top + margin.bottom}px)`,
            }}
          />
        )}
        <svg ref={svgRef} width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="group" aria-label={ariaLabel} {...svgHandlers}>
          <defs>
            <clipPath id={clipId}>
              <rect x={margin.left} y={margin.top} width={plotWidth} height={plotHeight} />
            </clipPath>
            <clipPath id={pointsClipId}>
              <rect
                x={Math.max(0, margin.left - POINT_CLIP_PAD)}
                y={Math.max(0, margin.top - POINT_CLIP_PAD)}
                width={plotWidth + POINT_CLIP_PAD * 2}
                height={plotHeight + POINT_CLIP_PAD * 2}
              />
            </clipPath>
          </defs>

          <PlotAxes {...scales} margin={margin} plotWidth={plotWidth} plotHeight={plotHeight} height={height} xLabel={xLabel} yLabel={yLabel} showGrid={!heatmap} showYTicks={showYTicks} />

          <g clipPath={`url(#${clipId})`}>
            <BarsLayer {...scales} bars={bars} />
            <ErrorsLayer {...scales} line={lines.find((line) => line.id === showErrorsFor)} points={points} yDomain={yDomain} />
            <LinesLayer {...scales} lines={lines} xDomain={xDomain} yDomain={yDomain} />
            <PathsLayer {...scales} paths={paths} withHalo={Boolean(heatmap)} />
            <ArrowsLayer {...scales} arrows={arrows} />
          </g>

          <g clipPath={`url(#${pointsClipId})`}>
            <PlotPoints {...scales} points={points} xLabel={xLabel} yLabel={yLabel} canMove={canMove} focusIndex={focusIndex} onPointKeyDown={onPointKeyDown} showYTicks={showYTicks} />
          </g>
        </svg>
      </div>

      <PlotLegend lines={lines} paths={paths} hasAdded={points.some((p) => p.kind === 'added')} />
      {shownHint && <p className="plot-hint">{shownHint}</p>}
    </div>
  );
}
