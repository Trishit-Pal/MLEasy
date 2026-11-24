import type { PointShape } from './plotTypes';

export const POINT_RADIUS = 5.5;

/** One point of a 2D graph, drawn in one of seven shapes. */
export function Mark({ shape, cx, cy }: { shape: PointShape; cx: number; cy: number }) {
  const r = POINT_RADIUS;
  switch (shape) {
    case 'diamond':
      return <rect className="plot-mark" x={cx - r} y={cy - r} width={r * 2} height={r * 2} transform={`rotate(45 ${cx} ${cy})`} />;
    case 'square':
      return <rect className="plot-mark" x={cx - r} y={cy - r} width={r * 2} height={r * 2} />;
    case 'triangle':
      return <polygon className="plot-mark" points={`${cx},${cy - r * 1.25} ${cx - r * 1.15},${cy + r * 0.85} ${cx + r * 1.15},${cy + r * 0.85}`} />;
    case 'triangle-down':
      return <polygon className="plot-mark" points={`${cx},${cy + r * 1.25} ${cx - r * 1.15},${cy - r * 0.85} ${cx + r * 1.15},${cy - r * 0.85}`} />;
    case 'star': {
      // five long points and five short ones, starting at the top
      const corners = Array.from({ length: 10 }, (_, i) => {
        const reach = i % 2 === 0 ? r * 1.5 : r * 0.62;
        const angle = (Math.PI * i) / 5 - Math.PI / 2;
        return `${(cx + reach * Math.cos(angle)).toFixed(2)},${(cy + reach * Math.sin(angle)).toFixed(2)}`;
      });
      return <polygon className="plot-mark" points={corners.join(' ')} />;
    }
    case 'cross':
      return (
        <path
          className="plot-mark plot-mark--cross"
          d={`M${cx - r},${cy - r} L${cx + r},${cy + r} M${cx - r},${cy + r} L${cx + r},${cy - r}`}
        />
      );
    default:
      return <circle className="plot-mark" cx={cx} cy={cy} r={r} />;
  }
}
