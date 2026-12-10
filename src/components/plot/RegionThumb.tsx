import { useEffect, useRef } from 'react';
import { classColor } from './colors';
import { useDarkTheme } from './useTheme';

type Props = {
  /** the group for every cell: values[row][column], row 0 at the bottom, as in the big graphs */
  values: number[][];
  label: string;
};

const TINT_ALPHA = 150; // out of 255: stronger than in the big graphs, because a small picture has no points on top

/** A small picture of the regions of one model, without axes. Used to show several models side by side. */
export function RegionThumb({ values, label }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const size = values.length;
  const isDark = useDarkTheme();

  useEffect(() => {
    const context = canvasRef.current?.getContext('2d');
    if (!context || size === 0) return;
    const image = context.createImageData(size, size);
    for (let row = 0; row < size; row++) {
      const rowData = values[row];
      if (!rowData) continue;
      for (let column = 0; column < size; column++) {
        const cell = rowData[column] ?? -1;
        const [r, g, b] = classColor(cell, isDark);
        const offset = ((size - 1 - row) * size + column) * 4; // row 0 is the bottom of the picture
        image.data[offset] = r;
        image.data[offset + 1] = g;
        image.data[offset + 2] = b;
        image.data[offset + 3] = cell >= 0 ? TINT_ALPHA : 0;
      }
    }
    context.putImageData(image, 0, 0);
  }, [values, size, isDark]);

  return (
    <figure className="region-thumb">
      <canvas ref={canvasRef} width={size} height={size} role="img" aria-label={`The regions of ${label}`} />
      <figcaption>{label}</figcaption>
    </figure>
  );
}
