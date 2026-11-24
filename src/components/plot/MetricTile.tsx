/** One number of a model, with its name and a short line that says what it means. Tiles sit in a `.metric-tiles` row. */
export function MetricTile({ name, value, meaning }: { name: string; value: string; meaning: string }) {
  return (
    <div className="metric-tile">
      <span className="metric-name">{name}</span>
      <span className="metric-value">{value}</span>
      <span className="metric-meaning">{meaning}</span>
    </div>
  );
}
