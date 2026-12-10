// The 3D-only Plotly bundle ships no types. This declares just the parts Surface3D uses.
declare module 'plotly.js-gl3d-dist-min' {
  export type PlotlyApi = {
    react(element: HTMLElement, data: object[], layout?: object, config?: object): Promise<unknown>;
    purge(element: HTMLElement): void;
    toImage(
      element: HTMLElement,
      options: { format: 'png' | 'svg' | 'jpeg' | 'webp'; width: number; height: number; scale?: number },
    ): Promise<string>;
  };
  const Plotly: PlotlyApi;
  export default Plotly;
}
