import { Component, Fragment, type ReactNode } from 'react';

type Props = {
  children: ReactNode;
  /** Called before the content is shown again, for a parent that keeps its own state. */
  onReset?: () => void;
  resetLabel?: string;
};

type State = {
  hasError: boolean;
  recoveryKey: number;
};

/**
 * Keeps an error in an interactive graph or quiz inside its own box, so the rest of the lesson stays readable.
 * React 19 already logs the caught error to the console, so this component does not log it again.
 */
export class PlaygroundErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, recoveryKey: 0 };

  static getDerivedStateFromError(_error?: unknown): Pick<State, 'hasError'> {
    return { hasError: true };
  }

  handleRecover = () => {
    this.props.onReset?.();
    this.setState((prev) => ({ hasError: false, recoveryKey: prev.recoveryKey + 1 }));
  };

  render() {
    if (this.state.hasError) {
      const label = this.props.resetLabel ?? 'Try again';
      return (
        <div className="playground-error" role="alert">
          <p className="playground-error-title">This interactive view ran into a problem.</p>
          <p className="playground-error-note">
            The lesson text, math and code on the page still work. You can reset this view to try again.
          </p>
          <button type="button" onClick={this.handleRecover}>
            {label}
          </button>
        </div>
      );
    }

    // A new key remounts the content, so it starts again from its first state.
    return <Fragment key={this.state.recoveryKey}>{this.props.children}</Fragment>;
  }
}
