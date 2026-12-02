import { Component, Fragment, type ErrorInfo, type ReactNode } from 'react';

type Props = {
  children: ReactNode;
  onReset?: () => void;
  resetLabel?: string;
};

type State = {
  hasError: boolean;
  recoveryKey: number;
};

/** Isolates runtime render errors inside an interactive graph or quiz so the lesson stays readable. */
export class PlaygroundErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, recoveryKey: 0 };

  static getDerivedStateFromError(_error?: unknown): Pick<State, 'hasError'> {
    return { hasError: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    if (import.meta.env?.DEV) {
      console.error('Interactive component failed:', error, info);
    }
  }

  clearError = () => {
    if (this.state.hasError) {
      this.setState((prev) => ({ hasError: false, recoveryKey: prev.recoveryKey + 1 }));
    }
  };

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

    return <Fragment key={this.state.recoveryKey}>{this.props.children}</Fragment>;
  }
}
