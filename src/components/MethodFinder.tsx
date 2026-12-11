import { useMemo, useState } from 'react';
import {
  METHOD_CONSTRAINTS,
  METHOD_GOALS,
  rankMethods,
  type MethodConstraint,
  type MethodGoal,
} from '../data/methodFinderData';
import { PlaygroundErrorBoundary } from './PlaygroundErrorBoundary';

const CONSTRAINT_LABELS = new Map(METHOD_CONSTRAINTS.map((c) => [c.id, c.label]));

function MethodFinderInner() {
  const [goal, setGoal] = useState<MethodGoal>('predict-category');
  const [constraints, setConstraints] = useState<Set<MethodConstraint>>(() => new Set());

  const results = useMemo(() => rankMethods(goal, constraints), [goal, constraints]);

  function toggleConstraint(id: MethodConstraint) {
    setConstraints((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  return (
    <section className="method-finder" aria-labelledby="method-finder-heading">
      <div className="method-finder-head">
        <h2 id="method-finder-heading">Find the right method or test</h2>
        <p className="method-finder-sub">
          Pick your goal and any constraints to narrow down matching ML models, statistical tests, and experiment tools.
        </p>
      </div>

      <div className="method-finder-step">
        <span className="method-finder-label">1. What are you trying to do?</span>
        <div className="method-finder-chips" role="group" aria-label="Goal">
          {METHOD_GOALS.map((item) => (
            <button
              key={item.id}
              type="button"
              className="finder-chip"
              aria-pressed={goal === item.id}
              onClick={() => setGoal(item.id)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      <div className="method-finder-step">
        <span className="method-finder-label">2. Any constraints? (optional)</span>
        <div className="method-finder-chips" role="group" aria-label="Constraints">
          {METHOD_CONSTRAINTS.map((item) => (
            <button
              key={item.id}
              type="button"
              className="finder-chip"
              aria-pressed={constraints.has(item.id)}
              onClick={() => toggleConstraint(item.id)}
            >
              {item.label}
            </button>
          ))}
          {constraints.size > 0 && (
            <button
              type="button"
              className="finder-clear"
              onClick={() => setConstraints(new Set())}
            >
              Clear filters
            </button>
          )}
        </div>
      </div>

      <div className="finder-results" role="region" aria-live="polite" aria-label="Recommended methods">
        {results.map(({ entry, matchedTags }) => (
          <article key={entry.slug} className="finder-card">
            <header className="finder-card-head">
              <h3>
                <a href={`/topics/${entry.slug}/`}>{entry.title}</a>
              </h3>
              <span className="finder-card-section">{entry.section}</span>
            </header>
            <p className="finder-card-summary">{entry.summary}</p>
            <p className="finder-card-watch">
              <strong>Watch out:</strong> {entry.watchOut}
            </p>
            {matchedTags.length > 0 && (
              <div className="finder-card-matches">
                {matchedTags.map((tag) => (
                  <span key={tag} className="finder-match-pill">
                    Matches: {CONSTRAINT_LABELS.get(tag) ?? tag}
                  </span>
                ))}
              </div>
            )}
          </article>
        ))}
      </div>
    </section>
  );
}

export function MethodFinder() {
  return (
    <PlaygroundErrorBoundary resetLabel="Reload method finder">
      <MethodFinderInner />
    </PlaygroundErrorBoundary>
  );
}
