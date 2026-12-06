import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { CATEGORIES, PROJECTS } from '../data/projects';

export default function ProjectsArchivePage() {
  const [category, setCategory] = useState('All');
  const [query, setQuery] = useState('');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return PROJECTS.filter((p) => {
      const catMatch = category === 'All' || p.category === category;
      if (!catMatch) return false;
      if (!q) return true;
      return (
        p.title.toLowerCase().includes(q) ||
        p.summary.toLowerCase().includes(q) ||
        p.tags.some((t) => t.toLowerCase().includes(q))
      );
    });
  }, [category, query]);

  return (
    <main className="section" style={{ borderBottom: 'none' }}>
      <div className="container">
        <div className="section-head">
          <Link to="/" className="detail-back">
            ← Back to Home
          </Link>
          <h1 className="section-title">All {PROJECTS.length} Engineering Projects</h1>
          <p className="section-sub">
            Complete technical catalog from ProjectIndex. Select any project to view its full
            architecture specification, benchmarks, and Mermaid diagrams.
          </p>
        </div>

        <div className="archive-controls">
          <div className="filter-pills" role="tablist" aria-label="Filter projects by domain">
            {CATEGORIES.map((cat) => (
              <button
                key={cat}
                type="button"
                className={`filter-pill ${category === cat ? 'active' : ''}`}
                onClick={() => setCategory(cat)}
              >
                {cat}
              </button>
            ))}
          </div>
          <input
            type="search"
            className="search-input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by title, stack, or keyword..."
            aria-label="Search projects"
          />
        </div>

        <div className="notable-grid">
          {filtered.map((p) => (
            <article key={p.slug} className="notable-card">
              <div className="notable-meta">{p.metric}</div>
              <h2 className="notable-title">{p.title}</h2>
              <p className="notable-desc">{p.summary}</p>
              <div className="tags" style={{ marginTop: '4px' }}>
                {p.tags.slice(0, 4).map((t) => (
                  <span key={t} className="tag">
                    {t}
                  </span>
                ))}
              </div>
              <div className="card-actions" style={{ marginTop: 'auto' }}>
                <Link to={`/projects/${p.slug}`} className="card-deep-link">
                  Full Spec →
                </Link>
                <div className="card-ext-links">
                  {p.liveUrl && (
                    <a href={p.liveUrl} target="_blank" rel="noopener noreferrer">
                      {p.liveLabel || 'Link'} ↗
                    </a>
                  )}
                  <a href={p.github} target="_blank" rel="noopener noreferrer">
                    GitHub ↗
                  </a>
                </div>
              </div>
            </article>
          ))}
        </div>

        {filtered.length === 0 && (
          <p style={{ color: 'var(--text-muted)', marginTop: '24px' }}>
            No projects matched "{query}". Try clearing the search filter.
          </p>
        )}
      </div>
    </main>
  );
}
