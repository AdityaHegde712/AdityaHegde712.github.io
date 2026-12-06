import { useEffect, useId, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import mermaid from 'mermaid';
import { PROJECTS } from '../data/projects';

function MermaidBlock({ chart }) {
  const [svg, setSvg] = useState('');
  const [failed, setFailed] = useState(false);
  const rawId = useId().replace(/:/g, '');

  useEffect(() => {
    let active = true;
    const isDark = document.documentElement.getAttribute('data-theme') !== 'light';
    mermaid.initialize({
      startOnLoad: false,
      theme: isDark ? 'dark' : 'default',
      securityLevel: 'loose',
    });

    mermaid
      .render(`m-${rawId}`, chart)
      .then(({ svg: rendered }) => {
        if (active) setSvg(rendered);
      })
      .catch(() => {
        if (active) setFailed(true);
      });

    return () => {
      active = false;
    };
  }, [chart, rawId]);

  if (failed) {
    return (
      <pre>
        <code>{chart}</code>
      </pre>
    );
  }

  return (
    <div
      className="mermaid-box"
      dangerouslySetInnerHTML={{ __html: svg || '<span>Rendering diagram…</span>' }}
    />
  );
}

export default function ProjectDetailPage() {
  const { slug } = useParams();
  const project = PROJECTS.find((p) => p.slug === slug);
  const [markdown, setMarkdown] = useState('');
  const [status, setStatus] = useState('loading');

  useEffect(() => {
    window.scrollTo(0, 0);
    setStatus('loading');
    fetch(`/data/projects/${slug}.md`)
      .then((res) => {
        if (!res.ok) throw new Error('Profile not found');
        return res.text();
      })
      .then((text) => {
        setMarkdown(text);
        setStatus('ready');
      })
      .catch(() => setStatus('error'));
  }, [slug]);

  return (
    <main className="container">
      <div className="detail-header">
        <Link to="/projects" className="detail-back">
          ← All 28 Projects
        </Link>
        {project ? (
          <>
            <div className="card-top" style={{ alignItems: 'center', marginBottom: '10px' }}>
              <h1 className="section-title">{project.title}</h1>
              <span className="card-metric">{project.metric}</span>
            </div>
            <p className="section-sub" style={{ marginBottom: '14px' }}>
              {project.summary}
            </p>
            <div className="hero-ctas" style={{ marginBottom: 0 }}>
              <a
                href={project.github}
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn-primary btn-sm"
              >
                View on GitHub ↗
              </a>
              {project.liveUrl && (
                <a
                  href={project.liveUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn-outline btn-sm"
                >
                  {project.liveLabel || 'External Link'} ↗
                </a>
              )}
              <Link to="/" className="btn btn-outline btn-sm">
                Back to Home
              </Link>
            </div>
          </>
        ) : (
          <h1 className="section-title">Project Specification</h1>
        )}
      </div>

      {status === 'loading' && (
        <p style={{ color: 'var(--text-muted)', padding: '24px 0' }}>
          Loading comprehensive project specification…
        </p>
      )}

      {status === 'error' && (
        <div style={{ padding: '24px 0' }}>
          <p style={{ color: 'var(--text-secondary)', marginBottom: '16px' }}>
            Could not load specification for <code>{slug}</code>.
          </p>
          <Link to="/projects" className="btn btn-outline btn-sm">
            Return to All 28 Projects
          </Link>
        </div>
      )}

      {status === 'ready' && (
        <article className="markdown-body">
          <ReactMarkdown
            remarkPlugins={[remarkGfm, remarkMath]}
            rehypePlugins={[rehypeKatex]}
            components={{
              code({ className, children, ...props }) {
                const match = /language-(\w+)/.exec(className || '');
                if (match && match[1] === 'mermaid') {
                  return <MermaidBlock chart={String(children).replace(/\n$/, '')} />;
                }
                return (
                  <code className={className} {...props}>
                    {children}
                  </code>
                );
              },
            }}
          >
            {markdown}
          </ReactMarkdown>
        </article>
      )}
    </main>
  );
}
