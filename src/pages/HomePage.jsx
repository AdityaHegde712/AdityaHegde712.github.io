import { Link } from 'react-router-dom';
import AiAssistant from '../components/AiAssistant';
import { PROJECTS } from '../data/projects';

export default function HomePage() {
  const featured = PROJECTS.filter((p) => p.tier === 'featured');
  const notable = PROJECTS.filter((p) => p.tier === 'notable');

  return (
    <main id="top">
      {/* Hero */}
      <section className="hero">
        <div className="container">
          <div className="hero-intro">
            <img className="hero-avatar" src="/profile.jpg" alt="Aditya Hegde headshot" />
            <div>
              <div className="status-pill">
                <span className="status-dot" />
                MS AI @ SJSU • Open to Applied AI / ML Roles
              </div>
              <h1 className="hero-name">Aditya Hegde</h1>
              <div className="hero-role">Applied AI / ML Engineer</div>
              <div className="hero-strengths">
                Production AI • Agentic Systems • Computer Vision
              </div>
              <p className="hero-bio">
                Early-career software and applied AI systems engineer building reliable backend
                services, bounded agentic runtimes, and empirical ML pipelines across 28 public
                codebases. Focused on safe, observable execution.
              </p>
              <div className="hero-ctas">
                <a href="#featured" className="btn btn-primary">
                  View Featured Work
                </a>
                <Link to="/projects" className="btn btn-outline">
                  Explore All 28 Projects →
                </Link>
              </div>
              <div className="hero-meta-links">
                <a href="https://github.com/AdityaHegde712" target="_blank" rel="noopener noreferrer">
                  GitHub ↗
                </a>
                <a
                  href="https://www.linkedin.com/in/aditya-hegde712/"
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  LinkedIn ↗
                </a>
                <a href="mailto:adityahegde712@gmail.com">Email ↗</a>
              </div>
            </div>
          </div>

          <AiAssistant />
        </div>
      </section>

      {/* Featured 4 */}
      <section className="section" id="featured">
        <div className="container">
          <div className="section-head">
            <h2 className="section-title">Engineering Highlights</h2>
            <p className="section-sub">
              Four flagship systems spanning bounded agentic runtimes, cloud CV inference,
              full-stack publishing, and shipped browser tooling.
            </p>
          </div>

          <div className="featured-grid">
            {featured.map((p) => (
              <article key={p.slug} className="project-card">
                <div className="card-top">
                  <h3 className="card-title">{p.title}</h3>
                  <span className="card-metric">{p.metric}</span>
                </div>
                <p className="card-desc">{p.summary}</p>
                {p.architecture && <div className="card-arch">{p.architecture}</div>}
                <div className="tags">
                  {p.tags.map((t) => (
                    <span key={t} className="tag">
                      {t}
                    </span>
                  ))}
                </div>
                <div className="card-actions">
                  <Link to={`/projects/${p.slug}`} className="card-deep-link">
                    Full Architecture →
                  </Link>
                  <div className="card-ext-links">
                    {p.liveUrl && (
                      <a href={p.liveUrl} target="_blank" rel="noopener noreferrer">
                        {p.liveLabel || 'Live'} ↗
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
        </div>
      </section>

      {/* Other Notable Work (All 6) */}
      <section className="section" id="notable">
        <div className="container">
          <div className="section-head">
            <h2 className="section-title">Other Notable Work</h2>
            <p className="section-sub">
              Additional systems across V2X middleware, shell security, edge ML, streaming codecs,
              CPS research, and GPU data engineering.
            </p>
          </div>

          <div className="notable-grid">
            {notable.map((p) => (
              <Link key={p.slug} to={`/projects/${p.slug}`} className="notable-card">
                <div className="notable-meta">{p.metric}</div>
                <h3 className="notable-title">{p.title}</h3>
                <p className="notable-desc">{p.summary}</p>
              </Link>
            ))}
          </div>

          <div className="archive-banner">
            <div>
              <strong>Looking for the complete engineering catalog?</strong>
              <div style={{ fontSize: '0.88rem', color: 'var(--text-secondary)' }}>
                Browse all 28 projects with full technical specs, benchmarks, and rendered Mermaid
                architecture diagrams.
              </div>
            </div>
            <Link to="/projects" className="btn btn-primary btn-sm">
              Look at All 28 Projects →
            </Link>
          </div>
        </div>
      </section>

      {/* Core Competencies */}
      <section className="section" id="skills">
        <div className="container">
          <div className="section-head">
            <h2 className="section-title">Core Competencies</h2>
          </div>
          <div className="skills-grid">
            <div className="skill-box">
              <h3>AI / ML &amp; Agentic Systems</h3>
              <div className="tags">
                <span className="tag">PyTorch</span>
                <span className="tag">ONNX Runtime</span>
                <span className="tag">Bounded ReAct</span>
                <span className="tag">YOLOv8/11</span>
                <span className="tag">OpenRouter / Ollama</span>
                <span className="tag">Scikit-Learn</span>
              </div>
            </div>
            <div className="skill-box">
              <h3>Backend, Cloud &amp; Data</h3>
              <div className="tags">
                <span className="tag">Python</span>
                <span className="tag">FastAPI</span>
                <span className="tag">PostgreSQL</span>
                <span className="tag">AWS ECS / S3</span>
                <span className="tag">Redis</span>
                <span className="tag">Docker / Terraform</span>
              </div>
            </div>
            <div className="skill-box">
              <h3>Frontend &amp; Verification</h3>
              <div className="tags">
                <span className="tag">TypeScript</span>
                <span className="tag">React 19</span>
                <span className="tag">Next.js 15</span>
                <span className="tag">Vite</span>
                <span className="tag">Pytest / Vitest</span>
                <span className="tag">Playwright</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Research & Publications */}
      <section className="section" id="research">
        <div className="container">
          <div className="section-head">
            <h2 className="section-title">Research &amp; Publications</h2>
          </div>
          <div className="research-grid">
            <div className="pub-card">
              <div className="pub-venue">NAIRR Grant • MicoSys Lab @ SJSU</div>
              <div className="pub-title">LAD-TS: Cyber-Physical Sensor Attack Inversion</div>
              <p className="pub-desc">
                CausalTCN surrogates + ADMM trend filtering on TACC Vista H200 with Dr. Saptarshi
                Sengupta's lab (0% physical bound violations).
              </p>
              <a
                className="pub-link"
                href="https://sites.google.com/view/micosyslab/"
                target="_blank"
                rel="noopener noreferrer"
              >
                MicoSys Lab ↗
              </a>
            </div>
            <div className="pub-card">
              <div className="pub-venue">IEEE ICEPES 2024 • Peer-Reviewed</div>
              <div className="pub-title">Machine Learning-Based Space Risk Management</div>
              <p className="pub-desc">
                ML models for orbital debris conjunction assessment and space situational awareness.
              </p>
              <a
                className="pub-link"
                href="https://ieeexplore.ieee.org/document/10653497"
                target="_blank"
                rel="noopener noreferrer"
              >
                IEEE Xplore ↗
              </a>
            </div>
            <div className="pub-card">
              <div className="pub-venue">Springer ICETSS 2024 • Peer-Reviewed</div>
              <div className="pub-title">Deep Learning Based Dementia Detection on MRI Data</div>
              <p className="pub-desc">
                Deep learning architectures for early-stage neuroimaging classification.
              </p>
              <a
                className="pub-link"
                href="https://link.springer.com/chapter/10.1007/978-3-032-11488-4_15"
                target="_blank"
                rel="noopener noreferrer"
              >
                SpringerLink ↗
              </a>
            </div>
          </div>
        </div>
      </section>
    </main>
  );
}
