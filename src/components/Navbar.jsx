import { Link, useLocation } from 'react-router-dom';

export default function Navbar({ theme, onToggleTheme }) {
  const { pathname } = useLocation();
  const isHome = pathname === '/';

  return (
    <header className="nav">
      <div className="container nav-inner">
        <Link to="/" className="brand">
          aditya<span>.hegde</span>
        </Link>
        <nav className="nav-links" aria-label="Main navigation">
          {isHome ? (
            <>
              <a href="#featured">Featured</a>
              <a href="#notable">Notable Work</a>
              <a href="#skills">Skills</a>
              <a href="#research">Research</a>
            </>
          ) : (
            <Link to="/">Home</Link>
          )}
          <Link to="/projects" className="nav-archive">
            All 28 Projects →
          </Link>
        </nav>
        <div className="nav-actions">
          <a
            href="/resume.pdf"
            target="_blank"
            rel="noopener noreferrer"
            className="btn btn-outline btn-sm"
          >
            Resume
          </a>
          <button
            type="button"
            className="btn-icon"
            onClick={onToggleTheme}
            aria-label="Toggle dark or light theme"
            title="Toggle Dark/Light"
          >
            {theme === 'dark' ? '☀️' : '🌙'}
          </button>
        </div>
      </div>
    </header>
  );
}
