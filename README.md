# adityahegde712.github.io

Personal engineering portfolio for **Aditya Hegde** (Applied AI / ML Engineer), built with React, Vite, and a Cloudflare Worker AI proxy.

Live site: [https://adityahegde712.github.io](https://adityahegde712.github.io)

## Architecture

- **Landing Page (`/`)**: Hero overview, embedded **Ask Aditya's AI** assistant, 4 featured engineering case studies (`TraceLens`, `Sentry`, `StepKit`, `CanvasAggregator`), 6 notable systems (`TRACE`, `MaliceClassifier`, `SimaAI Industrial Safety`, `Autoencoders for Compression`, `LAD-TS`, `LEO Debris Risk Engine`), core competencies, and research publications.
- **28-Project Catalog (`/projects` & `/projects/:slug`)**: Lazy-loaded archive with domain filtering, keyword search, KaTeX math rendering, and Mermaid architecture diagrams sourced from `public/data/projects/*.md`.
- **AI Assistant Proxy (`worker/`)**: Cloudflare Worker (`portfolio-ai-proxy`) fronting OpenRouter (`google/gemma-4-31b-it:free` with automatic `429`/`5xx` fallback to `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`) using full-context grounding across all 28 distilled project profiles.

## Repository Layout

```text
├── .github/workflows/deploy.yml   # GitHub Actions Pages build & deploy
├── public/
│   ├── data/projects/*.md         # Full technical specs for all 28 projects
│   ├── profile.jpg
│   └── resume.pdf                 # Resume PDF served at /resume.pdf
├── src/
│   ├── components/                # Navbar, Footer, AiAssistant
│   ├── data/projects.js           # Project metadata, metrics, and GitHub links
│   ├── pages/                     # HomePage, ProjectsArchivePage, ProjectDetailPage
│   └── styles/theme.css           # Dark/light theme tokens and layout
└── worker/
    ├── index.js                   # Cloudflare Worker request handler & fallback logic
    ├── knowledge.js               # Grounding corpus across 28 projects
    └── wrangler.toml              # Wrangler configuration & observability
```

## Local Development & Deployment

```bash
# Install dependencies
npm install

# Run local dev server
npm run dev

# Build production bundle (includes 404.html SPA fallback for GitHub Pages)
npm run build

# Deploy Cloudflare Worker (requires `npx wrangler login` and `OPENROUTER_KEY` secret)
npm run deploy:worker
```

## Environment Variables

See `.env.example` for required Worker environment keys:

- `OPENROUTER_KEY` (Cloudflare Worker Secret)
- `OPENROUTER_MODEL` (Primary model ID)
- `OPENROUTER_MODEL2` (Fallback model ID on rate-limit or upstream error)
