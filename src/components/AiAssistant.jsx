import { useState, useRef, useEffect } from 'react';
import { Link } from 'react-router-dom';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

const WORKER_URL = 'https://portfolio-ai-proxy.adityahegde712.workers.dev/chat';

const INITIAL_MESSAGES = [
  {
    role: 'user',
    content: 'How did you reduce cloud costs in Sentry?',
  },
  {
    role: 'assistant',
    content:
      '**Sentry** uses a 3-stage cascaded ONNX YOLO11m pipeline on AWS ECS Fargate CPU with modulo frame decimation and Redis caching. Filtering frames before heavier stages cut compute cost by **80–90%** while keeping inference under **50ms**.\n\n[View Sentry Architecture & Diagrams →](/projects/sentry)',
  },
];

const STARTER_CHIPS = [
  'Explain TraceLens GroundingVerifier',
  'Summarize Edge CV experience',
  'What did you build with FastAPI?',
];

export default function AiAssistant() {
  const [messages, setMessages] = useState(INITIAL_MESSAGES);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const scrollRef = useRef(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, loading]);

  async function sendQuery(text) {
    const query = text.trim();
    if (!query || loading) return;

    const nextMessages = [...messages, { role: 'user', content: query }];
    setMessages(nextMessages);
    setInput('');
    setLoading(true);

    try {
      const res = await fetch(WORKER_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: nextMessages.slice(-8),
        }),
      });

      if (!res.ok) {
        const errText = await res.text();
        throw new Error(`HTTP ${res.status}: ${errText || 'Worker unavailable'}`);
      }

      const data = await res.json();
      const reply = data.reply || 'No response returned from the model.';
      setMessages((prev) => [...prev, { role: 'assistant', content: reply }]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `Could not reach the AI proxy (${err.message}). Make sure the Cloudflare Worker script is pasted into \`portfolio-ai-proxy.adityahegde712.workers.dev\` with \`OPENROUTER_KEY\` configured.\n\n[Browse All 28 Projects →](/projects)`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    sendQuery(input);
  }

  return (
    <div className="ai-card" aria-label="Ask Aditya's AI Assistant">
      <div className="ai-header">
        <div className="ai-title">
          <span>Ask Aditya's AI</span>
          <span className="ai-badge">gemma-4-31b-it</span>
        </div>
        <span className="ai-badge">28 Projects Indexed</span>
      </div>

      <div className="ai-messages" ref={scrollRef}>
        {messages.map((m, idx) => (
          <div key={idx} className={`msg ${m.role === 'user' ? 'msg-user' : 'msg-ai'}`}>
            {m.role === 'user' ? (
              m.content
            ) : (
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  a: ({ href = '', children }) =>
                    href.startsWith('/projects') ? (
                      <Link to={href}>{children}</Link>
                    ) : (
                      <a href={href} target="_blank" rel="noopener noreferrer">
                        {children}
                      </a>
                    ),
                }}
              >
                {m.content}
              </ReactMarkdown>
            )}
          </div>
        ))}
        {loading && <div className="msg msg-ai">Thinking across 28 projects…</div>}
      </div>

      <div className="ai-chips">
        {STARTER_CHIPS.map((q) => (
          <button
            key={q}
            type="button"
            className="chip"
            onClick={() => sendQuery(q)}
            disabled={loading}
          >
            {q}
          </button>
        ))}
      </div>

      <form className="ai-input-row" onSubmit={handleSubmit}>
        <input
          className="ai-input"
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about any of the 28 projects, stack, or metrics..."
          disabled={loading}
        />
        <button type="submit" className="btn btn-primary btn-sm" disabled={loading || !input.trim()}>
          {loading ? '…' : 'Ask'}
        </button>
      </form>
    </div>
  );
}
