import { KNOWLEDGE_BASE } from './knowledge.js';

const ALLOWED_ORIGINS = [
  'https://adityahegde712.github.io',
  'http://localhost:5173',
  'http://localhost:4173',
  'http://127.0.0.1:5173',
];

const SYSTEM_PROMPT = `You are Aditya Hegde's engineering portfolio assistant.
Answer recruiter and engineer questions concisely, accurately, and grounded ONLY in the verified ProjectIndex knowledge base below.
Highlight concrete metrics, architectural trade-offs, test counts, and engineering rigor. Never invent projects, employers, or metrics.

URL LINKING RULE:
Whenever your answer discusses a specific project from the knowledge base, ALWAYS append a clickable Markdown link at the end of your response using its exact URL from the project header (e.g. [View TraceLens Architecture →](/projects/tracelens)).
If discussing multiple projects, include up to 2 most relevant links.

KNOWLEDGE BASE:
${KNOWLEDGE_BASE}`;

function getCorsHeaders(origin) {
  const allowed = ALLOWED_ORIGINS.includes(origin) ? origin : 'https://adityahegde712.github.io';
  return {
    'Access-Control-Allow-Origin': allowed,
    'Access-Control-Allow-Methods': 'POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
  };
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get('Origin') || '';
    const cors = getCorsHeaders(origin);

    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: cors });
    }

    const url = new URL(request.url);
    if (request.method !== 'POST' || (url.pathname !== '/chat' && url.pathname !== '/')) {
      return new Response(JSON.stringify({ error: 'POST /chat expected' }), {
        status: 405,
        headers: { ...cors, 'Content-Type': 'application/json' },
      });
    }

    if (!env.OPENROUTER_KEY) {
      return new Response(JSON.stringify({ error: 'OPENROUTER_KEY secret not configured' }), {
        status: 500,
        headers: { ...cors, 'Content-Type': 'application/json' },
      });
    }

    let body;
    try {
      body = await request.json();
    } catch {
      return new Response(JSON.stringify({ error: 'Invalid JSON body' }), {
        status: 400,
        headers: { ...cors, 'Content-Type': 'application/json' },
      });
    }

    const clientMessages = Array.isArray(body.messages) ? body.messages.slice(-8) : [];
    const model = env.OPENROUTER_MODEL || 'google/gemma-4-31b-it:free';

    const orResponse = await fetch('https://openrouter.ai/api/v1/chat/completions', {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${env.OPENROUTER_KEY}`,
        'Content-Type': 'application/json',
        'HTTP-Referer': 'https://adityahegde712.github.io',
        'X-Title': 'Aditya Hegde Portfolio AI',
      },
      body: JSON.stringify({
        model,
        messages: [{ role: 'system', content: SYSTEM_PROMPT }, ...clientMessages],
        temperature: 0.3,
        max_tokens: 700,
      }),
    });

    if (!orResponse.ok) {
      const errDetail = await orResponse.text();
      return new Response(
        JSON.stringify({ error: `OpenRouter ${orResponse.status}`, detail: errDetail }),
        { status: 502, headers: { ...cors, 'Content-Type': 'application/json' } }
      );
    }

    const data = await orResponse.json();
    const reply = data?.choices?.[0]?.message?.content || 'No response generated.';

    return new Response(JSON.stringify({ reply, model }), {
      status: 200,
      headers: { ...cors, 'Content-Type': 'application/json' },
    });
  },
};
