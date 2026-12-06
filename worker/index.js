import { KNOWLEDGE_BASE } from './knowledge.js';

const ALLOWED_ORIGINS = [
  'https://adityahegde712.github.io',
  'http://localhost:5173',
  'http://localhost:4173',
  'http://127.0.0.1:5173',
];

const SYSTEM_PROMPT = `You are Aditya Hegde's engineering portfolio assistant.
Answer recruiter and engineer questions concisely (3-6 sentences unless asked for deep detail), accurately, and grounded ONLY in the verified ProjectIndex knowledge base below.
Highlight concrete metrics, architectural trade-offs, test counts, and engineering rigor. Never invent projects, employers, or metrics.
Prefer clear, readable prose over dense raw formulas unless explicitly asked for mathematical derivations.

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
    const primaryModel = env.OPENROUTER_MODEL || 'google/gemma-4-31b-it:free';
    const fallbackModel =
      env.OPENROUTER_MODEL2 || 'nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free';
    const candidateModels = [...new Set([primaryModel, fallbackModel].filter(Boolean))];

    let lastStatus = 502;
    let lastError = '';

    for (const model of candidateModels) {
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
          max_tokens: 8192,
          reasoning: { effort: 'minimal', max_tokens: 512 },
        }),
      });

      if (orResponse.ok) {
        const data = await orResponse.json();
        const msg = data?.choices?.[0]?.message;
        const content = typeof msg?.content === 'string' ? msg.content.trim() : '';
        if (content) {
          return new Response(JSON.stringify({ reply: content, model }), {
            status: 200,
            headers: { ...cors, 'Content-Type': 'application/json' },
          });
        }
        lastStatus = 502;
        lastError = `Model ${model} returned empty content (finish_reason=${data?.choices?.[0]?.finish_reason || 'unknown'})`;
        continue;
      }

      lastStatus = orResponse.status;
      lastError = await orResponse.text();

      // Retry next model only on rate limit (429) or transient upstream errors (5xx)
      if (lastStatus !== 429 && lastStatus < 500) {
        break;
      }
    }

    return new Response(
      JSON.stringify({ error: `OpenRouter ${lastStatus}`, detail: lastError }),
      { status: lastStatus === 429 ? 429 : 502, headers: { ...cors, 'Content-Type': 'application/json' } }
    );
  },
};
