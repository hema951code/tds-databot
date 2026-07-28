# Data-Analyst Telegram Bot

A Telegram bot that answers data-analysis questions using an LLM (via OpenRouter)
with a `run_python` tool for fetching/computing real numbers, and replies with
exactly one JSON object: `{"answer": ..., "log_url": "https://<host>/run.jsonl"}`.

## Setup

1. Get a Telegram bot token from [@BotFather](https://t.me/BotFather) (`/newbot`,
   pick a username ending in `bot`).
2. Get a free API key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
   (no credit card required). We default to `gemini-2.5-flash`, which is on
   Google's free tier (10 requests/min, 250/day) and supports function calling —
   strong enough to avoid the wrong-answer trap cheap models fall into on
   real-world statistics questions.
3. Copy `.env.example` to `.env` and fill in `BOT_TOKEN`, `LLM_API_KEY`, and
   `BASE_URL` (your deployed host URL, filled in after deploying).

## Run locally

```bash
pip install -r requirements.txt
export BOT_TOKEN=...
export LLM_API_KEY=...
export BASE_URL=http://localhost:8000
uvicorn bot:app --host 0.0.0.0 --port 8000
```

## Deploy on Render (free tier)

1. Push this repo to a public GitHub repository.
2. On [render.com](https://render.com), create a new **Web Service** from the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn bot:app --host 0.0.0.0 --port $PORT`
5. Add environment variables: `BOT_TOKEN`, `LLM_API_KEY`, `LLM_BASE_URL`,
   `MODEL_NAME`, and `BASE_URL` (set this to your Render URL once you know it,
   e.g. `https://your-service.onrender.com`).
6. After the first deploy, if you change `BASE_URL` (or any env var), trigger
   a manual redeploy — Render does not restart automatically on env var changes.

Verify:

```bash
curl https://<your-host>/health
wget https://<your-host>/run.jsonl
```

## Testing

Message your own bot on Telegram with a data-analysis question and confirm
you get back a single clean JSON reply. Try a multi-turn exchange too (send
a setup message, then the real question) to confirm both get replies.
