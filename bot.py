import os
import re
import json
import time
import logging
import threading
import traceback
import contextlib
import io
from datetime import datetime, timezone
from pathlib import Path

import requests
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
import uvicorn

# ---------------- Config ----------------
BOT_TOKEN = os.environ["BOT_TOKEN"]
LLM_API_KEY = os.environ["LLM_API_KEY"]
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
MODEL_NAME = os.environ.get("MODEL_NAME", "gemini-3.5-flash")
FALLBACK_MODEL_NAME = os.environ.get("FALLBACK_MODEL_NAME", "gemini-3-flash-preview")
BASE_URL = os.environ["BASE_URL"].rstrip("/")
LOG_PATH = Path(os.environ.get("LOG_PATH", "run.jsonl"))
QUESTION_BUDGET_SECONDS = 210
MAX_TOOL_STEPS = 12
HISTORY_TURNS = 20

TELEGRAM_API = f"https://api.telegram.org/bot{BOT_TOKEN}"

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("databot")

app = FastAPI()
_log_lock = threading.Lock()


def write_log(entry: dict):
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(), **entry}
    with _log_lock:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


@app.get("/health")
def health():
    return {"ok": True, "time": datetime.now(timezone.utc).isoformat()}


@app.get("/run.jsonl")
def run_log():
    if not LOG_PATH.exists():
        return PlainTextResponse("", media_type="text/plain")
    return PlainTextResponse(LOG_PATH.read_text(encoding="utf-8"), media_type="text/plain")


# ---------------- Tool: run_python ----------------
def run_python(code: str, ns: dict) -> str:
    stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout):
            exec(code, ns)
    except Exception:
        stdout.write("\n" + traceback.format_exc())
    out = stdout.getvalue()
    if len(out) > 8000:
        out = out[-8000:]
    return out


TOOLS = [{
    "type": "function",
    "function": {
        "name": "run_python",
        "description": (
            "Execute Python code server-side (pandas, numpy, requests, bs4, "
            "openpyxl available). Returns captured stdout (last 8000 chars). "
            "Use print() to see results. State persists across calls within "
            "the same question."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute"}
            },
            "required": ["code"],
        },
    },
}]

SYSTEM_PROMPT = """You are a data-analyst agent replying to Telegram messages.

Rules:
1. Answer the LATEST message; earlier messages in this conversation are context (multi-turn conversations happen).
2. Use the run_python tool to fetch and compute — never guess a number you can compute. For published statistics where fetching fails after retrying, answer from your best knowledge.
3. Your final reply must be ONLY a single JSON object — no prose, no markdown code fences, no explanation before or after. Use the placeholder "PLACEHOLDER" for log_url; it will be substituted automatically.
4. Match the requested "answer" shape EXACTLY as the question specifies (keys, nesting, string vs number). Never add extra keys beyond what's asked.
5. If the message is only setup/context (e.g. "I will send data next"), still reply with a small JSON acknowledgement in the same {"answer": ..., "log_url": "PLACEHOLDER"} shape — every message needs a reply.
6. You have limited time. Work efficiently — don't over-explore.
"""


def extract_json(text: str) -> dict:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start == -1:
        return {"answer": text.strip()}
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:i + 1]
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict) and "answer" in parsed:
                        return parsed
                    return {"answer": parsed}
                except json.JSONDecodeError:
                    break
    return {"answer": text.strip()}


def _call_llm_once(model, messages, tools, retries):
    payload = {"model": model, "messages": messages}
    if tools:
        payload["tools"] = tools
    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.post(
                f"{LLM_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {LLM_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=60,
            )
            if resp.status_code >= 500:
                last_err = f"{resp.status_code} Server Error: {resp.text[:500]}"
                time.sleep(2 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"{resp.status_code} Client Error: {resp.text[:1000]}")
            return resp.json()["choices"][0]["message"]
        except requests.exceptions.RequestException as e:
            last_err = str(e)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"model={model} failed after {retries} attempts: {last_err}")


def call_llm(messages, tools=None, retries=2):
    try:
        return _call_llm_once(MODEL_NAME, messages, tools, retries)
    except Exception as primary_err:
        if FALLBACK_MODEL_NAME and FALLBACK_MODEL_NAME != MODEL_NAME:
            try:
                return _call_llm_once(FALLBACK_MODEL_NAME, messages, tools, retries)
            except Exception as fallback_err:
                raise RuntimeError(
                    f"primary error: {primary_err}; fallback error: {fallback_err}"
                )
        raise


def agent_reply(chat_id: int, history: list, user_text: str) -> str:
    deadline = time.time() + QUESTION_BUDGET_SECONDS
    ns = {}
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [
        {"role": "user", "content": user_text}
    ]
    write_log({"chat_id": chat_id, "step": "incoming_message", "text": user_text})

    final_text = None
    for step_idx in range(MAX_TOOL_STEPS):
        on_last_step = step_idx == MAX_TOOL_STEPS - 1
        allow_tools = (time.time() < deadline) and not on_last_step
        if on_last_step:
            messages.append({
                "role": "user",
                "content": "You are almost out of tool-call attempts. Answer NOW with only the final JSON object, using your best available knowledge if you couldn't fully verify it — do not call any more tools.",
            })
        try:
            msg = call_llm(messages, tools=TOOLS if allow_tools else None)
        except Exception as e:
            write_log({"chat_id": chat_id, "step": "llm_error", "error": str(e)})
            final_text = json.dumps({"answer": "internal error", "log_url": "PLACEHOLDER"})
            break

        tool_calls = msg.get("tool_calls")
        if tool_calls and allow_tools:
            messages.append({
                "role": "assistant",
                "content": msg.get("content"),
                "tool_calls": tool_calls,
            })
            for tc in tool_calls:
                if tc["function"]["name"] == "run_python":
                    try:
                        args = json.loads(tc["function"]["arguments"])
                    except Exception:
                        args = {"code": ""}
                    code = args.get("code", "")
                    write_log({"chat_id": chat_id, "step": "tool_call", "command": code})
                    output = run_python(code, ns)
                    write_log({"chat_id": chat_id, "step": "tool_output", "output": output})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": output,
                    })
                else:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": "unknown tool",
                    })
            continue
        else:
            final_text = msg.get("content") or ""
            break

    if final_text is None:
        final_text = json.dumps({"answer": "internal error", "log_url": "PLACEHOLDER"})

    parsed = extract_json(final_text)
    if "answer" not in parsed:
        parsed = {"answer": parsed}
    parsed["log_url"] = f"{BASE_URL}/run.jsonl"

    write_log({"chat_id": chat_id, "step": "final_reply", "output": json.dumps(parsed, ensure_ascii=False)})

    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)})
    if len(history) > HISTORY_TURNS * 2:
        del history[: len(history) - HISTORY_TURNS * 2]

    return json.dumps(parsed, ensure_ascii=False)


# ---------------- Telegram long polling ----------------
def send_message(chat_id: int, text: str):
    try:
        requests.post(f"{TELEGRAM_API}/sendMessage", json={"chat_id": chat_id, "text": text}, timeout=30)
    except Exception:
        log.exception("send_message failed")


chat_histories = {}
chat_locks = {}
chat_locks_guard = threading.Lock()


def get_chat_lock(chat_id):
    with chat_locks_guard:
        if chat_id not in chat_locks:
            chat_locks[chat_id] = threading.Lock()
        return chat_locks[chat_id]


def handle_update(update: dict):
    msg = update.get("message")
    if not msg or "text" not in msg:
        return
    chat_id = msg["chat"]["id"]
    text = msg["text"]
    lock = get_chat_lock(chat_id)
    with lock:  # serialize per-chat so multi-turn order is preserved
        history = chat_histories.setdefault(chat_id, [])
        try:
            reply = agent_reply(chat_id, history, text)
        except Exception:
            log.exception("agent_reply crashed")
            reply = json.dumps({"answer": "internal error", "log_url": f"{BASE_URL}/run.jsonl"})
        send_message(chat_id, reply)


def telegram_poll_loop():
    offset = None
    while True:
        try:
            params = {"timeout": 50}
            if offset is not None:
                params["offset"] = offset
            resp = requests.get(f"{TELEGRAM_API}/getUpdates", params=params, timeout=60)
            resp.raise_for_status()
            result = resp.json().get("result", [])
            for update in result:
                offset = update["update_id"] + 1
                threading.Thread(target=handle_update, args=(update,), daemon=True).start()
        except Exception:
            log.exception("poll loop error")
            time.sleep(5)


def keepalive_loop():
    while True:
        time.sleep(600)
        try:
            requests.get(f"{BASE_URL}/health", timeout=30)
        except Exception:
            pass


@app.on_event("startup")
def startup():
    threading.Thread(target=telegram_poll_loop, daemon=True).start()
    threading.Thread(target=keepalive_loop, daemon=True).start()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
