import os
import time
from collections import defaultdict, deque

import requests
from bottle import Bottle, request, response

app = Bottle()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

# Basic in-memory rate limit: 12 requests per IP per minute.
request_log = defaultdict(deque)
RATE_LIMIT = 12
WINDOW_SECONDS = 60


def json_response(data, status=200):
    response.content_type = "application/json; charset=utf-8"
    response.status = status
    return data


def client_ip():
    # For a simple hosted prototype. A production deployment should configure
    # trusted proxy handling rather than trusting arbitrary forwarded headers.
    return request.environ.get("REMOTE_ADDR", "unknown")


@app.hook("after_request")
def add_cors_headers():
    response.set_header("Access-Control-Allow-Origin", "*")
    response.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    response.set_header("Access-Control-Allow-Headers", "Content-Type")


@app.route("/<path:path>", method="OPTIONS")
def options(path):
    return json_response({"ok": True})


@app.get("/")
def home():
    return json_response({
        "service": "TRIVO AI Backend",
        "status": "online",
        "version": "2.0"
    })


@app.get("/health")
def health():
    return json_response({
        "status": "ok",
        "api_key_configured": bool(GEMINI_API_KEY)
    })


@app.post("/chat")
def chat():
    if not GEMINI_API_KEY:
        return json_response({
            "error": "Backend is missing GEMINI_API_KEY. Add it as a server environment variable."
        }, 503)

    ip = client_ip()
    now = time.time()
    bucket = request_log[ip]
    while bucket and now - bucket[0] > WINDOW_SECONDS:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT:
        return json_response({"error": "Too many requests. Please wait a minute."}, 429)
    bucket.append(now)

    body = request.json or {}
    message = str(body.get("message", "")).strip()
    history = body.get("history", [])

    if not message:
        return json_response({"error": "Message is required."}, 400)
    if len(message) > 8000:
        return json_response({"error": "Message is too long (maximum 8000 characters)."}, 400)

    contents = []
    if isinstance(history, list):
        # Accept only a small, sanitized conversation history.
        for item in history[-10:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            text = str(item.get("text", "")).strip()
            if role in ("user", "model") and text:
                contents.append({
                    "role": role,
                    "parts": [{"text": text[:4000]}]
                })

    contents.append({"role": "user", "parts": [{"text": message}]})

    payload = {
        "contents": contents,
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 2048
        }
    }

    try:
        result = requests.post(
            GEMINI_URL,
            params={"key": GEMINI_API_KEY},
            json=payload,
            timeout=60
        )
        if result.status_code != 200:
            try:
                detail = result.json().get("error", {}).get("message", "AI provider error")
            except Exception:
                detail = "AI provider error"
            return json_response({"error": detail}, 502)

        data = result.json()
        candidates = data.get("candidates", [])
        parts = (
            candidates[0].get("content", {}).get("parts", [])
            if candidates else []
        )
        answer = "\n".join(
            part.get("text", "") for part in parts if isinstance(part, dict)
        ).strip()

        if not answer:
            return json_response({"error": "The AI returned an empty response."}, 502)

        return json_response({"reply": answer})

    except requests.Timeout:
        return json_response({"error": "AI request timed out. Please try again."}, 504)
    except requests.RequestException:
        return json_response({"error": "Could not connect to the AI service."}, 502)
    except Exception:
        return json_response({"error": "Unexpected backend error."}, 500)


if __name__ == "__main__":
    from bottle import run
    run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
