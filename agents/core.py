"""All three agents — emoji selection, clue generation, guess judgement.

Calls the Gemini REST API directly over HTTPS (no google-genai SDK) to avoid
its heavy, mostly-unused transitive dependency tree (google-auth, cryptography,
the bundled agent-orchestration client, etc.) — this app only ever needs a
single generateContent call per turn.
Prompts are inlined strings (no disk I/O per call).
"""

import json
import os
import re
import random
import time
import unicodedata

import requests
from dotenv import load_dotenv

load_dotenv()

# ── LLM singleton ─────────────────────────────────────────────────────────
_MODEL    = "gemini-2.5-flash"
_API_KEY  = os.getenv("GOOGLE_API_KEY", "")
_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

_CLUE_CFG  = {"temperature": 0.6, "thinkingConfig": {"thinkingBudget": 0}}
_JUDGE_CFG = {"temperature": 0.0, "thinkingConfig": {"thinkingBudget": 0}}

# ── Emoji pool ────────────────────────────────────────────────────────────
_POOL: list[tuple[str, str]] = [
    ("🌸", "cherry blossom"), ("🌊", "ocean wave"),  ("🌋", "volcano"),
    ("🌈", "rainbow"),        ("🍄", "mushroom"),     ("🦋", "butterfly"),
    ("🐉", "dragon"),         ("🦅", "eagle"),        ("🐙", "octopus"),
    ("🦁", "lion"),           ("🐺", "wolf"),         ("🦊", "fox"),
    ("🐬", "dolphin"),        ("🦄", "unicorn"),      ("🐸", "frog"),
    ("🍕", "pizza"),          ("🍣", "sushi"),        ("🍩", "donut"),
    ("🧁", "cupcake"),        ("🌮", "taco"),         ("🍦", "ice cream"),
    ("🎂", "birthday cake"),  ("🍇", "grapes"),       ("🥑", "avocado"),
    ("🍓", "strawberry"),     ("🎸", "guitar"),       ("🚀", "rocket"),
    ("⚓", "anchor"),         ("🎭", "theatre masks"),("🧲", "magnet"),
    ("🔭", "telescope"),      ("💎", "gem"),          ("⚔️", "crossed swords"),
    ("🎪", "circus tent"),    ("🗺️", "world map"),   ("☀️", "sun"),
    ("⚡", "lightning"),      ("❄️", "snowflake"),    ("🔥", "fire"),
    ("💀", "skull"),          ("👁️", "eye"),         ("🌙", "crescent moon"),
    ("⏳", "hourglass"),      ("🎯", "bullseye"),     ("🧿", "evil eye"),
]
_remaining: list[tuple[str, str]] = list(_POOL)
_used:      list[tuple[str, str]] = []

# ── Inlined prompts ───────────────────────────────────────────────────────
_CLUE_PROMPT = """\
You are a clue writer for an emoji guessing game.
Secret emoji: {emoji}  (name: "{emoji_name}")

Write exactly 3 clues, hardest first:
HARD   — abstract or metaphorical, zero obvious reference to common meaning
MEDIUM — touches one recognisable trait but still leaves doubt
EASY   — clear and nearly direct; confirms the answer for a careful reader

Rules: never name the emoji or use its official name. One sentence each.

Respond ONLY as valid JSON, no markdown fences:
{{
  "hard":   "...",
  "medium": "...",
  "easy":   "..."
}}"""

_JUDGE_PROMPT = """\
You are a judge for an emoji guessing game.
Correct answer: {emoji}  ("{emoji_name}")
Player guess: "{user_guess}"

Accept if: exact or near-exact name match, widely-known synonym, or obvious typo.
Reject only if the guess refers to something genuinely different.
NEVER mention the emoji character or its name in your feedback.

Respond ONLY as valid JSON, no markdown fences:
{{
  "is_correct": true,
  "feedback":   "max 5 words, no answer hints"
}}"""


# ── Agent 1 — select emoji ────────────────────────────────────────────────

def select_emoji() -> tuple[str, str]:
    global _remaining, _used
    if not _remaining:
        _remaining, _used = list(_POOL), []
    choice = random.choice(_remaining)
    _remaining.remove(choice)
    _used.append(choice)
    return choice


# ── Rate-limit retry ─────────────────────────────────────────────────────

def _llm_call(contents: str, generation_config: dict, max_retries: int = 3) -> str:
    """Call the model over raw HTTPS; on 429 wait the suggested delay and retry."""
    url = f"{_BASE_URL}/{_MODEL}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": contents}]}],
        "generationConfig": generation_config,
    }
    headers = {"x-goog-api-key": _API_KEY, "Content-Type": "application/json"}

    for attempt in range(max_retries):
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        if resp.ok:
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]

        error   = resp.json().get("error", {})
        code    = error.get("code", resp.status_code)
        message = error.get("message", resp.text)
        if code != 429 or attempt == max_retries - 1:
            raise RuntimeError(f"Gemini API error {code}: {message}")

        # parse suggested wait from error message, e.g. "Please retry in 54s" / "262ms"
        m = re.search(r"retry in ([\d.]+)\s*(ms|s)\b", message)
        if m:
            value, unit = float(m.group(1)), m.group(2)
            wait = max(1, round(value / 1000 if unit == "ms" else value))
        else:
            wait = 60
        print(f"\n  ⏳ Rate limit hit — retrying in {wait}s ", end="", flush=True)
        for _ in range(wait):
            time.sleep(1)
            print(".", end="", flush=True)
        print()


# ── Agent 2 — generate clues ──────────────────────────────────────────────

def generate_clues(emoji: str, name: str) -> list[str]:
    prompt = _CLUE_PROMPT.format(emoji=emoji, emoji_name=name)
    data   = _parse_json(_llm_call(prompt, _CLUE_CFG))
    return [data["hard"], data["medium"], data["easy"]]


# ── Agent 3 — judge guess ─────────────────────────────────────────────────

def judge_guess(emoji: str, name: str, guess: str) -> tuple[bool, str]:
    ng, nn = _norm(guess), _norm(name)

    # exact match
    if ng == nn or guess.strip() == emoji.strip():
        return True, "Spot on!"

    # all words of the name appear in the guess
    name_words = set(nn.split())
    if name_words and name_words.issubset(set(ng.split())):
        return True, "Spot on!"

    # short single-word name: allow 1-character edit distance
    if len(name_words) == 1 and len(nn) <= 10 and _edit(ng, nn) <= 1:
        return True, "Almost perfect!"

    # LLM fallback
    prompt = _JUDGE_PROMPT.format(emoji=emoji, emoji_name=name, user_guess=guess)
    data   = _parse_json(_llm_call(prompt, _JUDGE_CFG))
    return bool(data["is_correct"]), str(data["feedback"])


# ── Helpers ───────────────────────────────────────────────────────────────

def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return " ".join(nfkd.encode("ascii", "ignore").decode().lower().split())


def _edit(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 2:
        return 99
    dp = list(range(len(b) + 1))
    for ca in a:
        ndp = [dp[0] + 1]
        for j, cb in enumerate(b):
            ndp.append(min(dp[j] + (ca != cb), ndp[-1] + 1, dp[j + 1] + 1))
        dp = ndp
    return dp[-1]


def _parse_json(raw: str) -> dict:
    return json.loads(re.sub(r"```(?:json)?|```", "", raw).strip())
