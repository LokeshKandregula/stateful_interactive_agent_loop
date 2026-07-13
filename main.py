"""Stateful Interactive Agent Loop — entry point.

Contains: settings, terminal display, leaderboard, and the game loop.
"""

import json
import os
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import colorama
from dotenv import load_dotenv

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
colorama.init()

load_dotenv()

# langgraph pulls in a heavy transitive import graph (langchain_core, langsmith,
# etc.) worth several seconds. Load it in the background while the player is
# reading the banner and typing their name, so startup feels instant.
Command = build_graph = GameState = None


def _load_engine() -> None:
    global Command, build_graph, GameState
    from langgraph.types import Command
    from graph.workflow import build_graph, GameState

# ── Settings ──────────────────────────────────────────────────────────────
GOOGLE_API_KEY  = os.getenv("GOOGLE_API_KEY", "")
SCORES_FILE     = Path(__file__).parent / "data" / "scores.json"
LEADERBOARD_MAX = 10

# ── ANSI colours ──────────────────────────────────────────────────────────
_R  = "\033[0m";  _B  = "\033[1m";  _DIM = "\033[2m"
_CY = "\033[96m"; _GR = "\033[92m"; _YL  = "\033[93m"
_RD = "\033[91m"; _MG = "\033[95m"
_DIFF = {"HARD": _RD, "MEDIUM": _YL, "EASY": _GR}


# ── Display ───────────────────────────────────────────────────────────────

def _banner() -> None:
    title = "STATEFUL INTERACTIVE AGENT LOOP"
    print(f"\n{_CY}{_B}"
          "  ╔══════════════════════════════════════╗\n"
          f"  ║{title.center(38)}║\n"
          f"  ╚══════════════════════════════════════╝{_R}\n")


def _print_clue(idx: int, difficulty: str, clue: str) -> None:
    col   = _DIFF.get(difficulty, _CY)
    stars = "★" * (3 - idx) + "☆" * idx
    print(f"\n{col}{_B}  Clue #{idx+1}  [{difficulty}]  {stars}{_R}")
    print(f"  {_B}{clue}{_R}")
    print(f"  {_DIM}(Press Enter to skip){_R}\n")


def _score_line(round_score: int, total: int, rounds: int) -> None:
    col = _GR if round_score >= 0 else _RD
    print(f"  Round: {col}{_B}{round_score:+d}{_R}   "
          f"Total: {_CY}{_B}{total}{_R}   "
          f"Rounds: {_DIM}{rounds}{_R}\n")


def _session_summary(player: str, total: int, rounds: int, won: int) -> None:
    avg = total / rounds if rounds else 0
    print(f"\n{_MG}{_B}"
          "  ╔══════════════════════════════════════╗\n"
          "  ║           SESSION SUMMARY           ║\n"
          f"  ╠══════════════════════════════════════╣{_R}\n"
          f"{_MG}  ║  Player    : {_B}{player:<24}{_R}{_MG}  ║\n"
          f"  ║  Rounds    : {rounds:<24}  ║\n"
          f"  ║  Won       : {won:<24}  ║\n"
          f"  ║  Total     : {total:<24}  ║\n"
          f"  ║  Avg/emoji : {avg:<24.1f}  ║\n"
          f"  ╚══════════════════════════════════════╝{_R}\n")


def _leaderboard(entries: list[dict]) -> None:
    if not entries:
        return
    print(f"{_YL}{_B}"
          "  ╔══════════════════════════════════════════════════════╗\n"
          "  ║                  🏆  LEADERBOARD                   ║\n"
          "  ╠══╦════════════════════╦════════╦════════╦══════════╣\n"
          "  ║  ║ Player             ║ Total  ║ Rounds ║ Avg/emoji║\n"
          f"  ╠══╬════════════════════╬════════╬════════╬══════════╣{_R}")
    medals = ["🥇", "🥈", "🥉"]
    for i, e in enumerate(entries):
        medal = medals[i] if i < 3 else f"#{i+1:>2}"
        name  = e["player"][:18]
        print(f"{_YL}  ║{_R} {medal} {_B}{name:<18}{_R}{_YL}  ║{_R}"
              f" {e['total_score']:>6} {_YL}║{_R}"
              f" {e['rounds_played']:>6} {_YL}║{_R}"
              f" {e['avg_score']:>8.1f} {_YL}║{_R}")
    print(f"{_YL}{_B}  ╚══╩════════════════════╩════════╩════════╩══════════╝{_R}\n")


# ── Leaderboard persistence ───────────────────────────────────────────────

def _save_score(player: str, total: int, rounds: int, won: int) -> None:
    SCORES_FILE.parent.mkdir(parents=True, exist_ok=True)
    entries = json.loads(SCORES_FILE.read_text()) if SCORES_FILE.exists() else []
    avg = round(total / rounds, 2) if rounds else 0.0
    entries.append({
        "player": player, "total_score": total, "rounds_played": rounds,
        "rounds_won": won, "avg_score": avg,
        "date": datetime.now(timezone.utc).isoformat(),
    })
    SCORES_FILE.write_text(json.dumps(entries, indent=2, ensure_ascii=False))


def _top_scores() -> list[dict]:
    if not SCORES_FILE.exists():
        return []
    entries = json.loads(SCORES_FILE.read_text())
    return sorted(entries, key=lambda e: (e["total_score"], e["avg_score"]), reverse=True)[:LEADERBOARD_MAX]


# ── Interrupt handlers ────────────────────────────────────────────────────

def _on_present_clue(p: dict) -> str:
    _print_clue(p["clue_index"], p["difficulty"], p["clue"])
    return input("  Your guess ➜  ")


def _on_post_wrong(p: dict) -> str:
    print(f"\n  {_RD}✗  {p['feedback']}{_R}")
    print(f"  {p['wrong_count']} wrong ({-p['wrong_count'] * 2} pts deducted so far)\n")
    while True:
        ans = input("  [R] Retry   [N] Next clue ➜  ").strip().lower()
        if ans in {"r", "retry", "1"}:
            return "retry"
        if ans in {"n", "next", "2", ""}:
            return "next"
        print("  Type R or N.")


def _on_request_reveal(p: dict) -> str:
    print(f"\n  {_YL}You've used all the clues.{_R}")
    while True:
        ans = input("  See the answer? [Y]es / [N]o ➜  ").strip().lower()
        if ans in {"y", "yes"}:
            return "yes"
        if ans in {"n", "no", ""}:
            return "no"
        print("  Type Y or N.")


def _on_show_result(p: dict) -> str:
    if p["won"]:
        print(f"\n  {_GR}{_B}✓  Correct!{_R}")
    else:
        if p.get("wants_reveal"):
            print(f"\n  {_MG}{_B}Answer: {p['emoji']}  {p['emoji_name']}{_R}")
    _score_line(p["round_score"], p["total_score"], p["rounds_played"])
    while True:
        ans = input("  Play again? [Y]es / [N]o ➜  ").strip().lower()
        if ans in {"y", "yes"}:
            return "yes"
        if ans in {"n", "no"}:
            return "no"
        print("  Type Y or N.")


_HANDLERS = {
    "present_clue":   _on_present_clue,
    "post_wrong":     _on_post_wrong,
    "request_reveal": _on_request_reveal,
    "show_result":    _on_show_result,
}


# ── Game loop ─────────────────────────────────────────────────────────────

def _step(graph, config: dict, resume=None) -> None:
    inp = Command(resume=resume) if resume is not None else None
    for _ in graph.stream(inp, config, stream_mode="values"):
        pass


def main() -> None:
    if not GOOGLE_API_KEY or GOOGLE_API_KEY == "your_google_api_key_here":
        print("\n  ⚠️  Set GOOGLE_API_KEY in .env\n")
        sys.exit(1)

    _banner()
    loader = threading.Thread(target=_load_engine, daemon=True)
    loader.start()
    try:
        player = input("  Enter your name ➜  ").strip() or "Anonymous"
    except KeyboardInterrupt:
        print("\n\n  Goodbye! 👋\n")
        return
    print()
    loader.join()

    graph  = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    initial: GameState = {
        "player_name": player, "emoji": "", "emoji_name": "", "clues": [],
        "current_clue_index": 0, "wrong_answers_this_round": 0,
        "user_guess": "", "is_correct": False, "is_skip": False,
        "retry_same": False, "wants_reveal": False, "clues_exhausted": False,
        "last_feedback": "", "round_score": 0, "total_score": 0,
        "rounds_played": 0, "rounds_won": 0, "game_status": "playing",
    }

    try:
        print("  Generating clues... ⏳\n")
        graph.invoke(initial, config)

        while True:
            snapshot = graph.get_state(config)
            if not snapshot.next:
                break
            payload    = snapshot.tasks[0].interrupts[0].value
            handler    = _HANDLERS.get(payload.get("type", ""))
            user_input = handler(payload) if handler else ""
            _step(graph, config, resume=user_input)
    except KeyboardInterrupt:
        print("\n\n  Interrupted — wrapping up...\n")

    final  = graph.get_state(config).values
    total  = final.get("total_score", 0)
    rounds = final.get("rounds_played", 0)
    won    = final.get("rounds_won", 0)

    _session_summary(player, total, rounds, won)
    if rounds > 0:
        _save_score(player, total, rounds, won)
    _leaderboard(_top_scores())
    print("  Thanks for playing! 👋\n")


if __name__ == "__main__":
    main()
