"""LangGraph StateGraph — state definition + all nodes in one file."""

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

from agents.core import select_emoji, generate_clues, judge_guess

# ── Scoring ───────────────────────────────────────────────────────────────
POINTS  = {0: 10, 1: 6, 2: 4}
PENALTY = 2

# ── State ─────────────────────────────────────────────────────────────────

class GameState(TypedDict):
    player_name:              str
    emoji:                    str
    emoji_name:               str
    clues:                    list[str]
    current_clue_index:       int
    wrong_answers_this_round: int
    user_guess:               str
    is_correct:               bool
    is_skip:                  bool
    retry_same:               bool
    wants_reveal:             bool
    clues_exhausted:          bool
    last_feedback:            str
    round_score:              int
    total_score:              int
    rounds_played:            int
    rounds_won:               int
    game_status:              str


# ── Nodes ─────────────────────────────────────────────────────────────────

def select_emoji_node(state: GameState) -> dict:
    emoji, name = select_emoji()
    return {
        "emoji": emoji, "emoji_name": name, "clues": [],
        "current_clue_index": 0, "wrong_answers_this_round": 0,
        "user_guess": "", "is_correct": False, "is_skip": False,
        "retry_same": False, "wants_reveal": False, "clues_exhausted": False,
        "last_feedback": "", "round_score": 0, "game_status": "playing",
    }


def generate_clues_node(state: GameState) -> dict:
    return {"clues": generate_clues(state["emoji"], state["emoji_name"])}


def present_clue_node(state: GameState) -> dict:
    idx = state["current_clue_index"]
    raw: str = interrupt({
        "type": "present_clue",
        "clue_index": idx,
        "difficulty": ["HARD", "MEDIUM", "EASY"][idx],
        "clue": state["clues"][idx],
    })
    skipped = raw.strip() == ""
    return {"user_guess": raw.strip(), "is_skip": skipped, "retry_same": False}


def judge_guess_node(state: GameState) -> dict:
    is_correct, feedback = judge_guess(
        state["emoji"], state["emoji_name"], state["user_guess"]
    )
    wrong = state["wrong_answers_this_round"]
    if is_correct:
        return {
            "is_correct": True, "last_feedback": feedback,
            "round_score": POINTS[state["current_clue_index"]] - wrong * PENALTY,
        }
    return {"is_correct": False, "last_feedback": feedback,
            "wrong_answers_this_round": wrong + 1}


def post_wrong_node(state: GameState) -> dict:
    raw: str = interrupt({
        "type": "post_wrong",
        "feedback": state["last_feedback"],
        "wrong_count": state["wrong_answers_this_round"],
    })
    retry = raw.strip().lower() in {"r", "retry", "1"}
    return {"retry_same": retry, "is_skip": not retry}


def skip_clue_node(state: GameState) -> dict:
    idx = state["current_clue_index"]
    if idx >= 2:
        return {"clues_exhausted": True}
    return {"current_clue_index": idx + 1, "clues_exhausted": False}


def request_reveal_node(state: GameState) -> dict:
    raw: str = interrupt({"type": "request_reveal"})
    wants = raw.strip().lower() in {"y", "yes"}
    return {
        "wants_reveal": wants,
        "round_score": -(state["wrong_answers_this_round"] * PENALTY),
    }


def show_result_node(state: GameState) -> dict:
    new_total  = state["total_score"]   + state["round_score"]
    new_rounds = state["rounds_played"] + 1
    new_won    = state["rounds_won"]    + (1 if state["is_correct"] else 0)
    raw: str = interrupt({
        "type": "show_result",
        "won": state["is_correct"],
        "emoji": state["emoji"],
        "emoji_name": state["emoji_name"],
        "wants_reveal": state.get("wants_reveal", False),
        "round_score": state["round_score"],
        "total_score": new_total,
        "rounds_played": new_rounds,
        "rounds_won": new_won,
    })
    return {
        "total_score": new_total, "rounds_played": new_rounds, "rounds_won": new_won,
        "game_status": "new_game" if raw.strip().lower() in {"y", "yes"} else "quit",
    }


# ── Routing ───────────────────────────────────────────────────────────────

def _route_present(s: GameState) -> str:
    return "skip_clue" if s["is_skip"] else "judge_guess"

def _route_judge(s: GameState) -> str:
    return "show_result" if s["is_correct"] else "post_wrong"

def _route_post_wrong(s: GameState) -> str:
    return "present_clue" if s["retry_same"] else "skip_clue"

def _route_skip(s: GameState) -> str:
    return "request_reveal" if s["clues_exhausted"] else "present_clue"

def _route_result(s: GameState) -> str:
    return "select_emoji" if s["game_status"] == "new_game" else END


# ── Build ─────────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(GameState)

    for name, fn in [
        ("select_emoji",   select_emoji_node),
        ("generate_clues", generate_clues_node),
        ("present_clue",   present_clue_node),
        ("judge_guess",    judge_guess_node),
        ("post_wrong",     post_wrong_node),
        ("skip_clue",      skip_clue_node),
        ("request_reveal", request_reveal_node),
        ("show_result",    show_result_node),
    ]:
        g.add_node(name, fn)

    g.add_edge(START,            "select_emoji")
    g.add_edge("select_emoji",   "generate_clues")
    g.add_edge("generate_clues", "present_clue")
    g.add_edge("request_reveal", "show_result")

    g.add_conditional_edges("present_clue", _route_present,
                            {"skip_clue": "skip_clue", "judge_guess": "judge_guess"})
    g.add_conditional_edges("judge_guess",  _route_judge,
                            {"show_result": "show_result", "post_wrong": "post_wrong"})
    g.add_conditional_edges("post_wrong",   _route_post_wrong,
                            {"present_clue": "present_clue", "skip_clue": "skip_clue"})
    g.add_conditional_edges("skip_clue",    _route_skip,
                            {"present_clue": "present_clue", "request_reveal": "request_reveal"})
    g.add_conditional_edges("show_result",  _route_result,
                            {"select_emoji": "select_emoji", END: END})

    return g.compile(checkpointer=MemorySaver())
