# Stateful Interactive Agent Loop 🎮

A terminal application demonstrating a **stateful, interactive agent loop** built with **LangGraph**: a persistent `StateGraph` that pauses on `interrupt()`, waits on real terminal input, and resumes exactly where it left off via `Command(resume=...)` — checkpointed so no state is lost between turns. The reference workload driving the loop is an emoji-guessing game, powered by **Google Gemini**.

## Architecture

The graph is the state machine — every round, every clue, every guess is a transition through it. `interrupt()` nodes are what make it *interactive*: they suspend execution mid-graph, hand control back to the terminal, and resume on the next `graph.stream(Command(resume=user_input), config)` call with the checkpointed state intact.

```
Agents (agents/core.py)
  1. select_emoji   — pure Python, no LLM; picks a random emoji each round
  2. generate_clues — Gemini; produces 3 clues (hard / medium / easy)
  3. judge_guess     — heuristic match first, Gemini fallback for edge cases

LangGraph StateGraph (graph/workflow.py)
  select_emoji → generate_clues → present_clue ⇄ judge_guess
                     ↑                  ↓ (interrupt)         ↓
                     |             skip_clue ⇄ post_wrong (interrupt)
                     |                  ↓
                     |            request_reveal (interrupt)
                     |                  ↓
                     └──────────── show_result (interrupt) → loop or END
```

- **State** — a single `GameState` `TypedDict` threaded through every node (score, round progress, clue index, last feedback, etc.)
- **Interrupts** — `present_clue`, `post_wrong`, `request_reveal`, and `show_result` all call `interrupt()`, surfacing a typed payload to the caller and blocking the graph until it's resumed
- **Checkpointing** — `MemorySaver` persists graph state per `thread_id`, so `graph.get_state(config)` always reflects the latest turn even across interrupts
- **Driver loop** — `main.py` reads `snapshot.next` / `snapshot.tasks[0].interrupts[0]`, dispatches to a handler keyed on interrupt `type`, and feeds the result back in as `resume`

## Scoring

| Guess on      | Base points |
|---------------|-------------|
| Hard clue     | +10         |
| Medium clue   | +6          |
| Easy clue     | +4          |
| Each wrong answer | −2      |

Scores are saved to `data/scores.json` and a leaderboard is shown at exit.

## Setup

```bash
cd stateful_interactive_agent_loop
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Then install dependencies:

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Google API key:

```
GOOGLE_API_KEY=AIza...
```

## Run

```bash
python main.py
```
