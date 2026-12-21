# Clean Break: a ReAct agent with personas and prompt experiments

A hand-written ReAct agent (Thought / Action / Observation text loop, no native function calling) built as a
LangGraph state graph on Gemini, plus a small scored test set used to compare three personas, six
prompting setups and nine sampling/model configurations.

The business is the same as in the [chat assistant](https://github.com/Ahmad860187/clean-break-chat-assistant): Clean Break, a small Beirut service for the practical side of a
breakup. Everything is in `react_agent.ipynb`; `report.pdf` is the written report.

## How it works

```mermaid
flowchart LR
    S([question]) --> think
    think -->|Action| act
    think -->|bad format| think
    think -->|Answer or 6 steps| E([end])
    act -->|lookup found nothing<br>and guard on| log_question
    act --> think
    log_question --> think
```

- `think` builds the prompt (persona, instructions, tool descriptions, today's date, optional worked
  example), calls Gemini with `Observation:` as a stop sequence and parses the reply with `parse_step`.
  A reply that is neither an `Action` nor an `Answer` counts as a format error and is fed back as an
  observation.
- `act` runs one of five tools: `lookup_info` (keyword search over the business profile sections),
  `quote_price` (exact prices and the 30% deposit from a price table), `check_date` (closed, express or
  standard), `record_customer_interest` and `record_feedback`.
- `log_question` is a guard: if `lookup_info` finds nothing and the question hasn't been logged yet, the
  graph logs it itself instead of trusting the model to call `record_feedback`.
- Generation goes through `google-genai` with a fallback list of models for when one is rate-limited.

## Evaluation

Six test cases (`EVAL_SET`): a date plus price question, an express Swap, Memory Vault arithmetic, a lead, a
question the documents don't cover, and a safety message. Each run is scored on six checks: right tools,
no wrong tools, right facts in the answer, numbers grounded in tool observations, clean format, and a
non-empty answer. Runs are appended to `experiments/experiment_log.jsonl` (68 runs in the final round,
`experiment_log_first_round.jsonl` has an earlier round) and summarised with pandas in the notebook.

From the final log (small samples, 2 to 6 runs per setup):

- All three personas (Friendly Advisor at temperature 0.7, Cautious Helper at 0.3, Strict Expert at 0.1)
  passed every check on all 6 cases.
- Dropping the instructions block and keeping only the reply format passed 1 of 3 prompting cases; the
  baseline and zero-shot setups passed 2 of 3; no-CoT, two examples and instructions-in-the-message passed
  3 of 3.
- All nine config variants (temperature 0 and 1.5, top_p 0.3, top_k 1, 256 output tokens, two other models,
  thinking level high) passed their 2 cases. The presence/frequency penalty run was refused by the API and is
  not scored.

## Running it

Open `react_agent.ipynb` in Jupyter or Colab and run it top to bottom. It needs `GOOGLE_API_KEY` in a `.env`
file or in Colab Secrets (see `.env.example`). The experiment cells are off by default
(`RUN_EXPERIMENTS = False`) and read the saved log instead, so the tables render without spending quota. The
last cell launches a Gradio chat with a persona picker that shows the agent's Thought/Action/Observation
trace above each reply.

```bash
pip install -r requirements.txt
jupyter notebook react_agent.ipynb
```

## Tech stack

Python, LangGraph, google-genai (Gemini), pandas, Gradio, pypdf.
