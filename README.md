# Multi-Turn Tool Calling: SFT vs GRPO
**Model:** Qwen2.5-3B-Instruct + QLoRA  
**Dataset:** tuandunghcmut/toolbench-v1  

---

## What This Experiment Does

Trains a 3B model to handle **multi-turn tool calling** — where the model must:
1. Decide which tool to call and output a JSON tool call
2. Read the tool result that comes back
3. Either call another tool or give a final natural language answer

Two training methods are compared: **SFT** (supervised fine-tuning) and **GRPO** (reinforcement learning).

---

## How Multi-Turn Works

The core idea is a simple loop:

```
history = [system_prompt, user_question]

while True:
    response = model.generate(history)
    history.append(response)

    if response is a tool call (JSON with "name" + "arguments"):
        result = execute_tool(response)   # real or simulated
        history.append(result)            # inject result back into history
        # model sees the result and decides its next action

    else:
        final_answer = response           # model decided it's done
        break
```

The model reads the **full growing history** on every turn, so it always knows what tools were called and what they returned before deciding what to do next.

---

## Files

| File | What it does |
|---|---|
| `ADV_STEP1_multiturn_sft.py` | Fine-tunes Qwen2.5-3B on complete tool chains from ToolBench |
| `ADV_STEP2_multiturn_grpo.py` | Runs GRPO on top of the SFT adapter using a custom rollout loop |
| `ADV_STEP3_multiturn_eval.py` | Evaluates both models on 4 multi-turn scenarios side by side |

---

## Step 1 — SFT

**File:** `ADV_STEP1_multiturn_sft.py`

SFT does not run the model in a loop. Instead it builds training examples that look like complete multi-turn conversations and trains on them as flat token sequences.

**Key requirement for a training example to be kept:**
- At least one tool call with non-empty arguments
- At least one tool-result turn
- A final natural language answer

All three must be present. Examples missing any of these are discarded — this ensures the model always trains on the full pattern `tool_call → tool_result → final_answer`.

**Synthetic examples** are also added to guarantee the model sees clean complete chains even when ToolBench parsing yields few qualifying rows.

**Config:**
```
Model       : Qwen/Qwen2.5-3B-Instruct
Samples     : 200 (from ToolBench) + 8 synthetic
Max seq len : 512
LoRA rank   : 8
Epochs      : 1
Batch size  : 1  (grad accum 8)
LR          : 2e-4
```

**Output:** LoRA adapter saved to `/content/qwen3b-toolbench-sft`

---

## Step 2 — GRPO

**File:** `ADV_STEP2_multiturn_grpo.py`

GRPO runs the model live in a multi-turn loop, scores the **entire chain** as one reward, and updates weights using REINFORCE. This is a custom rollout loop, not the standard GRPOTrainer.

**Training loop per step:**
1. Pick a random prompt
2. Generate `NUM_ROLLOUTS` complete chains for that prompt
3. Score each chain → get a reward per chain
4. Subtract mean reward → relative reward (chains above average get `+`, below get `−`)
5. Update: reinforce above-average chains, suppress below-average ones

**Reward function — what gets rewarded and penalised:**

| Signal | Value |
|---|---|
| First turn is a valid tool call | +0.25 |
| Each tool call with non-empty arguments | +0.15 |
| Chain ends with a natural language answer | +0.30 |
| Clean JSON output (no surrounding text) | +0.10 |
| Ideal chain length (2–3 turns) | +0.10 |
| Repeated identical tool call | −0.30 each |
| All tool calls have empty arguments | −0.30 |
| No final answer given | −0.30 |

**Chain termination** — two conditions trigger a wrap-up nudge to stop tool-call loops:
- Model has already made ≥2 tool calls (budget used up)
- Model repeats the exact same tool call twice in a row

When triggered, the message `"You now have all the tool results you need. Give your final answer in plain text."` is injected into the history before the next generation.

**Config:**
```
Prompts      : 50
Rollouts     : 2 per prompt
Max turns    : 4 per chain
Train steps  : 40
LR           : 5e-6
```

**Output:** LoRA adapter saved to `/content/qwen3b-toolbench-grpo`

---

## Step 3 — Evaluation

**File:** `ADV_STEP3_multiturn_eval.py`

Both models are run on 4 fixed scenarios. Tool responses are **scripted** (not simulated), so both models see identical tool results — any difference in output is purely from the model weights.

**Scoring per scenario:**

| Metric | Weight |
|---|---|
| Chain started with a tool call | +0.25 |
| Final answer reached | +0.30 |
| Valid tool calls / total turns | +0.15 |
| Args populated / tool calls | +0.15 |
| Clean outputs / total turns | +0.10 |
| Repeated calls penalty | −0.15 each |

---

## Results

| Scenario | SFT | GRPO | Winner |
|---|---|---|---|
| Weather + Packing Advice | 0.90 | 0.90 | TIE |
| Stock + News Chain | 0.77 | 0.90 | GRPO ✅ |
| Search + Calculate | 0.63 | 0.92 | GRPO ✅ |
| Single Tool (Direct) | 0.60 | 0.90 | GRPO ✅ |
| **AVERAGE** | **0.72** | **0.91** | **GRPO** |

---

## Analysis

**GRPO wins overall (0.91 vs 0.72)**

**What SFT got right:**
- Arguments are populated in tool calls (fixed by requiring non-empty args during parsing)
- Learned the basic `tool_call → tool_result → answer` pattern from training data

**Where SFT fell short:**
- Repeated the same tool call before answering in 2 of 4 scenarios
- Sometimes gave a bare value (`"42.0"`) instead of a complete sentence as the final answer
- Needed the wrap-up nudge to terminate; didn't learn to stop on its own

**What GRPO improved:**
- Zero repeated calls in 3 of 4 scenarios — the `−0.30` repeat penalty in the reward directly shaped this
- Final answers are complete natural language sentences, not raw values — the `+0.30` reward for proper answers reinforced this
- Scenario 03 (Search + Calculate) is the clearest win: GRPO sequences two different tools cleanly and stops, while SFT repeated each tool twice before answering

**The core insight:**
SFT teaches the model *what* a tool chain looks like by showing it examples. GRPO teaches the model *when to stop and how to sequence* by rewarding and penalising complete chain behaviour. Both are needed — GRPO is trained on top of the SFT adapter, not from scratch.
