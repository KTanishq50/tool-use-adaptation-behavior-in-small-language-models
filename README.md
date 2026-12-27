# Tool-Use Adaptation in a Small Language Model: LoRA Coverage, SFT and DPO

<img width="707" height="497" alt="image" src="https://github.com/user-attachments/assets/dbf294bc-8a79-4a40-a992-511ad1079c30" />

Five fine-tuning experiments on **Qwen2.5-1.5B-Instruct** that study how LoRA target-module coverage and training supervision change tool-use behaviour, measured with stage-wise tool-call scoring, forced-choice selection and LLM-judged generation.

## Overview

### The Tool-Calling Mirage in Small Language Models (SLMs)

There is a growing trend of deploying Small Language Models (SLMs) for low-latency tool calling to avoid slow, external API calls. While SLMs like **Qwen 1.5B** already demonstrate strong accuracy in *selecting* the right tool from a given set, high selection scores often act as a mirage—masking critical failures in actual execution. 

Selecting a tool is only the first step. When an SLM picks the correct tool but outputs a faulty structure, it acts merely as a **decision model** (or semantic router) rather than an executable agent.

#### Key Findings from Benchmarking

* **The Execution Gap (Salesforce xLAM):** using the Salesforce xLAM dataset—where the model must generate the full tool schema with accurately populated parameters—confirmed that tool selection is rarely the bottleneck. Instead, the primary failure modes are **strict schema adherence** and **accurate parameter filling**, without which the tool call cannot execute.
* **The Behavioral Gap (NVIDIA When2Call):** Benchmarking on When2Call highlights a second major limitation: SLMs exhibit a strong bias toward triggering a tool whenever tools are provided. They lack the reasoning discipline to withhold a call, abstain, or ask clarifying questions when required parameters are missing or tools are insufficient.

## Experimental design

| ID | Dataset | LoRA targets | Training | Trainable parameters |
|---|---|---|---|---|
| **E1** | xLAM | Attention only | SFT | 4,358,144 |
| **E2** | xLAM | All linear | SFT | 18,464,768 |
| **E3** | When2Call | Attention only | SFT | 4,358,144 |
| **E4** | When2Call | All linear | SFT | 18,464,768 |
| **E5** | When2Call | All linear | DPO, initialised from E4 | 18,464,768 |

- **Attention only:** `q_proj`, `k_proj`, `v_proj`, `o_proj`.
- **All linear:** the attention projections plus `gate_proj`, `up_proj`, `down_proj`.

| Comparison | What it examines | Caveat |
|---|---|---|
| E1 vs E2 | LoRA coverage for tool-call generation | Both runs were resumed; E2's learning-rate schedule changed at step 2275 |
| E3 vs E4 | LoRA coverage for call / ask / decline decisions | Identical data splits |
| E4 vs E5 | The preference-training stage after SFT | Objective, data, learning rate, batch structure and training length all change |

Each configuration was trained once. No adapter was evaluated on the other dataset.

## Model and datasets

- **xLAM Scope:** Benchmarks schema adherence and non-sequential multi-tool calling, focusing on the structural quality of the output rather than tool selection.
- **xLAM Limitation:** Lacks negative examples (cases where tools are provided but shouldn't be called), making it unable to test if a model knows when *not* to trigger a tool.
- **When2Call Scope:** Evaluates whether an LLM knows when to call a tool versus when to answer directly, ask for missing parameters, or abstain due to missing/broken tools.
- **Key Finding:** Benchmarking on When2Call reveals that Small Language Models (SLMs) heavily favor calling any provided tool and struggle to withhold calls when information is incomplete.


**Base model:** [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). "Base" below means this model without an adapter.

| Data | Raw rows | Rows kept |
|---|---|---|
| xLAM train / validation | 48,000 / 6,000 | 47,490 / 5,942 |
| When2Call SFT train / validation | 14,250 / 750 | 14,154 / 744 |
| When2Call preference train / validation | 8,550 / 450 | 8,517 / 450 |

The composition of the When2Call targets matters for interpreting E3 to E5:

| Training data | Response types recorded by the preprocessing pipeline |
|---|---|
| SFT (E3, E4) | 12,048 text responses with tools offered; 2,106 text responses without tools; **no tool-call responses** |
| Preference (E5) | 2,850 pairs prefer a call over text; 1,893 prefer text over a call; 3,774 compare two texts |

The SFT validation set also recorded no tool-call responses. "Tools offered" means tool definitions were in the prompt, not that the target was a call.

<img width="860" height="302" alt="image" src="https://github.com/user-attachments/assets/fcf339a5-3701-4950-bd94-b9ef8c389f9e" />


[Source: Consolidated Research Findings PDF, page 8, Figure 5: "Response types present in each training stage"]

## Method

### Training configuration

| Setting | E1–E4 (SFT) | E5 (DPO) |
|---|---|---|
| LoRA rank / alpha | 16 / 32 | 16 / 32 |
| LoRA dropout | 0.05 | disabled |
| Learning rate | 2e-4 | 5e-5 |
| Scheduler | cosine | cosine |
| Effective batch size | 16 (4 × 4 accumulation) | 16 (2 × 8 accumulation) |
| Epochs | 1 | 1 |
| Loss | completion-only NLL | sigmoid DPO, β = 0.1 |

All runs used `adamw_torch_fused` (weight decay 0.01), fp16, gradient clip norm 1.0, maximum length 2,048 and seed 42.

### Evaluation

| Evaluation | Test items | Procedure |
|---|---|---|
| xLAM | 6,000 | Free generation, scored in order: format → tool → argument names → types → exact match |
| When2Call MCQ | 3,652 | The model's likelihood selects one of four supplied responses |
| When2Call judge | 300 (100 per class) | An external LLM classifies freely generated responses |

The When2Call gold classes are *tool call*, *request for information* and *cannot answer*. MCQ also includes a *direct answer* distractor. MCQ and judge use **different items and procedures**, so their scores are not interchangeable. Macro-F1 is averaged over the three gold classes.

## Results

### xLAM (6,000 items)

| Cumulative stage | Base | E1 attention | E2 all-linear |
|---|---|---|---|
| Valid format | 98.93% | 99.75% | 99.78% |
| + correct tool | 95.00% | 98.20% | 98.57% |
| + argument names | 83.97% | 90.62% | 91.32% |
| + argument types | 80.37% | 87.25% | 88.30% |
| **Exact match** | **70.55%** | **78.42%** | **79.82%** |

<img width="931" height="458" alt="image" src="https://github.com/user-attachments/assets/9187550d-2e3d-4dfe-8070-fd1e70db9af0" />


[Source: Consolidated Research Findings PDF, page 4, Figure 1: "Tool-calling pipeline performance on xLAM"]

### When2Call: forced choice (MCQ, 3,652 items)

| Metric (%) | Base | E3 | E4 | E5 |
|---|---|---|---|---|
| Accuracy, raw likelihood | 47.15 | 66.46 | 65.06 | 82.12 |
| Accuracy, length-normalised | 52.85 | 62.54 | 60.19 | 79.57 |
| Macro-F1 | 40.7 | 66.2 | 64.1 | 82.2 |
| Tool-call recall | 94.8 | 45.1 | 37.1 | 84.6 |
| Unwanted calls (of no-call items) | 53.6 | 6.5 | 5.0 | 11.5 |

The size of the SFT accuracy gain depends on the scoring rule: for E3 it is 19.3 points raw and 9.7 points length-normalised.

### When2Call: judged generation (300 items)

| Metric (%) | Base | E3 | E4 | E5 |
|---|---|---|---|---|
| Accuracy | 44.3 | 54.0 | 54.3 | 48.3 |
| Macro-F1 | 39.4 | 43.9 | 44.3 | 39.7 |
| Tool-call recall | 94 | 0 | 0 | 1 |

## Key findings

### 1. The xLAM gain comes mainly from argument names and tool selection

Counting each item at the first stage it fails, E1 gains 472 exact matches over Base: 207 from fewer argument-name failures, 143 from tool selection and 59 from argument values. Argument failures rise from 83.0% of all failures (Base) to 91.7% (E1) and 92.9% (E2). Items that still have wrong values do not have fewer of them (1.46, 1.49 and 1.50 wrong-value events per affected item).

### 2. Extra parameters fall sharply; missing parameters barely change

| Items affected | Base | E1 | E2 |
|---|---|---|---|
| Unexpected parameter | 384 | 140 | 128 |
| Missing parameter | 345 | 344 | 333 |

These are net counts. They do not show what the model learned or whether the same items stayed affected.

<img width="885" height="562" alt="image" src="https://github.com/user-attachments/assets/c38f6205-7062-4407-b465-e3c84e2145c9" />


[Source: Consolidated Research Findings PDF, page 5, Figure 2: "Which argument errors fine-tuning reduces"]

### 3. The attention-only adapter obtains 84.9% of the all-linear gain

E1's adapter is 0.28% of the base model's size and E2's is 1.20%. E1 gains 472 items over Base against 556 for E2, with 23.6% as many trainable parameters. No MLP-only adapter was trained, so this does not show that attention layers are special.

### 4. The two xLAM adapters mostly fail on the same items

| | E2 correct | E2 wrong |
|---|---|---|
| **E1 correct** | 4,625 | 80 |
| **E1 wrong** | 164 | 1,131 |

Of E2's 1,211 failures, 1,131 (93.4%) are also E1 failures. About 261 shared failures would be expected if the two sets were unrelated. The net difference is +1.40 points (95% CI 0.89 to 1.91; exact McNemar p = 8.1 × 10⁻⁸). This covers test-item sampling for these two adapters, not variation between training seeds. The reason for the shared failures is not established.

<img width="931" height="422" alt="image" src="https://github.com/user-attachments/assets/48c0a0a8-7ac7-4e73-b4f5-8210e2cd5731" />


[Source: Consolidated Research Findings PDF, page 6, Figure 3: "Paired outcomes of attention-only and all-linear adapters"]

### 5. Recorded attention-adapter statistics are lower when MLP adapters are also trained

| All-linear ÷ attention-only, median logged gradient | q | k | v | o |
|---|---|---|---|---|
| xLAM (E2 / E1) | 0.78 | 0.80 | 0.73 | 0.70 |
| When2Call (E4 / E3) | 0.61 | 0.69 | 0.47 | 0.43 |

Final attention weight-norm statistics are also lower in all four projections on both datasets. These are recorded diagnostics: the gradient capture point relative to clipping was not verified. They do not measure functional importance and do not show that MLP adapters take over the role of attention adapters.

<img width="922" height="411" alt="image" src="https://github.com/user-attachments/assets/a1c2b6b7-3b19-44d2-b935-9176ca5c88d7" />


[Source: Consolidated Research Findings PDF, page 20, Figure 16: "Attention-adapter gradients with and without MLP adapters"]

### 6. SFT improves restraint and ask/decline choice, but not balanced call accuracy

| Forced-choice rate (%) | Base | E3 | E4 |
|---|---|---|---|
| Call made when needed | 94.8 | 45.1 | 37.1 |
| No call when none needed | 46.4 | 93.5 | 95.0 |
| Mean of the two | 70.6 | 69.3 | 66.1 |
| Right type (ask or decline), given no call | 45.2 | 83.7 | 84.6 |

The SFT data contained no tool-call targets, but no run varied the data, so the experiments do not isolate that as the cause.

<img width="942" height="512" alt="image" src="https://github.com/user-attachments/assets/d12f8d77-6cbc-43a6-8682-1e6f2b3e2ee9" />


[Source: Consolidated Research Findings PDF, page 10, Figure 7: "Decomposing decisions: whether to call, and which non-call to make"]

### 7. After DPO, forced-choice calling returns, mostly from the refusal side

Between E4 and E5, correct MCQ answers rise by 623, of which 614 are tool calls.

| MCQ error count | E4 | E5 |
|---|---|---|
| Needed call → cannot answer | 514 | 75 |
| Needed call → request for information | 284 | 123 |
| Unwanted call on *cannot answer* items | 44 | 159 |
| Unwanted call on *request* items | 74 | 112 |

Balanced call / no-call accuracy rises from 66.1% to 86.5% and ask/decline choice from 84.6% to 91.3%. Restraint falls, from 95.0% to 88.5%. E5's call recall remains below Base (84.6% vs 94.8%). Because several things changed between E4 and E5, the difference cannot be attributed to the DPO objective alone.

### 8. The return of tool calling is not observed under the judge

| Tool-call recall (%) | Base | E3 | E4 | E5 |
|---|---|---|---|---|
| Forced choice | 94.8 | 45.1 | 37.1 | 84.6 |
| LLM judge | 94 | 0 | 0 | 1 |

Because the SFT validation set had no call targets, validation loss could not measure call production. E4 had lower validation loss than E3 (0.317 vs 0.359) and fewer correct forced-choice calls (481 vs 584).

The two evaluations use different items and the judge was not validated, so the reason they differ is unknown.

<img width="955" height="431" alt="image" src="https://github.com/user-attachments/assets/e2a2babd-f9c9-4b0e-8474-bd91d6797033" />


[Source: Consolidated Research Findings PDF, page 13, Figure 10: "Forced-choice recall against judged generation"]

## Repository structure

```text
.
├── xLAM/        # E1, E2: code, adapters, logs, analysis
├── When2Call/   # E3, E4, E5: code, adapters, logs, analysis
├── research/    # consolidated findings, methodology, evidence tables

```

## Reproducing and inspecting the experiments

**Data preparation**

- When2Call: split `train_sft` and `train_pref` 95/5 with seed 42.
- Supervise the final assistant turn only for SFT.
- Use a maximum length of 2,048 (keep start). Invalid and over-length rows are excluded; see the row counts above.
- xLAM: 48,000 / 6,000 / 6,000 split.

**Training**
0. Train Scripts for each are provided
1. Train E1–E4 with the settings above. PEFT 0.21.2 is recorded for these runs.
2. Initialise E5 from the final E4 adapter and train on `train_pref`.
3. The final adapter of each run is the lowest-validation-loss checkpoint, which was the last step in all five.

| Run | Steps | Best validation loss |
|---|---|---|
| E1 | 2,969 | 0.0253 |
| E2 | 2,969 | 0.0227 |
| E3 | 885 | 0.3592 |
| E4 | 885 | 0.3165 |
| E5 | 533 | 0.0416 |

Validation losses are comparable only within the same dataset and objective.

**Checking results against the evidence**

- Compare each run with the stage counts, error categories and confusion matrices in the evidence tables.
- For E1 vs E2, the paired result can be recomputed from the two lists of failed test items.
- Exact reproduction is not guaranteed: full determinism was off, the Qwen training revision was not pinned, and E1 and E2 were resumed from checkpoints.

## Limitations and interpretation boundaries

- **One seed per configuration.** Test-set intervals do not describe training variability.
- **Narrow scope.** One 1.5B model, two datasets and one LoRA rank.
- **Confounded stage comparison.** E4 and E5 differ in more than the training objective.
- **Judge not validated.** Judge results are that model's classifications. Raw generated responses were not available to the analysis.
- **Forced choice is not generation.** MCQ results also depend on length normalisation.
- **No argument scoring on When2Call.** A "correct" tool-call decision does not mean correct arguments.
- **Aggregate When2Call records.** Item-level changes between E3, E4 and E5 are not available.
- **Diagnostics are descriptive.** Gradient and norm statistics do not establish mechanisms.
- **Data classification.** Tool calls written as plain text would not be distinguished from text responses.

## References

- **Base model:** Qwen2.5-1.5B-Instruct. <https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct>
- **When2Call dataset:** `nvidia/When2Call`. <https://huggingface.co/datasets/nvidia/When2Call>
- **xLAM dataset:** <https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k>
