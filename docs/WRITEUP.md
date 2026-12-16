# Where does GRPO training time go? A rollout-infrastructure profile

> **Status:** complete (E0–E6). Every number traces to a file in `results/`; nothing
> here is estimated. File paths are relative to the repository root.

## Summary

I ran GRPO (a reinforcement-learning method that scores several sampled answers per
question and pushes the model toward the better ones) on GSM8K math with a 1.5B model,
using TRL with vLLM sharing one H100, and timed every stage of every training step.
Five findings, each from repeated runs:

1. **Rollout was a third of the step, not most of it.** At baseline, generating answers
   took 33 % of a 2.27 s step; the trainer side (a scoring pass, loss, and backward)
   took 57 % (E1).
2. **Weight sync is idle time.** Copying weights into vLLM cost 0.18 s per sync (8 % of
   the step), and the GPU was busy for 2 % of it (E1, E4).
3. **Rollout time follows the longest answer.** Raising the length cap from 128 to 512
   made answers 2.2× longer on average but rollout 3.0× slower; at 512, only 40 % of
   decode slots produced a token (E3).
4. **Bigger batches are cheap to generate.** 4× the samples per step cost 1.66× the
   rollout time, while the trainer side scaled linearly (E2).
5. **Syncing less often trades speed for staleness.** Every 16 steps instead of every
   step saved 7.6 % of step time; learning looked slower, though 3 reps do not settle
   it (E4).

The instrumentation itself cost 0.4 % of step time (E0). As a stretch (E5), vLLM
generated 7.9× faster than HF `generate`, making the step 3.1× faster despite the sync
and correction pass it adds. On 200 held-out test problems (E6), one epoch of GRPO
raised strict-format accuracy from 23 % to 71 %; most of that was learning the answer
format, and format-agnostic accuracy rose a modest 5 points (66 % → 71 %).

## 1. Setup

| Item | Value | Source |
|---|---|---|
| GPU / driver / CUDA | NVIDIA H100 80GB HBM3, driver 615.71.09, torch 2.13.0+cu129 | `results/E1_breakdown/baseline/rep0/run.json` → `env` |
| Model | Qwen2.5-1.5B-Instruct, full fine-tune, bf16 mixed precision | `configs/baseline.yaml` |
| Framework | TRL 1.14.2 `GRPOTrainer`, vLLM 0.30.0 colocated on the same GPU | [DECISIONS.md](DECISIONS.md) |
| Task | GSM8K, 1,000 frozen training problems (seed 0) | `data/gsm8k_subset/manifest.json` |
| Reward | exact match on the number after `####` (1.0), plus 0.1 for the `#### <n>` format | `rlstudy/reward.py` |
| Batch | 8 prompts × 8 samples = 64 completions per step, max 256 new tokens; one generation round per step, loss computed in 8 micro-batches of 8 (64 at once ran out of memory, and so did 16 next to vLLM) | `configs/baseline.yaml` |
| KL / reference model | none (`beta = 0`) | `configs/baseline.yaml` |

## 2. Methodology

**What one training step contains.** With TRL on one GPU, a step runs strictly in
sequence in one process: copy the latest weights into vLLM (weight sync), generate
64 answers (rollout), score them (reward), run a no-grad forward pass to get the
trainer's own log-probabilities for the sampled tokens (old log-probs, used to
correct for vLLM/trainer numeric differences), compute group-relative advantages and
the loss, backpropagate, and step the optimizer. The code path is TRL's
[`GRPOTrainer`](https://github.com/huggingface/trl/blob/a01dc41fb1f09d56d8709c3ea2a2868f8c035560/trl/trainer/grpo_trainer.py) and
[`VLLMGeneration`](https://github.com/huggingface/trl/blob/a01dc41fb1f09d56d8709c3ea2a2868f8c035560/trl/generation/vllm_generation.py) (TRL v1.14.2).

**How time is attributed.** `rlstudy/timing.py` charges every nanosecond of a step
to exactly one bucket:

| Bucket | Contains |
|---|---|
| `rollout_gen` | vLLM `generate` (or HF `generate`) and converting outputs to token lists |
| `weight_sync` | `VLLMGeneration.sync_weights()`: one device-to-device copy per parameter |
| `reward` | the two reward functions (pure Python) |
| `advantage_loss` | tokenizing/padding, old-log-prob forward, advantages, and the loss forward + backward of every micro-batch |
| `optimizer_step` | `optimizer.step()` |
| `other` | the remainder: next-batch fetch, gradient clipping, `zero_grad`, LR schedule, logging |

Three rules keep the attribution honest:

1. **Wait for the GPU before reading the clock.** GPU kernels run asynchronously, so
   every span boundary calls `torch.cuda.synchronize()`. Without it, the backward
   pass's time would be charged to whichever later stage first waits on the GPU.
   `tests/test_timing.py` demonstrates both cases on a simulated GPU.
2. **Never count time twice.** TRL calls generation and rewards from inside its
   training step, so stages nest. Each stage is charged its exclusive time (its time
   minus the stages inside it), and `other` is the remainder, so buckets always sum
   to the step's wall clock.
3. **Step windows tile the run.** Each step's window runs from one `on_step_end` to
   the next, so no wall-clock time falls between steps.

**What is excluded from summaries.** The first 2 steps of every run (CUDA graph
capture and compilation warm-up) and any step captured under `torch.profiler`
(profiling slows steps; those runs are separate "profiled" arms).

**Measurement overhead (E0).** Full instrumentation (a GPU sync at every span boundary,
per-span events, and the NVML sampler) adds **0.4 %** to step time: 2.271 ± 0.010 s
vs 2.262 ± 0.012 s with only step-boundary syncs (job 13931400, 3 reps per arm,
interleaved on one GPU). Reps were paired by seed, and each pair generated exactly the
same tokens (8,557 per step in both arms), so the per-seed differences, 0.3–0.6 %,
isolate the cost of measuring. Source: `results/E0_overhead/overhead.json`.

**Repetitions.** Each configuration runs 3 times with seeds 0, 1, 2. Arms in one
experiment run interleaved in one Slurm job on one GPU. Tables report mean ± sample
standard deviation across reps; figures show min–max whiskers.

## 3. E1: Where the time goes at baseline

**Result: at baseline, generating answers is a third of the step, not most of it.
The training-side compute (an extra scoring pass, the loss forward, and backward)
takes 57%. Weight sync takes 8%, and during it the GPU is almost entirely idle.**

Source: `results/E1_breakdown/baseline/arm_summary.json` (job 13930286, H100 80GB
HBM3, 3 reps × 50 steps, first 2 steps of each dropped). Mean ± sample standard
deviation across reps.

![E1 breakdown](../results/figures/E1_breakdown.png)

| Stage | Share of step time | Seconds per step |
|---|---|---|
| Rollout generation | 33.2 ± 0.4 % | 0.752 ± 0.005 |
| Advantage + loss + backward | 57.1 ± 0.5 % | 1.295 ± 0.019 |
| ↳ backward (8 micro-batches) | | 0.653 ± 0.007 |
| ↳ loss forward (8 micro-batches) | | 0.301 ± 0.000 |
| ↳ old-log-prob forward | | 0.298 ± 0.013 |
| Weight sync | 7.8 ± 0.1 % | 0.178 ± 0.001 |
| Optimizer step | 0.8 % | 0.017 |
| Reward | < 0.1 % | 0.001 |
| Other | 1.1 % | 0.024 |
| **Whole step** | | **2.266 ± 0.014** |

Rollout throughput was 11,383 ± 296 generated tokens per second (64 completions per
step, mean length 134 tokens, 9.8 % cut off at the 256-token cap).

**How busy the GPU is inside each stage.** A separate profiled run captured steps
20–21 with `torch.profiler` and measured the fraction of each stage during which any
GPU kernel or memory copy was running
(`results/E1_breakdown/baseline_profiled/rep0/profile_busy.json`):

| Stage | GPU busy |
|---|---|
| Weight sync | 2.0 % |
| Rollout generation | 65.7 % |
| Old-log-prob forward | 83.4 % |
| Loss forward | 75.4 % |
| Backward | 90.5 % |
| Optimizer step | 93.2 % |

The profiler adds CPU overhead of its own: profiled rollout steps took 0.91–0.95 s
against 0.75 s unprofiled, so idle fractions for CPU-heavy stages like rollout are
upper bounds. Weight sync is the exception: it took 0.18 s with and without the
profiler, so its 2.0 % figure is not a profiler artifact.

**Mechanism.**

- *Why training compute outweighs generation here.* Generation is decode: one token
  per sequence per model pass, but all 64 sequences advance together, so the GPU
  processes 64 tokens per pass. The training side must run full forward and backward
  passes over every prompt and completion token, about 64 × (prompt + completion)
  tokens. Backward costs roughly twice a forward. Add the separate no-grad forward
  that TRL runs to correct for vLLM/trainer numeric differences (0.298 s, 13 % of the
  step), and the trainer side is about 1.7 × the generation time. With short
  completions (mean 134 tokens) generation has little to amortize; E3 tests what
  longer generations do to this balance.
- *Why weight sync is slow and idle.* The sync pushes 338 separate tensors (3.09 GB in
  bf16; `results/env/model_param_count.json`) through vLLM's `load_weights`, one call
  per tensor. The GPU did 7.1 ms of kernel work across two syncs, about 3.5 ms per sync,
  yet each sync took about 180 ms. That is about 0.53 ms per tensor of host-side work
  while the GPU waits. *(Inference: I did not time the Python loop separately; the
  attribution to per-tensor overhead rests on the GPU being idle 98 % of the span.)*
- *Why the rollout GPU is idle a third of the time.* vLLM's scheduler, sampling, and
  output processing run on the CPU between GPU steps, and with 64 short sequences each
  decode step is small. *(Partly speculative: the profiler inflates CPU time, see
  above.)*
- *Reward is free.* Exact-match checking on 64 strings is about 1 ms.

**A measurement lesson.** NVML, the driver's utilization counter, reported about 80 %
GPU utilization inside weight-sync spans
(`nvml_util_by_span.weight_sync` in the same `arm_summary.json`), while the profiler
measured 2 %. NVML averages over a window of up to one second, longer than the 0.18 s
sync, so it reports the backward pass that ran just before. Sub-second stages need
kernel-level traces, not utilization counters.

**Does training work at all?** Yes. The fraction of sampled answers that are exactly
correct rose from 0.309 ± 0.013 over the first 10 steps to 0.588 ± 0.061 over the
last 10. This is the training batch, not a held-out evaluation, and the study does
not chase accuracy.

![E1 reward](../results/figures/E1_reward.png)

## 4. E2: Rollout throughput vs samples per prompt

**Result: 4× more samples per step cost only 1.66× more rollout time, because decode
gets cheaper per token as the batch grows. The training side scales linearly, so
bigger groups shift the bottleneck further toward training.**

Source: `results/E2_group_size/{G4,G8,G16}/arm_summary.json` (job 13930287, arms
interleaved on one GPU, 3 reps each). Prompts per step stay at 8, so G = 4, 8, 16
means 32, 64, 128 completions per step.

![E2 throughput](../results/figures/E2_throughput.png)
![E2 breakdown](../results/figures/E2_breakdown.png)

| G | Completions | Step (s) | Rollout (s) | Trainer side (s) | Generated tok/s | Rollout share | Zero-signal groups |
|---|---|---|---|---|---|---|---|
| 4 | 32 | 1.517 ± 0.012 | 0.655 ± 0.010 | 0.649 ± 0.004 | 6,600 ± 639 | 43.2 % | 20.6 % |
| 8 | 64 | 2.291 ± 0.029 | 0.765 ± 0.015 | 1.304 ± 0.014 | 11,179 ± 143 | 33.4 % | 10.2 % |
| 16 | 128 | 3.958 ± 0.044 | 1.089 ± 0.014 | 2.601 ± 0.030 | 17,534 ± 101 | 27.5 % | 7.1 % |

"Trainer side" is the `advantage_loss` bucket. A *zero-signal group* is a prompt whose
G samples all got the same reward, so all their advantages are zero and they teach the
model nothing.

**Mechanism.**

- *Rollout is sub-linear.* Each decode step reads all 3 GB of weights from GPU memory
  whether it advances 32 sequences or 128, so at these batch sizes a decode step's cost
  is dominated by memory traffic, not arithmetic. More sequences per step share that
  fixed cost: per decode position of the longest sample, a step took 2.6 ms at 32
  sequences, 3.0 ms at 64, and 4.3 ms at 128 (`rollout_ms_per_longest_token`). As in
  E3, the longest sample (about 253–256 tokens in every arm) sets the number of steps.
  *(The memory-traffic explanation is an inference from this sub-linear scaling; I did
  not measure memory bandwidth with hardware counters.)*
- *Training is linear.* The loss forward and backward process every token of every
  completion, and the micro-batch size is fixed at 8, so doubling completions doubles
  the number of micro-batches: 0.649 → 1.304 → 2.601 s.
- *Larger groups waste fewer samples.* With G = 4, 20.6 % of groups had no learning
  signal; with G = 16, 7.1 %. Larger G costs more trainer time per step but makes more
  of the generated samples useful.

**Reproducibility.** The G8 arm is the same configuration as E1's baseline, run in a
different job: 2.291 ± 0.029 s per step here vs 2.266 ± 0.014 s in E1 (1.1 % apart).

## 5. E3: Generation-length cap

**Result: raising the cap from 128 to 512 tokens made answers 2.2× longer on average
but made rollout 3.0× slower, because a batch generates until its longest answer
finishes. At 512 tokens, rollout rises to 38 % of the step.**

Source: `results/E3_gen_length/{len128,len512}/arm_summary.json` (job 13930288, both
arms interleaved on one GPU, 3 reps each). The 256-token row is E1's baseline from a
different job (13930286) on the same node type, so compare it with care.

![E3 breakdown](../results/figures/E3_breakdown.png)

| Cap | Step (s) | Rollout share | Rollout (s) | Generated tok/s | Mean length | Longest length | Slot occupancy | Hit the cap |
|---|---|---|---|---|---|---|---|---|
| 128 | 1.632 ± 0.012 | 26.0 ± 0.1 % | 0.425 | 12,719 ± 198 | 84 | 128 | 0.66 | 25.4 % |
| 256 (E1) | 2.266 ± 0.014 | 33.2 ± 0.4 % | 0.752 | 11,383 ± 296 | 134 | 255 | 0.53 | 9.8 % |
| 512 | 3.386 ± 0.078 | 38.2 ± 0.2 % | 1.294 | 9,077 ± 128 | 184 | 461 | 0.40 | 1.1 % |

*Slot occupancy* is the generated tokens divided by (64 samples × the longest sample's
length): the fraction of the batch's decode positions that produced a real token.

**Mechanism.** vLLM generates all 64 samples together, one token per sample per decode
step, and the round ends only when the longest sample finishes. So rollout time is
set by the longest sample: 2.8–3.3 ms per decode position of the longest sample at
every cap. As short answers finish, the batch thins out, and the remaining decode
steps carry fewer sequences. At a cap of 512 the longest answer averaged 461 tokens
against a mean of 184, so only 40 % of decode slots did useful work, and throughput
fell 29 % from the 128-token arm. Per decode step, time does drop as the batch thins
(3.3 → 2.8 ms), but far less than the number of active sequences does, because each
decode step has a fixed cost (reading the weights from memory, launching kernels,
scheduling) that does not shrink with the batch.

The trainer side grows too (0.985 → 1.870 s), since the loss forward and backward run
over every generated token. Weight sync does not depend on length (0.179 s in both
arms), so its share falls from 11.0 % to 5.3 %.

**Learning signal.** Short caps truncate answers: 25 % hit the 128-token cap, and the
correctness of the first 10 steps was 0.161 at 128 vs 0.383 at 512, because a
truncated answer usually loses its `####` line. Cutting generation length is the
cheapest rollout speed-up, but it also removes reward signal.

## 6. E4: Weight-sync cost and GPU idleness

**Result: one sync costs 0.18 s no matter how often it runs, and the GPU is idle for
98 % of it. Syncing every 16 steps instead of every step saves 7.6 % of step time, but
the sampler then generates from stale weights, and learning looked slower (not
statistically settled at 3 reps).**

Source: `results/E4_sync_freq/{sync1,sync4,sync16}/arm_summary.json` (job 13930289,
arms interleaved on one GPU, 3 reps × 64 steps each); GPU busy fractions from
`results/E4_sync_freq/{sync1,sync16}_profiled/rep0/profile_busy.json` (steps 32–33,
a sync step for both schedules). vLLM sleep mode was off in every arm: with it on, TRL re-pushes the weights before
every generation regardless of schedule ([`vllm_generation.py#L586-L590`](https://github.com/huggingface/trl/blob/a01dc41fb1f09d56d8709c3ea2a2868f8c035560/trl/generation/vllm_generation.py#L586-L590)).

![E4 sync per step](../results/figures/E4_sync_per_step.png)

| Sync every | Step (s) | Sync per step (s) | Cost of one sync (s) | Syncs counted | GPU busy during sync | Correct, first 10 → last 10 steps |
|---|---|---|---|---|---|---|
| 1 step | 2.287 ± 0.016 | 0.179 | 0.179 ± 0.003 | 62 | 1.9 % | 0.314 → 0.654 ± 0.029 |
| 4 steps | 2.159 ± 0.013 | 0.045 | 0.185 ± 0.011 | 15 | — | 0.280 → 0.642 ± 0.039 |
| 16 steps | 2.113 ± 0.009 | 0.009 | 0.179 ± 0.000 | 3 | 1.9 % | 0.243 → 0.590 ± 0.075 |

**Mechanism.**

- *Sync cost is fixed per sync.* Every sync pushes the same 338 tensors (3.09 GB), so
  its cost does not depend on how long it has been since the last one. Amortizing it
  over k steps divides the per-step cost by k, and the step time falls by almost
  exactly the sync time saved (2.287 → 2.113 s, a 0.174 s drop against 0.170 s less
  sync per step). Rollout and training times are unchanged across arms (0.77–0.78 s
  and 1.29 s).
- *The GPU is idle during sync.* In both profiled arms the GPU ran kernels for 1.9 %
  of the sync span, matching E1's 2.0 %. The data movement itself is a few
  milliseconds of GPU work; the rest is host-side, per-tensor work in
  `VLLMGeneration.sync_weights` → vLLM `load_weights`, one call per tensor.
  *(Inference, as in E1.)*
- *Can sync overlap with other work?* On this colocated setup, not without code
  changes: TRL runs sync, generation, and training strictly one after another in one
  Python process, and sync is CPU-bound, so the idle GPU has nothing queued to run.
  Two measured facts suggest where the headroom is: the GPU work in a sync is about
  3.5 ms, and the sync takes about 180 ms. *(Speculative: batching all tensors into one
  `load_weights` call, or copying one flat buffer, should close much of that gap. Not
  built or measured here; see [FUTURE.md](FUTURE.md).)*
- *Staleness has a learning cost.* With k = 16, the sampler generates steps 1–15 from
  the starting weights, while the trainer has moved on. TRL's importance-sampling
  correction reweights for this, but early correctness was lower (0.243 vs 0.314 over
  the first 10 steps) and the final window was lower and noisier (0.590 ± 0.075 vs
  0.654 ± 0.029). With 3 reps the final-window ranges overlap, so this is suggestive,
  not established.

## 7. E5 (stretch): vLLM vs HF generate as the rollout backend

**Result: vLLM generated 7.9× more tokens per second than HF `generate`, making the
whole step 3.1× faster, even though vLLM adds a weight sync and an extra scoring pass
that HF generate does not need.**

Source: `results/E5_backend/{vllm,hf_generate}/arm_summary.json` (job 13931904, arms
interleaved on one GPU, 3 reps each). SGLang was dropped: TRL has no SGLang path
([DECISIONS.md](DECISIONS.md), [FUTURE.md](FUTURE.md)).

![E5 breakdown](../results/figures/E5_breakdown.png)

| Backend | Step (s) | Rollout (s) | Generated tok/s | Trainer side (s) | ↳ old-log-prob pass (s) | Weight sync (s) | Correct, last 10 steps |
|---|---|---|---|---|---|---|---|
| vLLM | 2.278 ± 0.018 | 0.761 ± 0.007 | 11,244 ± 246 | 1.292 ± 0.015 | 0.293 | 0.182 | 0.588 ± 0.061 |
| HF generate | 7.046 ± 0.148 | 6.013 ± 0.137 | 1,422 ± 33 | 0.990 ± 0.011 | — | — | 0.601 ± 0.039 |

The chart shows shares; note that the HF step is 3.1× longer in absolute time.

**Mechanism.**

- *What vLLM costs.* With vLLM, the sampler is a separate copy of the model, so each
  step pays a weight sync (0.182 s) and a no-grad pass where the trainer recomputes
  the sampled tokens' probabilities to correct for vLLM's slightly different numerics
  (0.293 s). With HF generate the trainer model *is* the sampler, so neither exists; the
  trainer side is 0.30 s shorter (0.990 vs 1.292 s), which is the missing pass.
- *What vLLM buys.* Per decode position of the longest sample, HF generate took 23.6 ms
  against vLLM's 3.0 ms (`rollout_ms_per_longest_token`). vLLM runs decode through
  captured CUDA graphs and a paged KV cache, while HF generate pays Python and
  kernel-launch overhead on every token. *(The per-feature attribution is inference;
  only the totals were measured.)* The 5.25 s saved in rollout outweighs the 0.47 s
  vLLM adds by more than 10×.
- *Same learning.* Both backends sample from the same policy, and training-batch
  correctness ended within noise (0.588 ± 0.061 vs 0.601 ± 0.039).

**Reproducibility across jobs.** The vLLM arm is E1's baseline configuration for the
third time: 2.278 s here, 2.266 s in E1 (job 13930286), 2.291 s in E2 (job 13930287),
within 1.1 % of each other.

## 8. E6: Held-out accuracy before and after training

**Result: on 200 held-out GSM8K test problems, GRPO raised accuracy under the
training's strict answer format from 23 % to 71 % in one pass over the training data.
Most of that is the model learning the format; format-agnostic accuracy rose a modest
5 points, from 66 % to 71 %.**

Source: `results/E6_heldout/summary.json` (jobs 13943559 and 13944626, one H100; built
by `python -m rlstudy.heldout_summary`), with every individual answer in each model's
`eval.json`. The 200 problems come from GSM8K's test split and were never trained on
(`data/gsm8k_subset/manifest.json`). Decoding is greedy, one answer per problem, with a
512-token budget. Training used E1's baseline configuration.

| Model | Strict accuracy | Format-agnostic accuracy | Format rate |
|---|---|---|---|
| Base Qwen2.5-1.5B-Instruct | 23.0 % | 66.0 % | 33.5 % |
| GRPO, 50 steps (3 seeds) | 66.8 ± 2.5 % | 66.8 ± 2.5 % | 97.5 ± 1.3 % |
| GRPO, 125 steps = 1 epoch (3 seeds) | 71.2 ± 2.6 % | 71.0 ± 2.3 % | 98.2 ± 0.6 % |

- *Strict* is the training reward: the number after the last `####` must be correct.
- *Format-agnostic* (lenient) accepts the last number anywhere in the answer.
- *Format rate* is the share of answers ending in a well-formed `#### <number>` line.

**Paired tests against the base model** (same 200 problems; exact McNemar test on
problems that flipped):

| Model | Strict: gained / lost (p) | Format-agnostic: gained / lost (p) |
|---|---|---|
| 50 steps, seeds 0/1/2 | +90/−8, +100/−10, +98/−7 (all p < 10⁻¹⁷) | +19/−23 (0.64), +26/−21 (0.56), +24/−20 (0.65) |
| 125 steps, seeds 0/1/2 | +107/−5, +102/−7, +99/−7 (all p < 10⁻²¹) | +29/−14 (0.03), +23/−14 (0.19), +23/−17 (0.43) |

**Interpretation.**

- *The base model could already do most of this math; it did not follow the answer
  format.* It got 66 % right by the lenient rule but wrote the required `####` line only
  33.5 % of the time. GRPO's reward pays only for correct answers in that format, so the
  first thing training learns is the format: by 50 steps, 97.5 % of answers use it, and
  strict accuracy matches lenient accuracy.
- *Better math came later and is modest.* At 50 steps the format-agnostic flips are
  balanced (no gain). After a full epoch, all three seeds gained more problems than they
  lost (net +15, +9, +6), for a mean of 71.0 % vs 66.0 %, but only one seed's gain is
  significant on its own. With 200 problems, one problem is 0.5 points, so I report this
  as a consistent but modest improvement, not an established one.
- *Why this matters for the systems study.* The verifiable reward did its job, and the
  loop trains a real policy improvement. It also shows why an accuracy number from RL
  should always be split into format and content before it is quoted.

## 9. What I'd build differently in a rollout system

Every claim cites the experiment that supports it. Anything not directly measured is
marked *(speculative)*. Scope caveat for all of them: one H100, a 1.5B model, short
math answers (mean 134 tokens at the baseline cap). At larger models or longer
reasoning traces the balance between rollout and training will differ (E3 already
shows rollout's share rising with length).

1. **Make weight sync a bulk transfer, not a per-tensor loop.** A sync took 0.18 s, and
   the GPU was busy for only 2 % of it, about 3.5 ms of real work (E1, E4). The cost
   comes from pushing 338 tensors one call at a time, not from moving 3 GB. I would
   pack the weights into one contiguous buffer, or at least batch them into a single
   `load_weights` call, and measure the sync again. *(Speculative: the expected saving
   is the gap between 180 ms and the ~3.5 ms of GPU work; not built here.)*
2. **Measure staleness before trading it for speed.** Syncing less often saved 7.6 % of
   step time but appeared to slow learning (E4). Any asynchronous or off-policy rollout
   design should log, per step, how many optimizer steps old the sampler's weights are
   (this study's `sampler_staleness` metric) next to reward, so the speed/quality
   trade is visible instead of assumed. Fix (1) first: a cheap sync removes most of the
   reason to sync less often. *(The combination is speculative.)*
3. **Schedule rollouts around the longest sample.** Rollout time tracks the longest
   completion, and at a 512-token cap only 40 % of decode slots produced a token (E3).
   I would refill freed slots with new prompts while long samples finish, or bucket
   prompts by expected length, instead of waiting for the slowest sample in a fixed
   batch. *(Speculative: the measured occupancy bounds the opportunity; the remedies
   were not built.)*
4. **Generate in bigger batches; the GPU has room.** Four times the completions per step
   cost only 1.66× the rollout time (E2), and larger groups also wasted fewer samples
   on zero-advantage groups (20.6 % at G = 4 vs 7.1 % at G = 16). For a fixed budget I
   would push batch size up before adding rollout hardware.
5. **At this scale, optimize the trainer side first.** The scoring pass, loss forward,
   and backward were 57 % of the step; rollout was 33 % (E1). Within that, 0.30 s per
   step (13 %) is a no-grad forward that exists only because the sampler and trainer
   compute slightly different probabilities (E1). Together with the weight sync, the
   separate sampler adds 0.47 s per step (E5), which is still more than 10× cheaper than
   generating with the trainer model itself (E5: HF generate's rollout took 6.0 s vs
   vLLM's 0.76 s). So keep a dedicated inference engine, but give it numerics the
   trainer can trust, which would remove the correction pass. *(Speculative: matched
   numerics were not built or measured.)*
6. **Instrument with kernel traces, not utilization counters.** NVML reported 80 %
   utilization during sync; kernel traces showed 2 % (E1). For any stage shorter than
   a second, utilization counters describe the neighbouring stage. Timing that waits
   for the GPU at each boundary cost only 0.4 % (E0), so there is little reason not to
   leave it on.
