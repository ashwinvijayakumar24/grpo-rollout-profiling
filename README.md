# Profiling the Rollout Path of LLM Reinforcement Learning

[![CI](https://github.com/ashwinvijayakumar24/grpo-rollout-profiling/actions/workflows/ci.yml/badge.svg)](https://github.com/ashwinvijayakumar24/grpo-rollout-profiling/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

In reinforcement learning for language models, the model writes many answers (the
*rollout*), a program scores them, and the model is updated toward the better ones. This
project puts a stopwatch on every stage of that loop. It trains Qwen2.5-1.5B on grade-school
math (GSM8K) with the GRPO algorithm, using TRL as the trainer and vLLM as the sampler on
one shared NVIDIA H100.

**Main finding:** I expected writing answers to dominate. It took only a third of each
2.27-second step. The trainer side took 57%, and copying the new weights into vLLM took
another 8%, with the GPU idle for 98% of that copy.

![Where a GRPO step's wall-clock time goes](results/figures/E1_breakdown.png)

**Want the full story?** Read the [write-up](docs/WRITEUP.md), which explains the cause
behind each number and marks what is inference.

## Results

| Question | Answer | Evidence |
|---|---|---|
| Where does a step's time go? | Rollout 33%, scoring pass + loss + backward 57%, weight sync 8% | [E1](docs/WRITEUP.md#3-e1-where-the-time-goes-at-baseline) |
| What do more samples per prompt cost? | 4× the samples took 1.66× the rollout time, but 4× the trainer time | [E2](docs/WRITEUP.md#4-e2-rollout-throughput-vs-samples-per-prompt) |
| What do longer answers cost? | Raising the cap from 128 to 512 tokens made answers 2.2× longer and rollout 3.0× slower | [E3](docs/WRITEUP.md#5-e3-generation-length-cap) |
| What does weight sync cost? | 0.18 s each time. Syncing every 16 steps saves 7.6% of step time, but learning looked slower | [E4](docs/WRITEUP.md#6-e4-weight-sync-cost-and-gpu-idleness) |
| Is a separate sampler worth it? | Yes. vLLM generates 7.9× faster than Hugging Face `generate`, and the whole step is 3.1× faster | [E5](docs/WRITEUP.md#7-e5-stretch-vllm-vs-hf-generate-as-the-rollout-backend) |
| Did the model learn? | Held-out accuracy rose from 23% to 71%, but mostly by learning the answer format. Ignoring format, it rose from 66% to 71% | [E6](docs/WRITEUP.md#8-e6-held-out-accuracy-before-and-after-training) |
| Does measuring slow it down? | By 0.4% | [E0](docs/WRITEUP.md#2-methodology) |

Three things I would carry into another system:

- **Weight sync is slow because of how it is called, not how much it moves.** It pushes 338
  tensors one call at a time. The GPU does about 3.5 ms of work in a 180 ms sync.
- **Rollout time follows the longest answer, not the average.** At the 512-token cap, only
  40% of the batch's decode slots produced a token.
- **Utilization counters mislead on short stages.** The driver's counter (NVML) reported the
  GPU 80% busy during sync. Kernel traces showed 2%, because the counter averages over a
  window longer than the sync itself.

## How it works

- **Timer** ([`timing.py`](rlstudy/timing.py)). GPU work runs asynchronously, so the timer
  waits for the GPU at each stage boundary. Nested stages are charged only their own time,
  so the stages always add up to the step's wall clock.
- **Trainer hooks** ([`instrumented.py`](rlstudy/instrumented.py)). A subclass of TRL's
  `GRPOTrainer` wraps each stage and controls how often weights are synced.
- **GPU activity** ([`gpumon.py`](rlstudy/gpumon.py)). Separate profiled runs use
  `torch.profiler` traces to measure how busy the GPU is inside each stage.
- **Experiment runner** ([`experiment.py`](rlstudy/experiment.py)). The settings being
  compared are interleaved in one Slurm job on one GPU, with matching seeds.

TRL supplies the GRPO algorithm and vLLM the generation. The instrumentation, sync schedule,
rewards, experiment runner and analysis are in this repo.

## Try it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). No GPU is needed to run the tests
or rebuild every table and chart from the committed traces.

```bash
git clone https://github.com/ashwinvijayakumar24/grpo-rollout-profiling.git
cd grpo-rollout-profiling
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[train,analysis,dev]"

make test              # 104 fast tests, under a minute
make analyze figures   # rebuild tables and charts from results/
```

Training needs an NVIDIA GPU and the CUDA 12.9 builds of PyTorch and vLLM 0.30. The exact
install is in [`setup_pace_env.sh`](scripts/setup_pace_env.sh). Runs allocated up to about
55 GB of GPU memory at the baseline settings.

```bash
make baseline          # three baseline runs, written to scratch/results/
```

## Layout

| Path | Contents |
|---|---|
| [`rlstudy`](rlstudy) | Timer, instrumented trainer, rewards, runner, analysis, charts |
| [`configs`](configs) | Baseline settings and one file per experiment |
| [`results`](results) | Per-step traces, summaries and figures. Each run records its job ID, GPU, seed and commit |
| [`scripts`](scripts) | Slurm jobs and environment setup for Georgia Tech's PACE cluster |
| [`data`](data/gsm8k_subset) | The fixed GSM8K subset: 1,000 training and 200 held-out problems |

## Limits

- One GPU type, one 1.5B model, and short answers (134 tokens on average). Rollout's share
  already grows with answer length here, so expect a different balance for long reasoning.
- Three runs per setting. That is enough for the timings, which vary by less than 3%, but not to
  settle whether syncing less often hurts learning.
- The format-independent accuracy gain is modest. All three full-epoch runs improved, but
  only one gain is statistically significant on its own.
- Git history was rewritten once, so commit IDs inside `results/` are the old ones.
  [`commit_map.txt`](results/env/commit_map.txt) maps them to current commits.

## More

[Framework decision](docs/DECISIONS.md) (why TRL over veRL) ·
[Progress log](docs/PROGRESS.md) (every job, including failures) ·
[Original plan](docs/PLAN.md) · [Future work](docs/FUTURE.md)

The larger follow-up is
[rl-post-training-systems](https://github.com/ashwinvijayakumar24/rl-post-training-systems),
where generation and training run at the same time on separate GPUs.

## License

[MIT](LICENSE)
