# Future work (out of scope for this study)

Ideas that came up and were deliberately not pursued, so the study stays small.

- **SGLang as a rollout backend.** TRL has no SGLang path, and SGLang 0.5.20 needs
  CUDA 13 and its own environment. Dropped from E5. (DECISIONS.md)
- **Adapter-only weight sync for LoRA.** TRL merges the adapter and sends all base
  weights to vLLM on every sync. Sending only the adapter (as veRL can via
  `add_lora`) should be much cheaper. Worth building only after E4 measures how big
  the sync cost actually is. ([`vllm_generation.py#L446-L469`](https://github.com/huggingface/trl/blob/a01dc41fb1f09d56d8709c3ea2a2868f8c035560/trl/generation/vllm_generation.py#L446-L469))
- **Using the from-scratch `llm_serving_layer` as the rollout engine.** A possible E5
  arm. Only if E1–E4 finish early.
- **Bulk weight sync.** E1/E4 measured a 0.18 s sync with ~3.5 ms of GPU work: pack
  the 338 tensors into one buffer (or one batched `load_weights` call) and re-measure.
  First thing to build if this study continues.
- **Slot refill / length bucketing in rollout.** E3 measured 40 % decode-slot occupancy
  at a 512-token cap.
- **Held-out evaluation of the E4 arms.** E6 scored the baseline configuration on
  held-out problems, but the E4 sync intervals were compared only on training-batch
  correctness. Scoring those arms the same way, with more reps, would show whether the
  staleness effect is real.
