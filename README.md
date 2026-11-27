# ENVWORTH — What is an RL environment worth?
Pricing open RL environments without training them: an open 26-environment procedural pack, a measured transfer atlas, training-free price tags (learnability + gradient alignment), and a compute-matched test of price-guided environment selection.
See `PREREG.md` for hypotheses and decision rules. Models: Qwen2.5-0.5B-Instruct (main), Qwen2.5-1.5B-Instruct (portability). Everything runs on Modal GPUs from VS Code notebooks.

## Run
`pip install modal pandas matplotlib numpy` -> `modal setup` -> open notebooks in order. Set `PROFILE` in notebook 00 (`"pilot"` first, then `"full"`).
```
00_setup_budget            deploy, warm-up, smoke test, cost projection vs cap
01_environment_pack        envs, shared start point theta0 (format-only RL), difficulty bands
02_transfer_atlas          train on each env, evaluate everywhere, reliability gate (H1), structure (H2)
03_pricing                 price tags from theta0; do they predict the atlas? (H3), leave-one-env-out
04_selection_portability   compute-matched mixtures (H4), GSM8K, 0.5B->1.5B (H5), release artefacts
```
Profiles (`lab/profiles.py`): **pilot** ~$4-6 (6 train + 2 holdout envs); **full** ~$45-60 projected (confirm with the smoke test; ~$40 of headroom for a 3rd seed or reruns). Each profile has its own Modal app/Volume/results.

## Status of this code
Tested on CPU: all 26 generators + verifiers (determinism, oracle answers, cross-checks, balanced binary answers), the analysis library on a planted synthetic world, the notebook analysis cells end-to-end on synthetic outputs, notebook syntax.
**Not run on GPU** (none available where it was written). Pins: torch 2.6.0, transformers 4.51.3, peft 0.15.2, accelerate 1.6.0, datasets 3.2.0. Expect to fix small API issues in the smoke test. Cost figures in the profiles are projections until you measure s/step.

## Limits
Single base-model family; small models; 2 seeds; programmatic environments (not agentic); first-order gradient alignment is a heuristic; a null result on pricing is a valid outcome and is reported as such.
