# ENVWORTH pre-registration (write dates in when you freeze this; do not edit after the `full` runs start)

**Question.** Can training-free measurements on the untrained model predict the value of an RL environment (to the model being trained and to other skills), well enough to select better training mixtures than chance?

## Design (fixed)
* Pack: 20 train + 6 holdout procedural environments, 7 human categories. Holdouts are never trained on.
* θ0 = Qwen2.5-0.5B-Instruct + format-only RL (no correctness reward). All arms start from θ0.
* Atlas: GRPO on a single env, `steps` steps, 2 seeds; greedy paired evaluation on all envs; `T[i,j] = acc_j(θ_i) - acc_j(θ0)`. Null runs: random reward.
* Price tags (θ0 only): `mixed_i` (fraction of GRPO groups with mixed outcomes), raw/sign cosine of per-env GRPO gradients (fixed LoRA parametrisation), representation cosine, same-category indicator.
* Selection: m envs, facility-location greedy over holdout targets; compute-matched mixtures; GSM8K (greedy) as external check.

## Hypotheses and decision rules
* **H1 reliability.** Test-retest Spearman of column-centred off-diagonal T between seeds >= 0.3. *If false: stop; the atlas is noise at this scale. Increase steps/eval items; do not run downstream analyses.*
* **H2 structure.** Participation ratio of the centred atlas is well below its maximum, and same-category pairs explain only part of the structure (report effect sizes; no threshold).
* **H3 pricing.** Mean per-target Spearman (training envs ranked by predicted vs measured transfer to each target) for `mixed x cos` has a 95% bootstrap CI (over targets) excluding 0 and exceeds same-category and representation-cosine baselines (paired bootstrap CI of the difference excluding 0).
* **H4 payoff.** At fixed total steps, mean holdout gain of `proxy_fl` mixtures exceeds `random` mixtures (bootstrap over runs, 95% CI excluding 0). Report the share of the oracle-vs-random gap captured. GSM8K reported as secondary; direction only.
* **H5 portability.** Mean per-target Spearman of teacher rankings between 0.5B and 1.5B atlases (on `port_envs`) > 0 with CI excluding 0.

## Choices fixed in advance (to prevent forking paths)
* Primary metric for H3 is per-target ranking, not pooled correlation.
* Alignment form (raw vs sign) is chosen from the *atlas* (not from mixture outcomes).
* Facility-location is the primary selection objective; the additive form is an ablation.
* Environments with no difficulty band at theta0 are dropped and reported, not tuned.

## Always reported
Null results; the reliability numbers; every environment dropped; all arms and seeds; the full cost ledger.

## Deviations log
(append here with dates)
