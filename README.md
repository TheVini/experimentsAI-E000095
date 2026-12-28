# E000095 — Does a fixed Hadamard rotation of each ternary layer's input reduce the ternary loss penalty of a small character GPT trained from scratch?

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000095 |
| Techniques | Walsh-Hadamard rotation, ternary quantization-aware training (absmean, straight-through), AdamW, independent tuning draws per arm, one-sided Welch contrast with Holm |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered contrast with equal tuning (12 independent trials of 3 tuning seeds per arm) and 10 seeds per arm at two widths, designed so that the ternary penalty is measured in the same experiment: the 95% bootstrap intervals of the relative reduction, [-5.5%, +6.7%] at d_model 64 and [-11.9%, +2.7%] at 128, exclude the 25% threshold by a wide margin; Gives a clear negative result for a transfer from post-training quantization: a fixed Hadamard rotation of the input of ternary layers, which rescues 1.7B ternary conversions after training, does nothing when the model is trained from scratch at this scale (rotated minus plain ternary -0.0014 [-0.0137, +0.0110] and +0.0042 [-0.0033, +0.0116] nats/char); Reproduces the ternary penalties of E000029 at two widths in a new set of seeds and tuning draws (0.1765 and 0.0924 nats/char) / − One kind of rotation (fixed random-sign Hadamard before every ternary layer, absmean scale per matrix); learned rotations, rotations in some layers only, or per-channel scales are not tested, so the result does not say that no rotation can help; A small character GPT (0.2 to 0.8 million parameters), 1 500 steps, one corpus, two widths; the effect of rotations on outlier-heavy large models is outside this setting, and at d_model 256 the penalty is already small; The rotation is a dense matmul here and made each run 23% slower (27 s against 22 s); no speed advantage of a fast transform is measured; only the null direction is tested with a pre-registered threshold (the equivalence of rotated and plain ternary is exploratory) |
| Potential benefits | Spares the cost of adding a Hadamard rotation to ternary quantization-aware training of small models: no measurable benefit at two widths, plus a 23% slowdown in this implementation |
| Processing time | 01:39:46 |
| Conclusion | H1 is not supported, and clearly so: a fixed random-sign Hadamard rotation of the input of each ternary layer does not reduce the ternary loss penalty of the character GPT at either width. At d_model 64 the penalty is 0.1765 nats/char without the rotation and 0.1752 with it (relative reduction +0.8%, 95% bootstrap CI [-5.5%, +6.7%]); at d_model 128 it is 0.0924 and 0.0966 (reduction -4.5% [-11.9%, +2.7%]); the contrast L = P_rot - 0.75 P_tern is +0.0428 [+0.0321, +0.0534] and +0.0273 [+0.0204, +0.0341], so the 25% reduction is far from shown (Holm p = 1) and the upper limits of the intervals (6.7% and 2.7%) exclude it. The direct difference rotated - plain ternary is -0.0014 nats/char [-0.0137, +0.0110] at 64 and +0.0042 [-0.0033, +0.0116] at 128 (exploratory), i.e. no effect in either direction larger than about 0.012, while the rotation costs 23% more time per run (27 s against 22 s, a dense matmul here). The ternary penalties themselves reproduce E000029 (0.178 and 0.118 there). The expectation written before the run (a positive reduction below 25%, possibly near 25% at d_model 64) was wrong: the reduction is about zero. No run diverged (60 final runs). |
| Concluded on | 2026-12-26 |
| Fields that may benefit | quantization, transformers |
| Relevance at conclusion | 2.28N 2.5 · E 2.5 · R 3 · T 1.25 · A 1 · C 3 |
| Relevance at last commit | 2.28N 2.5 · E 2.5 · R 3 · T 1.25 · A 1 · C 3 |
| DOI (Zenodo) | [10.5281/zenodo.25664484](https://doi.org/10.5281/zenodo.25664484) (all versions); v1.0.1: [10.5281/zenodo.25701706](https://doi.org/10.5281/zenodo.25701706); v1.0.0: [10.5281/zenodo.25664485](https://doi.org/10.5281/zenodo.25664485) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000095](https://huggingface.co/datasets/Vigomba/experimentsAI-E000095) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

> **ERS re-scored on 2026-12-27:** ERS at conclusion 2.40 to 2.28 (E 3.0 to 2.5). Results, code and data are unchanged; only the relevance score was revised after a review of identical score vectors (see section 5 and `experiment.yaml`, `rescored_on`). The six components (N novelty, E evidence, R reproducibility, T readiness, A applicability, C timeliness) are shown under each ERS in the tables.

Status: **concluded** · Concluded on: 2026-12-26 · ERS at conclusion: 2.28 · ERS at last commit: 2.28 · Total processing time: 01:39:45 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · New experiment (queue of 2026-12-25) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000095` before the first tuning run.

## 1. Intention and hypothesis

Post-training conversion of a language model to ternary weights benefits strongly from a random Hadamard rotation: one 2026 paper reports that it lowers the perplexity of a 1.7B ternary post-training conversion from 1245.9 to 119.8 [1], and random Hadamard rotations are standard in post-training quantization [3]; BitNet v2 trains a ternary-weight model from scratch and applies the Hadamard transform before the quantization of activations, not of the weights' input basis [2]. The searches of 2026-12-26 found no test of a fixed rotation placed before ternary layers in quantization-aware training from scratch at small scale, which is the setting of this repository (E000029: the ternary penalty of the character GPT is 0.178 nats/char at d_model 64 and 0.118 at 128 with AdamW).

- **Model (as E000029):** character GPT, 4 layers, 4 heads, context 128, dropout 0.1, Tiny Shakespeare character level (90% / 5% / 5% contiguous split); the 16 hidden matrices (qkv, proj, fc, out of each block) are absmean-ternary (BitNet b1.58 scale, straight-through estimator, latent weights in fp32); embeddings, LayerNorm and lm_head stay in full precision.
- **Arms (6):** `fp_d64`, `tern_d64`, `rot_d64`, `fp_d128`, `tern_d128`, `rot_d128`. In the `rot` arms the input of each ternary layer is first multiplied by a fixed random-sign diagonal D (signs drawn from the model seed) and the orthonormal Walsh-Hadamard matrix H of the input size (64, 128, 256 or 512), x -> H D x; both are buffers, not trained, so the extra cost is a fixed orthogonal map and no parameters; the ternary weight acts on the rotated input. In full precision the rotation would change nothing about what the layer can represent (W H D is again an arbitrary matrix), so any effect is on how well the ternary grid fits.
- **Training and tuning:** AdamW, batch 64, 1 500 steps, 5% warm-up and cosine to 10%, bf16 autocast; weight decay on the block matrices only; **12 independent random-search trials per arm** (own random stream per arm; lr log-U[1e-4, 1e-2], weight decay log-U[1e-3, 0.3], beta2 U[0.9, 0.999]), each trained with the 3 tuning seeds 1000 to 1002 for 1 500 steps and scored by the mean validation loss; the best trial is used for **10 final seeds** (0 to 9), test loss in nats per character after the last step. A diverged run is scored 10.0 and counted.
- **Confirmatory (Holm over the 2 widths):** with P_tern = loss(tern) - loss(fp) and P_rot = loss(rot) - loss(fp), the contrast L = P_rot - 0.75 P_tern = rot - 0.75 tern - 0.25 fp is tested against 0 by a one-sided Welch-Satterthwaite test of the weighted sum of three independent means; a width counts only if P_tern has a 95% interval above zero. **H1** = reduction of at least 25% shown at both widths. The relative reduction 1 - P_rot/P_tern is reported with a 95% bootstrap interval (10 000 resamples of the seeds within each cell).
- **Exploratory (uncorrected):** the direct difference rot - tern with Cohen's d, rot - fp, seconds per run (the rotation is run here as a dense matmul, so its cost is not a measurement of a fast transform), divergences.
- **Expectation written before the run:** the rotation spreads outlier weight energy across coordinates, which helps post-training quantization where there is no adaptation; in training the latent weights adapt to the grid, so I expect a smaller benefit, probably a positive reduction below 25% at d_model 128 and possibly near 25% at d_model 64; I think H1 is more likely than not to fail.
- **Disclosure:** the analysis was tested on synthetic data and after the pre-registration commit and before any tuning or final run I ran a 100-step test of each arm with one fixed untuned configuration (validation losses 2.62, 2.66 and 2.57 at d_model 64 for fp, tern and rot; 2.55, 2.52 and 2.54 at 128; not used for any decision; logged and counted); I know the E000029 penalties at these widths, which set the 25% threshold at a size that can be seen with 10 seeds (seed standard deviation about 0.01 nats/char).
- **Literature (two real searches, 2026-12-26):** post-training ternary conversion with a random Hadamard [1], BitNet v2's activation transform [2], SpinQuant's random Hadamard rotations [3]; none tests the rotation before ternary weights in training from scratch.

## 2. Methodology

### 2.1 Data
Tiny Shakespeare (about 1.1 MB, downloaded on first use), character level, 90% / 5% / 5% contiguous train / validation / test split; tuning uses the validation part, final runs the test part; batches are random windows of 129 characters.

### 2.2 Model and schedule
As described above (`src/model.py`, `src/main.py`); the Sylvester Walsh-Hadamard matrix is normalised by 1/sqrt(n) and applied as a dense matmul on the GPU.

### 2.3 Reproduce
```bash
cd experiments/E000095-hadamard-rotation-ternary-gpt
uv sync --frozen && bash scripts/reproduce.sh
```
Tiny Shakespeare is downloaded on first use (about 1.1 MB).

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 60 final runs (10 seeds in each of 6 arms), 0 diverged; tuned configurations in `configs/best_*.yaml`.

### 3.1 Test loss by arm, penalties and the confirmatory contrast

| Width | Arm | n | Test loss mean ± std (nats/char) | Train s / run | Diverged |
|---|---|---|---|---|---|
| 64 | fp | 10 | 1.7215 ± 0.0124 | 17 | 0 |
| 64 | tern | 10 | 1.8980 ± 0.0146 | 22 | 0 |
| 64 | rot | 10 | 1.8966 ± 0.0114 | 27 | 0 |
| 128 | fp | 10 | 1.6246 ± 0.0081 | 16 | 0 |
| 128 | tern | 10 | 1.7171 ± 0.0073 | 22 | 0 |
| 128 | rot | 10 | 1.7212 ± 0.0084 | 27 | 0 |

Penalty and reduction (nats/char; relative reduction with 95% bootstrap CI)

| Width | P_tern (95% CI) | P_rot (95% CI) | reduction 1 - P_rot/P_tern (95% CI) | L = P_rot - 0.75 P_tern (95% CI) | p (one-sided) | p (Holm) | result |
|---|---|---|---|---|---|---|---|
| 64 | +0.1765 [+0.1638, +0.1893] | +0.1752 [+0.1640, +0.1864] | +0.8% [-5.5%, +6.7%] | +0.0428 [+0.0321, +0.0534] | 1 | 1 | not shown |
| 128 | +0.0924 [+0.0852, +0.0997] | +0.0966 [+0.0888, +0.1043] | -4.5% [-11.9%, +2.7%] | +0.0273 [+0.0204, +0.0341] | 1 | 1 | not shown |

H1 (reduction of the ternary penalty by at least 25% at d = 64 and d = 128): **not supported**

Exploratory (uncorrected): direct difference rotated - plain ternary and rotated - full precision

| Width | rot - tern (nats/char) | 95% CI | Cohen's d | p (two-sided) | rot - fp | 95% CI |
|---|---|---|---|---|---|---|
| 64 | -0.0014 | [-0.0137, +0.0110] | -0.11 | 0.8166 | +0.1752 | [+0.1640, +0.1864] |
| 128 | +0.0042 | [-0.0033, +0.0116] | +0.53 | 0.2548 | +0.0966 | [+0.0888, +0.1043] |


**Reading by the pre-registered rule:** the contrast L = P_rot - 0.75 P_tern is positive at both widths (+0.0428 and +0.0273 nats/char), so the 25% reduction is not shown (Holm p = 1) and **H1 is not supported**; the 95% intervals of the relative reduction ([-5.5%, +6.7%] and [-11.9%, +2.7%]) lie far below 25%. The ternary penalty of the plain model is above zero at both widths (0.1765 and 0.0924), so the test was valid. The expectation written before the run (a positive reduction below 25%, possibly near 25% at d_model 64) was wrong: the reduction is about zero.

### 3.2 Exploratory comparisons (uncorrected)
- Rotated minus plain ternary: -0.0014 nats/char [-0.0137, +0.0110] at d_model 64 (d -0.11) and +0.0042 [-0.0033, +0.0116] at 128 (d +0.53): no effect in either direction larger than about 0.012 (no equivalence test was pre-registered).
- Seconds per run: fp 16 to 17, plain ternary 22, rotated ternary 27 (the rotation is a dense matmul on every ternary layer, 23% slower than plain ternary).
- Tuned validation losses (mean of 3 seeds, best trial): d64 fp 1.5985, tern 1.8273, rot 1.8293; d128 fp 1.4820, tern 1.5861, rot 1.5906, so the rotation is no better already in tuning.

#### Exploratory and unexpected findings
- The penalties of the plain ternary model reproduce E000029 at both widths (0.1765 and 0.0924 against 0.178 and 0.118) with new seeds and tuning draws, a replication of the parent.
- The rotation did not shift the optimum learning rate or weight decay in any obvious way (best learning rates 0.0058 to 0.0084 for the ternary arms).

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization (and, for `rot`, the random signs of the rotation), the order of the training batches and the dropout masks; the data split is the fixed contiguous Tiny Shakespeare split (there is no random train/validation/test split to vary), so the intervals do not cover other corpora or splits. The tuning seeds vary the initialization and batches on the validation part.
- **Tuning.** Every arm has its own 12 independent tuning draws (random-search trials) with 3 tuning seeds at the final length, an equal budget; with 12 trials the tuned optimum is noisy, and the contrast L subtracts three tuned means, so tuning noise enters it; the ranges were set for the plain model in E000029.
- **Threshold.** 25% was fixed in the queue before the runs; a different threshold changes the verdict, and the relative reduction is reported with its interval.
- **Rotation placement and type.** One fixed random-sign Hadamard placed before every ternary layer, with signs drawn once per model; learned rotations, rotations only in some layers and per-layer scales are not tested; the ternary scale is per matrix (absmean).
- **Scale.** 0.2 to 0.8 million parameters, 1 500 steps, one corpus, two widths; at d_model 256 the penalty is small (E000029) and nothing is tested there; no claim about larger models or about post-training conversion.
- **Cost.** The rotation is a dense matmul here; its runtime cost and the benefit of a fast transform are not measured.
- **Multiple comparisons.** Two confirmatory tests with Holm; the direct differences are exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Results-time caveats.** The result is a null for one rotation type (fixed random-sign Hadamard, absmean scale) in a small model; equivalence of rotated and plain ternary was not pre-registered and is exploratory; the rotation is a dense matmul, so the 23% slowdown is an implementation fact, not a property of fast transforms.

### 3.5 Findings registered
- **F-185 (negative):** the rotation does not reduce the ternary penalty (+0.8% [-5.5%, +6.7%] at d_model 64, -4.5% [-11.9%, +2.7%] at 128) against the pre-registered 25%.
- **F-186 (null):** rotated minus plain ternary is -0.0014 [-0.0137, +0.0110] and +0.0042 [-0.0033, +0.0116] nats/char, with a 23% slower run; the plain ternary penalties reproduce E000029.

## 4. Paper draft

**Abstract.** Random Hadamard rotations rescue post-training ternary conversion of large language models, and BitNet v2 uses a Hadamard transform before activation quantization. We tested whether a fixed random-sign Hadamard rotation of the input of each ternary layer reduces the ternary loss penalty when a small character GPT is trained from scratch. With 12 independent tuning trials of 3 seeds per arm and 10 final seeds at d_model 64 and 128, the rotation changes the penalty by +0.8% (95% CI [-5.5%, +6.7%]) and -4.5% ([-11.9%, +2.7%]) against the pre-registered reduction of at least 25%, which is rejected at both widths; the direct loss difference between rotated and plain ternary models is within 0.012 nats/char in either direction. The rotation made runs 23% slower in this implementation. Scope is one rotation type, one corpus, two widths and 1 500 steps.

**Discussion.** A fixed Hadamard rotation that helps post-training ternary conversion of large models does nothing for a small character GPT trained from scratch with ternary weights: the training adapts the latent weights to the grid, and the rotated basis is as good as the original one. The result concerns one rotation type, two widths and 1 500 steps; it does not exclude learned rotations or large models with outlier channels.

**Conclusion.** The pre-registered claim (at least 25% of the penalty removed at d_model 64 and 128) is not supported; the reduction is about zero and the rotation slows training by 23% in this implementation.

## 5. Relevance score

Both dates: 2026-12-26. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; a known technique moved from post-training quantization to training from scratch where the searches found no test, scored 2.5; E: anchor 3 is |d| >= 0.5 with p < 0.05 or equivalence and a confirmed negative scores 3, anchor 5 needs 10 seeds and 2+ datasets; 10 seeds, 2 widths, a decisive rejection of the threshold by the confidence limits but one dataset and no pre-registered equivalence, scored 3.0; A: "gain only in a narrow toy setting" = 1; no gain to adopt, scored 1.0; C: "active topic" = 3, scored 3.0). Hand computation: 0.25·2.5 + 0.25·2.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·3.0 = 0.625 + 0.625 + 0.450 + 0.125 + 0.150 + 0.300 = 2.275. ERS = **2.28** (N 2.5, E 2.5, R 3.0, T 1.25, A 1.0, C 3.0; 2.2750 rounded half-up). Re-scored on 2026-12-27 (was 2.40): E evidence 3.0 to 2.5.5, E 3.0, R 3.0, T 1.25, A 1.0, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | The two 2026-12-26 searches (snippet-level) found random Hadamard rotations for post-training ternary conversion, BitNet v2's Hadamard transform before activation quantization and SpinQuant's rotations, but no test of a rotation before ternary weight layers in training from scratch: a known technique moved to a setting where the searches found no test. |
| E evidence | 2.5 | The pre-registered 25% reduction is rejected at both widths with 10 seeds and equal tuning: the bootstrap intervals of the reduction ([-5.5%, +6.7%] and [-11.9%, +2.7%]) exclude 25%, and the direct differences are within about 0.012 nats/char; one corpus and two widths, and the null direction is not a pre-registered equivalence test. Re-scored on 2026-12-27 from 3.0 to 2.5: the null result rejects the 25% reduction through bootstrap intervals, but it is not a pre-registered equivalence test (TOST), and the rubric scores a confirmed equivalence at 3. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit a39d3550); one-command script; Tiny Shakespeare download only; 01:39:45 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small character model; no application. |
| A applicability | 1.0 | Practical value is to skip it: a Hadamard rotation before ternary layers gives no gain at two widths of a small ternary GPT (reduction about zero) and made training 23% slower in this implementation. |
| C timeliness | 3.0 | Ternary and 1.58-bit language models and rotation-based quantization are active topics in the 2026 papers returned by the searches. |

Search queries: "random Hadamard rotation before ternary weight layer quantization-aware training from scratch small transformer language model"; "rotation of activations or weights improves BitNet 1.58-bit ternary training QAT Hadamard outliers loss gap full precision".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000090 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.80 |
| E000091 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.68 |
| E000092 | 1.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000093 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.48 |
| E000094 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.55 |
| **E000095 (this)** | 2.5 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.28 |

- WARN: R: sentence identical to E000090: "no clean-clone run and no third-party reproduction...."  [+4 more previous experiments]
- WARN: T: justification text identical to E000092

<!-- END:ers-validation -->

## 6. References
1. RoleQ: Role-Aligned Scales for Converting Language Models to Ternary (arXiv:2610.21808).
2. Wang, Ma and Wei (2025), BitNet v2: Native 4-bit Activations with Hadamard Transformation for 1-bit LLMs (arXiv:2504.18415).
3. Liu et al. (2024), SpinQuant: LLM quantization with learned rotations (arXiv:2405.16406).
4. E000029 (this repository), parent.
