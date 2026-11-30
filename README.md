# What Does Private Federated Learning Leak in Small Neighbourhoods?

**Differential privacy and secure aggregation for smart-meter load forecasting, tested against time-series gradient inversion**

*In one line:* we measure how much household load data an honest-but-curious Flower server can reconstruct from
federated updates under no protection, local DP, and distributed DP with SecAgg+, in neighbourhoods of 5 to 20 houses.

CS 5803 Applied Cryptography · LUMS · Fall 2026
Team: Reem, Shifa-e-Fatima · Supervisor: Dr. Ali

---

## Why this matters

Smart meters record household electricity use every few minutes. That load curve reveals a lot about the people
living there: when they wake up, leave, come home or go on holiday, and which appliances they own.

Federated learning (FL) lets many meters train a shared electricity-forecasting model without uploading their raw
readings. Each meter trains locally and sends only a **model update** to the server. But model updates leak:
a *gradient inversion attack* lets the server work backwards from an update and reconstruct the load curve that
produced it.

This project measures how well the two standard protections stop such attacks on realistic smart-meter data, in the
small neighbourhoods (5 to 20 houses) where real deployments operate and where protection is most likely to break.

## The two protections

**Differential privacy (DP).** Each meter clips its model update and adds random noise to it before sending it.
The noise is added to the **model update the meter sends**, not to each individual reading. The amount of noise is
set by a privacy budget ε: smaller ε means more noise, more privacy, and a less accurate forecast.

**Secure aggregation (SecAgg).** Each meter hides its update by adding random **masks** that are built to cancel out
when the server adds all the updates together. The server therefore learns only the **total** of the neighbourhood's
updates, never any single meter's update. This is not normal encryption: nothing is decrypted. The masks simply
disappear in the sum.

**DP with SecAgg (distributed DP).** Because the server only sees the total, each meter needs to add only its
**share** of the noise. The shares add up to the full amount of protection in the total.

## Threat model

- **Attacker:** an **honest-but-curious server**. It runs the protocol correctly, but tries to learn private data
  from everything it receives: individual updates when there is no SecAgg, or only the neighbourhood total when there
  is.
- **Protected:** each household's load curve.
- **Out of scope:** a malicious server that deviates from the protocol, fake clients, and side-channel attacks.

## What is new

Combining DP and SecAgg to improve accuracy is already known, and FL with DP or SecAgg has been applied to household
load forecasting in simulation (Delgado Fernández et al., 2021), but without attacks. This project contributes:

1. **Attacks built for time-series data.** We test each protection level against TS-Inverse (Meijer et al., 2025),
   a gradient inversion attack designed for time-series forecasting models, and against a learned inverter
   (Wu et al., 2023), rather than image-based attacks.
2. **Attacks on the neighbourhood total.** The TS-Inverse authors attacked one house at a time. We test what the
   server can recover when it sees only the **total of 5, 10 or 20 houses**, as it does under SecAgg. The number of
   houses is a main experiment, not a side note.
3. **A distributed-noise step for Flower's SecAgg+.** Flower does not offer a step where each house adds its share
   of the DP noise before SecAgg+ masks its update. We implement it as a client mod, `noise_share_mod`.

## Plan for this semester

Everything runs on a PC, using [Flower](https://flower.ai) to simulate many houses on one machine.

1. **Forecasting task.** Train a small electricity-forecasting model on a public smart-meter dataset
   (London Smartmeter).
2. **Three protection levels, and only these three:**

   | Level | Implementation | ε |
   |---|---|---|
   | 1. No protection | Plain Flower FL | none |
   | 2. DP only | Flower's built-in local DP (`LocalDpMod`): each house clips its update and adds its own full noise on the client | 1, 8 |
   | 3. DP with SecAgg | Flower's SecAgg+, plus our `noise_share_mod`, where each house adds its share of the noise before masking | 1, 8, and none (SecAgg+ alone) |

3. **Attacks.** Run both attacks, TS-Inverse and the learned inverter, at every level, with neighbourhoods of 5, 10
   and 20 houses. We start with the learned inverter, and use the authors' public code
   (github.com/Capsar/ts-inverse, CC BY-SA 4.0), adapted to our model and to summed updates.
4. **Measurements.** For each level, neighbourhood size and ε:
   - **Attack success, compared with blind guessing:** sMAPE of the reconstructed load curves; how well the
     attacker recovers routine timing; home/away detection; and, at level 3, how much each single house is
     exposed when the server sees only the neighbourhood total.
   - **Forecast error** in kWh.
   - **Running cost:** time per round and bytes sent per house. Round 1 is logged but flagged
     `is_warmup = True` (it includes Ray starting the client actors). The reported time per round is the
     **median `round_time_s` over rounds 2..T** (`train.costs.running_cost`).
   - **Privacy:** the total ε over all T rounds from the zCDP accountant (`train/accountant.py`).

Out of scope this semester: anything beyond a PC running Flower. The microcontroller and dropouts are future work
(see below).

## Repository layout

```
config.yaml        every setting (single source of truth; nothing hard-coded elsewhere)
common.py          shared model, local update, protection, seeds (used by clients AND attacks)
data.py            data interface: routes to data_real.py (default) or data_fake.py (SMART_METER_DATA=fake)
data_real.py       real London Smartmeter 2013 loader; `python data_real.py prepare` builds the cleaned .npz
data_fake.py       random stand-in with the same interface (the tests use it)
drive_io.py        Drive-safe file handling for the full grid (local scratch, publish + verify, duplicate scan)
requirements.txt   exact pinned versions (flwr pinned: SecAgg+ APIs change between versions)
data/              raw dataset files (gitignored, download locally)
train/             Flower FedSGD: client, strategy, server/client apps, recorder, entry point (train.run),
                   calibration (train.calibrate, train.freeze_calibration)
attacks/           learned inverter, TS-Inverse (ts_inverse.py, ts_inverse_batch.py, reproduce_ts_inverse.py;
                   CC BY-SA 4.0, see LICENSE-THIRD-PARTY), aux_gradients.py (shared); recording.py loads and checks
                   a recording; pipeline.py runs both attacks (shards, workers); bench.py times TS-Inverse
eval/              blind guess, scoring, result tables and figures (see "Evaluation"); the full grid's steps
                   (eval/grid.py) and its Tier A extras (eval/grid_extra.py), see "Full grid"
recordings/        attack recordings (gitignored; they go to the shared Drive, never git)
logs/              per-round CSV logs and test error (gitignored)
tests/             pytest tests
notebooks/         CPU runtime (training): colab_run.ipynb (the Stage 4 check), calibrate.ipynb (calibration),
                   gate_level1_train.ipynb, grid_train.ipynb; GPU runtime (attacks): attack_ts_inverse.ipynb (both
                   attacks), gate_level1_attack.ipynb, grid_attack.ipynb; outputs on Google Drive (see "Devices")
```

## Install and test

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU build of torch
pip install -r requirements.txt
pytest
```

Install the CPU build of torch first, as shown, and then the requirements. requirements.txt installs
`flwr[simulation]`, which brings in Ray: Ray is the only simulation backend in flwr 1.45.0. pytest runs real
(small) Flower simulations.

**The local environment is for writing code and running pytest only.** Every real run (smoke runs, timing test,
calibration and the experiment grid) happens in Colab through `notebooks/colab_run.ipynb` (calibration:
`notebooks/calibrate.ipynb`), with outputs on Google Drive (see "Running in Colab" and "Calibration"). Times measured on a local machine are not the project's running cost.

## Running

These are the commands the Colab notebook calls (shown here for reference; run them in Colab).

```bash
python -m train.run --level 1 --eps none --n 5 --k 0 --lr 0.1 --T 10
python -m train.run --level 2 --eps 1    --n 5 --k 0 --lr 0.1 --T 10 --C 1.0
python -m train.run --level 3 --eps 8    --n 5 --k 0 --lr 0.1 --T 10 --C 1.0 --clipping-range 16.0 --out runs/
```

`--lr`, `--T`, `--C` and `--clipping-range` are accepted only while `calibration.lr` / `calibration.T[n]` /
`calibration.C` / `calibration.clipping_range` are null in config.yaml. Once calibration fills them in, the run
takes them from config.yaml and refuses the flags. If a needed value is null and no flag is given, the run refuses
to start. σ is `dp.sigma[eps]` if set, otherwise `common.sigma_for(eps, C, delta)`.

`--out DIR` puts `recordings/` and `logs/` under DIR (default: the repo's `recordings/` and `logs/`). Runs are
**resumable**: a run whose recordings and log files all exist in DIR (the CSV, the test JSON and, at level 1,
`<run>_norms.csv` with n rows per round), pass `load_recording`, cover rounds 1..T and logged the current clipping_range is skipped. A partial run, or a completed run whose test JSON logged a
different clipping_range (a JSON without the key counts as null, so an older level-3 run is redone), is deleted and
rerun from scratch.

**Pre-run clipping_range check (level 3 with noise).** Before anything starts, the run computes the expected number
of protected values beyond the SecAgg+ clipping_range over the whole run, n · T · P · 2·Φ(−clipping_range / (σ/√n)),
from the noise shares alone (the update, clipped to norm C, is ignored). If it is above 0.01 the run refuses to start,
deletes nothing, and names the expected count and the smallest clipping_range that brings it under 0.01
(`train.settings.check_clipping_range`). Levels 1–2 and eps = none skip the check. Example: C = 1, eps = 1, n = 5,
T = 10 has σ/√5 ≈ 2.17, so clipping_range 8.0 (3.7 stds) expects about 116 cuts and is refused; the smallest passing
value is 12.18. Each run writes:

- `logs/L{level}_eps{eps}_n{n}_nb{k}.csv`, one row per round with
  `round, val_mse, round_time_s, bytes_per_house, is_warmup, clipping_range_cuts`.
  `val_mse` is the global model's MSE on the neighbourhood's val windows after the round. `round_time_s` is the wall
  time of Flower's fit step for the round (send, local updates, receive, aggregate; at level 3 all four SecAgg+
  stages). `is_warmup` is True for round 1, which also includes Ray starting the client actors; the
  reported running cost is the median `round_time_s` over rounds 2..T. `bytes_per_house` is the measured serialised
  size of the message content each house sends in the round (all SecAgg+ stages at level 3), averaged over houses.
  `clipping_range_cuts` (level 3 only, empty otherwise) is the number of values, over all houses, of the protected
  updates with |x| > clipping_range. SecAgg+ would cut them silently, so **any count above 0 fails the run**
  (`ClippingRangeExceeded`) after the row is logged.
- `logs/L{level}_eps{eps}_n{n}_nb{k}_test.json` with the test MAE and RMSE in kWh after round T, the run's
  `clipping_range` (null at levels 1–2), and `env` (below).
- Recordings at rounds 1, ⌈T/2⌉ and T. The middle round is `(T+1)//2`, and duplicates are dropped, so T = 2
  writes rounds 1 and 2 only.

Every recording and test JSON stores `env`: the python, flwr and torch versions, the CPU model, the core count and
whether a GPU was visible (`train/env.py`).

**Privacy table:** `python -m train.accountant --out DIR [--C 1.0 --T 10]` writes `DIR/privacy_table.csv`
(`level, eps_per_round, sigma, T, eps_total`). Gaussian mechanism, sensitivity C, noise std σ, every house in every
round, no subsampling: ρ per round = C²/(2σ²), total ρ = T·ρ, ε_total = ρ + 2√(ρ ln(1/δ)). The same holds at
levels 2 and 3: at level 3 the sum carries total std σ, and one house moves the sum by at most C. eps = none gives
ε_total = ∞. The per-round ε (1 or 8) is a label that sets σ through the classic Gaussian bound, which is only
proven for ε < 1. The zCDP total is the reported guarantee.

**Timing test:** `python -m train.timing_test --out DIR --T <rounds per run> [--lr --C --clipping-range]` runs
50 rounds of level 3 (n = 20, eps = 1) and writes `DIR/timing.json`: the median `round_time_s` over rounds 2..50,
`bytes_per_house`, `env`, and `projected_total_s = median × T × 27` (the 27 level-3 runs). Fake data is fine
here: the cost does not depend on the readings.

## Running in Colab

`notebooks/colab_run.ipynb` does the whole Stage 4 check in one *Runtime → Run all*.

**One-time setup: the GitHub token.** The repo may be private, so the notebook clones it with a token that it
reads from a Colab secret. In Colab: left sidebar → key icon (*Secrets*) → *Add new secret*. Use the name
`GH_TOKEN` and, as the value, a GitHub personal access token with read access to
`reemwaheed13/smart-meter-readings` (a fine-grained token with *Contents: read-only* is enough). Then switch on
*Notebook access*. The notebook never prints the token, and it doesn't keep it in the clone's git remote. If the
secret is missing, the clone cell prints these instructions and tries an anonymous clone, which works only for a
public repo.

**Run all.** The cells, in order:

1. mount Google Drive and create `OUT = /content/drive/MyDrive/smart-meter-fl/stage4`. The same cell holds the
   only settings: `T_PROJECTION` (default 100), `COMPUTE_BUDGET_H` (default 12) and `FORCE_TIMING`;
2. clone `reemwaheed13/smart-meter-readings` into `/content/smart-meter-readings` with `GH_TOKEN`, or
   `git pull --ff-only` if it is already there;
3. `pip install flwr[simulation]==1.45.0 pyyaml==6.0.4` and nothing else, keeping Colab's own torch and
   numpy. Then print python, torch, numpy, flwr and ray versions, CPU model, core count and GPU (or "none"),
   and save them to `OUT/versions.json`;
4. `pytest -q`. If any test fails, the notebook stops here;
5. 10 smoke runs on the fake data, T = 10, `--lr 0.1 --C 1.0 --clipping-range 16.0` (each flag only where it
   applies and while config.yaml has null), into `OUT/smoke`: L1 none n5; L2 1 n5, 8 n5, 1 n20; L3 1 n5,
   8 n5, none n5, 1 n10, 1 n20, none n20. They are resumable: runs already complete on Drive are skipped,
   except a run whose logged clipping_range differs from the current one, which is redone. A clipping_range cut
   fails its run, with a banner. (At 8.0, L3 eps 1 n5 failed: its noise share std σ/√5 ≈ 2.17 puts 8.0 only
   3.7 stds out.);
6. print the smoke summary and save it to `OUT/smoke/smoke_summary.csv`. It has one row per run: level, eps,
   n, bytes_per_house, round-1 time, median `round_time_s` over rounds 2..T, clipping cut count, and test MAE
   and RMSE (kWh);
7. the timing test (`train.timing_test`: 50 rounds, L3, n = 20, eps = 1) → `OUT/timing.json`. It prints the
   median, the projected total = median × T × 27, and whether a T cap is needed against `COMPUTE_BUDGET_H`
   (and if so, the largest T that fits). T is `calibration.T[20]` if set, otherwise `T_PROJECTION`. The cell
   prints which one it used. It uses the same clipping_range, 16.0. A 50-round `timing.json` already on Drive is reused if it was made
   with that clipping_range, unless `FORCE_TIMING = True`;
8. zip `OUT/smoke`, `timing.json` and `versions.json` into **`OUT/stage4_results.zip`**: send this back.
   If any smoke run failed, the notebook ends with an error after the zip is written.

Every cell is safe to re-run. After a disconnect, just *Run all* again.

**Where outputs land** (all on Drive, under `OUT`): `versions.json`; `smoke/logs/`, `smoke/recordings/`,
`smoke/smoke_summary.csv`; `timing.json` (its run's own logs and recordings go to `logs/` and `recordings/`);
`stage4_results.zip`.

Colab's torch is a different build from the pinned CPU one, so its version is recorded in every recording's
`env`.

## Calibration

`notebooks/calibrate.ipynb` (Colab, real data) runs `python -m train.calibrate --out OUT` and picks lr, T[n], C,
σ[eps] and clipping_range. The settings are in config.yaml `calibration_procedure`. **Every choice uses val MSE
on the val split** (each run's `val_mse` column) or the level-1 update norms. The runs write their usual test JSON,
but calibration never reads it. All runs are level 1 (no noise), neighbourhood nb = 0.

1. **lr.** n = 20, 200 rounds per lr in the grid 0.01, 0.03, 0.1, 0.3, 1.0. A run's final val MSE is the mean
   over rounds 191–200 (NaN/inf = diverged = +∞), and the lowest wins (ties go to the smaller lr). If the pick is
   the lowest (highest) lr tried, the next value out in that direction is run (`extend_below` 0.003, 0.001;
   `extend_above` 3.0, 10.0), with the same 200 rounds and the same rule, and the pick is redone: at most 2
   extensions in all. Every value tried is recorded, and `at_grid_edge` if the pick is still at the edge.
2. **T[n].** One run per n at that lr, 1000 rounds. With m[t] the best-so-far val MSE, T[n] is the first t with
   m[t] − m[t+50] < 0.01 · m[t]. If no t qualifies, T[n] = 1000 is kept (the timing allows it), and
   `hit_cap: true` is recorded and printed by the notebook.
3. **C.** The median per-house update L2 norm over rounds 1..T[n] of those runs, pooled over n. The norms come
   from `logs/<run>_norms.csv`, which every level-1 run writes (one row per round and house: the L2 norm of that
   house's `server_view` row).
4. **σ[eps]** = `common.sigma_for(eps, C, delta)` for eps = 1 and 8.
5. **clipping_range** = `min_clipping_range(n = 5, T[5], P, σ[1]) + C`, rounded up to 2 significant figures. It is
   refused unless the pre-run check passes for every level-3 (n, eps) with its own T[n].

lr is tuned without noise and kept fixed across levels; a per-level lr is out of scope (limitation).

Each run gets its own directory (`OUT/lr_sweep/lr<lr>/`, `OUT/T_runs/n<n>/`), and runs are resumable as above.
`OUT/calibration.json` holds the chosen `values`, the rules as text, every val-MSE curve, `hit_cap`, the C
quantiles, the clipping check for every (n, eps), and the accountant's total eps over T[n] rounds for every n at
eps = 1 and 8 (the notebook's summary table prints these). `train.calibrate` refuses to start if config.yaml already
has any calibration value or σ set.

**Freezing.** The notebook previews the result in `OUT/config.frozen.yaml` but doesn't touch the repo. To
freeze, download `calibration.json` and run locally:

```bash
python -m train.freeze_calibration --calibration calibration.json   # then commit config.yaml
```

It writes `calibration.lr`, `calibration.T[n]`, `calibration.C`, `calibration.clipping_range` and `dp.sigma[eps]`,
editing only the `null` lines so comments and layout are kept, and reads the result back before replacing the
file. It refuses if any of these is already set, or if calibration.json's n differ from `experiment.n`. From then
on `train.run` takes the values from config.yaml and refuses `--lr` / `--T` / `--C` / `--clipping-range`.

## TS-Inverse

`python -m attacks.ts_inverse --recording PATH [PATH ...] --out DIR` attacks recordings with TS-Inverse
(Meijer et al. 2025), ported from [github.com/Capsar/ts-inverse](https://github.com/Capsar/ts-inverse). Settings are
in config.yaml, `attacks.ts_inverse`, and are fixed: there is no λ tuning step. Run it in Colab through
`notebooks/attack_ts_inverse.ipynb`, after the real `data.py` is in.

**Licence.** `attacks/ts_inverse.py` and `attacks/reproduce_ts_inverse.py` contain ported code and are licensed
under CC BY-SA 4.0, with attribution to Capsar/ts-inverse and Meijer et al. 2025 (see `LICENSE-THIRD-PARTY`). No
other file contains their code, and none of our own modules import these two.

**What it does.** The fake windows' update is computed with `common.local_update(..., create_graph=True)` at the
recorded weights, so the matched quantity is exactly the training gradient:

| Level | Server view | Matched against |
|---|---|---|
| 1 | `server_view[h]`, one row per house | `local_update(fake_h)`, 4 fake windows per house |
| 2 | `server_view[h]` = ĝ_h (clip + noise) | `clip(local_update(fake_h), C)` |
| 3 | `server_view` = mean of the n protected updates | `mean_h clip(local_update(fake_h), C)`, 4n fake windows |

At level 3 the attack optimises against the **mean**, which keeps the gradient term on the paper's single-gradient
scale. The diagnostics JSON holds an L1 check against `server_view · n` (the sum) for the reconstruction and for
the true windows. Loss: Σ|fake − observed| + λ_P·periodicity(48) + λ_T·trend + λ_Q^obs·bounds(inputs) +
λ_Q^tar·bounds(targets), with λ_P = λ_T = 0.5 (the paper's London best) and bounds weights 1 / 0.1 (their code). The
bounds come from the quantile inversion model, which is **on everywhere, including the grid**. It is trained per
recording on 4096 attacker-pool samples at the recorded weights: the shared aux set (see "Aux set" below), with the
level's noise. `--no-inversion-model` exists only so the tests run fast.

**Outputs and scoring.** `python -m attacks.ts_inverse --recording PATH ... --out attack_outputs` writes, per
recording, `attack_outputs/<recording name>__tsinverse.pt` = `{"rebuilt": tensor}` in the format of "Attack output
format" below (0–1, `[n, 4, 96]` at levels 1–2, `[4n, 96]` at level 3). Next to it, `<recording name>__tsinverse.json`
holds diagnostics only: initial and final gradient loss and steps per inversion, the seeds, the level-3
`server_view · n` check and the inversion-model log. It holds no scores. Resume parts go in `attack_outputs/_work/`.
The grid is scored **only** by `python -m eval.score_all --blind same_date` (Shifa's matching, sMAPE, blind guess
and tables; see "Evaluation").

**Seeds and resume.** Every random draw (fake-window init, restarts, aux samples, inversion-model init and shuffling)
is seeded from (`common.run_seed(n, nb)`, round, house, restart), so reruns give identical output. A recording whose
`__tsinverse.pt` exists and whose `__tsinverse.json` holds the same settings is skipped. After an interruption,
finished houses and the trained inversion model are reused.

**Batch-1 reproduction gate.** `python -m attacks.reproduce_ts_inverse --out DIR` replicates their London FCN
setting. The attacked state, read from their code, is the **untrained** FCN right after `set_seed(seed)` with PyTorch's
default init. Nothing draws from torch's global RNG in between, so `torch.manual_seed(seed)` + `common.Model()` gives
the same weights. It attacks the gradient of one training window (warm-up 0, 1 batch, `update_model` False), with
seeds 10, 43, 28, 80, 71. It reports input and target sMAPE (mean ± std over the seeds) next to Table II's
6.3e-06 / 2.5e-06, in three rows: `table2_config` (their Table II attack, which their results notebook takes from
`ts-inverse_batch1_without_target_reconst_12-6-2024`: no inversion model and no regularisers), `ts_inverse_b1` (our
configured TS-Inverse, 1 window) and `ours_level1_b4` (**our setting**: level 1, 4 windows). It refuses the FAKE
`data.py`. Its sMAPE is on the **paper scale (0–1), reproduction only**: a fraction on the 0–1 values, input and target
halves apart, as in Table II. It is not the grid's score. Its matching (`eval.metrics.match_windows`) and blind guess
(`eval.baseline.blind_guess`, `same_date`) come from `eval/`, and MAE/RMSE are in kWh.

**Level-1 gate** (must PASS before the full grid). Two notebooks run `python -m eval.gate_level1
<step> --root MyDrive/smart-meter-fl`, one step per cell: `notebooks/gate_level1_train.ipynb` (CPU runtime) runs
`calibration` (stops if config.yaml is not frozen) and `train` (the 9 level-1 runs n × k, 27 recordings);
`notebooks/gate_level1_attack.ipynb` (GPU runtime) runs `calibration`, `attack` (both attacks through `attacks.pipeline`, the same code as
`attack_ts_inverse.ipynb` cell f), `score` (`eval.score_all --blind same_date`) and `check`. Every step skips work
already on the Drive. **(a)** PASS if the `table2_config` row's mean input and target sMAPE are each at most
`gate.repro_factor` (10) × Table II. **(b)** PASS if the mean paired difference sMAPE(blind) − sMAPE(inverter) over
every (recording, matched house-window) of the 27 recordings (`per_window.csv`) exceeds 2 standard errors. The verdict
goes to `MyDrive/smart-meter-fl/gate_level1/gate_level1.json`.

### TS-Inverse: what is ported and what changed

Ported (`attacks/ts_inverse.py`): their attack loop (`AttackTSInverseWorker.attack_batch`): L1 gradient loss, Adam at
lr 0.01, sign of the input gradient, clamping to [0, 1] every 2nd step, `ReduceLROnPlateau(0.1, patience
steps // 10)` on the total loss, U(0, 1) init and steps = 500 × windows × 10. Also their periodicity (period 48) and
trend (detached least-squares line) regularisers, the quantile-bounds loss, `ImprovedGradToInputNN_Quantile` (two
branches of residual blocks 768 → 512, dropout 0.05, quantiles 0.1/0.3/0.7/0.9) and its training (AdamW 1e-3, pinball
loss, batches of 32, 75 + 1 epochs, `ReduceLROnPlateau` on the held-out loss).

Changes from their code:

1. **Model and data plumbing:** our `common.Model` (the same layers as their `FCN_Predictor`) and `common.local_update`
   replace their model and loss call. The attack reads our recordings instead of their in-process training. Their
   Flower path is unfinished (their README TODO), and none of it is used.
2. **Levels 2–3:** the fake update is clipped to C inside the match. At level 3 the fake view is the mean over 4n
   fake windows in n fake houses. Neither exists in their code, which attacks one unclipped gradient.
3. **Aux data:** attacker-pool windows (`attacks/aux_gradients.py`, 4096 samples, fixed groups of 4 windows from one
   house and 4 dates, n houses at level 3, with the level's clipping and noise). They used the attacked series' own test/val splits, single-window gradients regrouped at
   random into batches every epoch. The held-out set for the plateau scheduler is the last 10 % of the aux samples
   (theirs was a separate split).
4. **Quantile-bounds pairing:** they pair the bounds the other way round (upper = q_j). With ordered quantile
   predictions that differs by a constant only, so the gradients match. We use the paper's form (Eq. 11).
5. **λ values:** fixed at λ_P = λ_T = 0.5 and bounds 1 / 0.1. Their code sweeps λ_P, λ_T ∈ {2, 1, 0.5}.
6. **Restarts:** 1, as in their code. If set above 1, the restart with the lowest gradient loss is kept (their code
   has no restarts).
7. **Seeding:** our seeded generators per draw instead of their global `set_seed`. Their dropout-mask options (TCN
   only) and one-shot targets (batch 1 only) are not ported.
8. **Scoring:** done by `eval.score_all` (Hungarian matching on sMAPE; they used a greedy match with an identity
   fallback), with the `same_date` attacker-pool blind guess. The paper-scale sMAPE is kept only in the reproduction.
9. **Reproduction data:** our London `data.py` (2013, standard tariff, min-max fitted on the attacker pool), one
   house chosen by `--house` (default: the first house of neighbourhood n = 5, k = 0), and the window drawn by a
   generator seeded with the seed. They used the first of 30 consumers in the Monash London file, min-max per series
   and split, and a shuffled loader draw.

## Full grid

The level-1 gate passed (`gate_level1.json`: (a) PASS; (b) mean 15.4, SE 0.889, n = 1260). The full grid is driven
by `python -m eval.grid <step> --root ROOT` (one step per notebook cell; `--scratch` is the local working folder,
`/content/scratch` in Colab) and two notebooks:

* `notebooks/grid_train.ipynb` (CPU runtime): settings, setup, calibration, **prepare**, train. All 54 runs: level 1
  (9), level 2 at ε ∈ {1, 8} (18), level 3 at ε ∈ {1, 8, none} (27), n ∈ {5, 10, 20}, k ∈ {0, 1, 2}. Run j of that
  list goes to shard j mod `NUM_SHARDS`. A run whose recordings and logs are complete on Drive
  (`train.run.is_complete`) is skipped. The 162 recordings are already on Drive, so running it now skips all 54 and
  changes nothing.
* `notebooks/grid_attack.ipynb` (GPU runtime): settings (`SHARD`, `NUM_SHARDS`, `WORKERS = 2`, `TRAINERS = 1`,
  `CUDA_GRAPHS`), setup, GPU tests + benchmark, calibration, **prepare**, attacks for this shard, status (x of 324),
  duplicate check, scoring, figures, tables, Tier A.

**How to run it**

1. **Prepare first, on account 1 only.** Run the prepare cell once with `SHARD = 0` on account 1 (the owner of the
   shared folder) before any shard starts. It creates every shared folder of the grid and waits until they are
   visible. On other accounts the cell does nothing.
2. **One session per shard.** Each account opens its own session with its own `SHARD` (0 … `NUM_SHARDS`−1; default
   `NUM_SHARDS = 3`), the same `NUM_SHARDS` everywhere, and runs *Run all*. Never run two sessions of one shard at once.
3. **After a dropped session, wait 5 minutes before starting again.** The new session must be able to see the files
   the old one wrote.
4. **Before status and scoring:** once every shard has finished, use *Runtime → Disconnect and delete runtime*, wait 5
   minutes, start a new runtime and *Run all* in any one account. The attack cell finds nothing left to do. Status,
   the duplicate check, scoring, figures, tables and Tier A then run. They need all 324 outputs and no duplicates.

**Drive safety** (`drive_io.py`). On accounts that reach the shared folder through "anyone with the link" + a My Drive
shortcut, a file or folder that a session creates is invisible to that same session for about 3 minutes. A Drive API
walk of the gate confirmed it. On accounts 2 and 3 each session re-created its own `aux_cache/shard{i}of3` folder 19
times, about 1.5–3 minutes apart, and two `_work/<rec>` folders twice, because a folder it had just created was not yet
visible to it. No folder was created concurrently by two accounts. The rules:

* Every per-session working file lives on the runtime's local disk (`/content/scratch/...`): training runs, recording
  copies, TS-Inverse's `_work/<rec>` parts and inversion models, aux sets, the daily-means cache, and the sentinel and
  timing files between the worker and trainer processes. Nothing is handed between processes through Drive. Only the
  parent process of a step touches Drive. Its subprocesses get local paths.
* **No step creates any folder on Drive.** Only the prepare cell does. A step that finds a shared folder missing stops
  with "run the prepare cell (python -m eval.grid prepare) ONCE on account 1".
* Every Drive write is a finished file. It is written on local disk, then copied straight to its final name in a folder
  that already exists, replacing a file of that name in place. There is no temporary file or rename on Drive, so no
  same-name copy is made. Each copy is verified by waiting and retrying (polling up to 5 minutes), never by a single
  immediate check. A local registry stops a re-run in the same session from copying a file again: Drive might not
  show that file yet, and would then make a second one.
* `status` and `score` (and `eval.score_all --drive-root ROOT`) refuse to run while same-name duplicates (files or
  folders, e.g. `x (1).pt`, `recordings (1)`) exist under ROOT, and print their paths. `ROOT/_duplicates/` is skipped:
  it holds same-name copies by design.
* The gate's leftovers were moved to `ROOT/_duplicates/gate_leftovers/`. They are never read, and their old places
  (`attacks/attack_outputs/_work/`, `attacks/aux_cache/`) are never read or recreated.
* `tests/test_grid.py` simulates such a Drive (`LaggyDrive`). New files and folders stay invisible for a while.
  Writing into an invisible folder fails as in the gate. Writing over an invisible name makes a same-name copy. Both
  the attack step and the training step succeed under it with no duplicate, no folder created on Drive and no access
  to `_duplicates/`.

**Attack shards** (`eval.grid.shard_plan`). The split depends only on the recording names and `NUM_SHARDS`, so it is
the same on every account:

* the level-3 recordings are dealt out in turn per n, so each shard gets the same share of the expensive n = 20 ones
  (and of n = 10 and n = 5);
* the level-2 recordings balance the estimated cost;
* the gate's level-1 recordings, whose outputs are reused by name, are dealt out at no cost.

With `NUM_SHARDS = 3` each shard has 9 level-1 recordings (already attacked), 18 level-2 and 27 level-3 (9 per n). The
attack cell (and `python -m eval.grid plan`) prints each shard's recording list and estimated cost before starting. The
estimate uses a cost model from the gate's T4 timings. The aux set's share of the measured aux + inversion-model time
is an assumption, scaled by n at level 3. Within a session, the TS-Inverse workers get their units by that cost, so the
long level-3 n = 20 batch runs on a worker of its own and the trainer prepares its recordings early. Per recording the
attack logs the aux-set, inversion-model, learned-inverter and TS-Inverse seconds. A batched level-3 recording's
TS-Inverse time is its share of its batch. It also prints the shard total and the measured CPU and GPU utilisation
(`/proc/stat`, `nvidia-smi`). Both go to `ROOT/grid/attack_timing/` under a new name per session.

**Trainers** (`--trainers K`, the notebook's `TRAINERS`). The trainer process (aux set, inversion model, learned
inverter: about 300 s per level-1 recording in the gate, against 12–36 s of TS-Inverse) is the bottleneck. K trainers
deal the trainer's recordings out in turn. Every seed depends only on the recording, never on the process.
`tests/test_grid.py::test_outputs_identical_with_1_and_2_trainers` shows bit-identical outputs and inversion models
with 1 and 2 trainers on CPU, with one thread per process (multi-threaded CPU training is not bit-reproducible in any
case; see "Attack speed"). Its cuda twin runs in the notebook's cell 2, and `TRAINERS > 1` is refused unless it passes.
Both trainings (inversion model, learned inverter) and the aux gradients run on the GPU. The T4 runtime has 2 CPU cores
for 2 workers + 1 trainer. Whether a second trainer helps was not measured: the default stays 1 until the measured
utilisation of a grid session shows headroom.

**Scoring and outputs** (all copied to Drive, under `ROOT/grid/`):

| Path | What |
|---|---|
| `results/summary.md`, `summary.csv`, `per_house.csv`, `per_day.csv`, `per_window.csv` | `eval.score_all --blind same_date` over all 324 outputs. **Upper-bound scores**: the matching uses the true data (Hungarian; at level 3 also assigning windows to houses), as summary.md says. It also gives routine timing (rise/peak hours) and home/away balanced accuracy, attack and blind. Protection holds = improvement over blind ≤ 2 SE, for every score |
| `results/fig_attack_vs_houses_{first,middle,last}.png` | Figure 1 (`eval.figures --positions`): one per attacked round, 1, (T+1)//2 and T, with T = T[n] for each n |
| `results/fig_exposure.png`, `exposure.csv` | Figure 2 (`eval.exposure`): level-3 per-house exposure |
| `results/forecast.{csv,md,tex}` | test MAE and RMSE, mean ± SE over k |
| `results/privacy_table.csv`, `privacy.{csv,md,tex}` | zCDP totals (`train.accountant`) over T[n] rounds |
| `results/running_cost{,_runs}.csv`, `running_cost.{md,tex}` | median `round_time_s` over rounds 2..T and bytes per house per round, per level and n, with the CPU model from the logs |
| `results_extra/` | **Tier A extras** (`eval/grid_extra.py`, scoring only, labelled "extra", own `extra.tex`; never changes `results/`): (1) attacker-feasible scoring: pairing by the same-date guess, no house assignment at level 3, next to the best case; (2) noise audit: round-1 views, level 3 ε = 1 − ε = none and level 2 ε = 1 − ε = 8, measured spread against σ/n (+ SecAgg+ rounding) and \|σ₁ − σ₈\| (LocalDpMod's client-seeded draws are the same standard normals at both ε). It first checks that the same k has the same round-1 model, houses and dates, and stops if not; (3) exposure vs distinctiveness; (4) cost versus protection; (5) the slope of the gain over blind vs n at level 3, with its SE |
| `attack_timing/` | per attack session: per-recording timing CSV and the utilisation summary |

## Devices

**Training is always on CPU; only the attacks use a GPU.** `train.run.run` wraps the Flower simulation in
`train.env.cpu_only()` (`CUDA_VISIBLE_DEVICES=""`, which the Ray client actors inherit, and torch's default device
cpu; restored afterwards), and the client actors ask for `num_gpus 0`. So `round_time_s` is a CPU cost on any runtime.

The attacks (`attacks.ts_inverse`, `attacks.learned_inverter`, `attacks.reproduce_ts_inverse`, `attacks.pipeline`)
take `--device auto|cpu|cuda`. The default, `auto`, uses cuda if available and cpu otherwise
(`attacks.aux_gradients.attack_device`). Every output `.json` records `device` (`reproduction.json`: `devices` per
row and seed). Every random draw (fake-window init, aux houses, dates and noise, the shuffle order) comes from a seeded
CPU generator, and the networks are initialised on CPU before they move. So a seed gives the same draws on every
device; only the floating-point arithmetic differs. Reuse across devices:

* the aux set: the device is in its cache key, so a set made on one device is never loaded on another (it is
  rebuilt from the same seed);
* TS-Inverse's resume parts (`_work/`): tied to the device, so one output's houses and inversion model all come from
  one device;
* finished outputs and reproduction seeds (`parts/`): reused on any device. A CPU-runtime `table2_config` seed is not
  redone on the GPU runtime.

The time is in the inversion model, not the gradient matching. TS-Inverse's inversion model is a
P = 10,416 → 768 → 512 residual MLP with two branches (35.5M weights), trained for 76 passes over 3,686 aux samples
in batches of 32. On a single CPU core that takes most of an attack, while the 5,001 gradient-matching steps on the
tiny forecasting model take seconds. That is why `table2_config` (no inversion model) is fast and `ts_inverse_b1` is
slow. It is trained once per recording (not per house) and once per reproduction seed.

## Attack speed

Nothing about the attack changes: the same steps (`base_steps × windows × step_multiplier`: 20,000 per house at
levels 1–2, 20,000·n at level 3), restarts, houses, recordings, seeds and scoring. Only how the steps are run does.
The forecasting model is tiny (P = 10,416), so a sequential TS-Inverse step (5–8 ms on a T4) is per-step overhead,
not compute. Three things remove it:

* **Batched** (`attacks/ts_inverse_batch.py`; `attacks.ts_inverse --batched`, `attacks.pipeline --batched`, the
  gate's default). Independent inversions of the same shape share one optimisation: at levels 1–2 the n houses of a
  recording, at level 3 the level-3 recordings with the same n (different runs and rounds, so different weights).
  Each inversion keeps its own model gradient (`torch.func.functional_call` + `grad`, vmapped), gradient distance,
  regularisers, quantile bounds from its own inversion-model prediction, input-gradient sign, clamp schedule, Adam
  state and learning rate, `ReduceLROnPlateau` (one real torch scheduler each), init seed and restarts (the
  lowest-gradient-loss restart per inversion). It writes the same parts (`house_{h}.pt`, `level3.pt`, now also
  recording `wall_s`, `mode` and `batch`) and outputs, and skips any batch member whose part exists.
* **Workers** (`attacks.pipeline --workers W`, the notebooks' `WORKERS`). W TS-Inverse processes on the one GPU, each
  with its own recordings (`assign_workers`: level-1/2 recordings one by one, level-3 batches whole), plus one
  trainer process that builds each recording's aux set, trains its inversion model (the workers wait for that part)
  and runs the learned inverter, so the trainings overlap with the attacks.
* **Shards** (`--shard i --num-shards N`, the notebooks' `SHARD` / `NUM_SHARDS`). Recording j of the name-sorted list
  goes to shard j mod N: disjoint, deterministic, every recording exactly once. Each account mounts the same
  `MyDrive/smart-meter-fl` (a Drive shortcut to the shared folder, named `smart-meter-fl`, in its own My Drive) and
  writes only its own recordings' files and its own aux cache (`aux_cache/shard{i}of{N}`). `eval.score_all` refuses
  to score while any recording lacks an output (`--only`, `--allow-missing` to narrow or override), and the
  notebooks' scoring and gate cells wait until every output is in. This was the gate's layout. On non-owner accounts it broke, because a session cannot see the folders it
  has just created. The full grid keeps every per-session file on local disk instead (see "Full grid").

**Equivalence** (`tests/test_ts_inverse_batch.py`). In float64, batched and sequential agree at every one of 50
steps, at every level (5 houses at levels 1–2; two stacked n = 5 recordings at level 3), to 1e-10 of each quantity's
scale (measured ≤ 1e-15): losses, raw gradients, windows. That checks the algorithm. In float32 (the experiment's
dtype) they agree to 1e-5 (measured ≤ 3.4e-7) until the first *kink crossing*: the batched backward sums in another
order (~1e-7), so a quantity within rounding of a non-differentiable point (a coordinate of the L1 distance
`|view − target|`, a relu of the bounds, the trend's `|·|`, a sign at 0) can fall on the other side of it on one
path. Same windows and loss, another subgradient; after that the trajectories part. Over 50 steps on the fake data
the first crossing came at step 25–32 at levels 1–2 and not at all at level 3. Over the full length they reach the same
scored sMAPE within the sequential path's own spread (`test_full_length_same_scored_smape`, below). CUDA graphs
(`--cuda-graphs`, capturing one batched step) stay off unless the GPU versions of these tests pass on the runtime.

**Full-length tolerance.** It comes from the sequential path alone: the largest difference between any two of five
full-length sequential runs of the same fake recording. S1 and S2 are two unperturbed reruns; U0–U2 have the observed
view moved by one float32 ulp per coordinate (random direction). The two reruns differ at level 1 because the inversion
model's training is not bit-reproducible on a multi-threaded CPU: within a process the first training differs from
later ones, and the first differs between processes, while with one thread every training is bit-identical
(float-order nondeterminism in the threaded kernels; every random draw is seeded). Level 1: n = 5, 20,000 steps per
house; level 3: n = 2, 40,000 steps. sMAPE in percentage points, (largest per-house |difference|, |difference of
means|):

| Pair | Level 1 | Level 3 |  | Pair | Level 1 | Level 3 |
|---|---|---|---|---|---|---|
| S1–S2 | 0.35, 0.15 | 0.00, 0.00 | | U0–U1 | 1.25, 0.06 | 0.48, 0.43 |
| S1–U0 | 1.62, 0.13 | 0.43, 0.40 | | U0–U2 | 0.77, 0.28 | 0.08, 0.03 |
| S1–U1 | 2.41, 0.18 | 0.91, 0.83 | | U1–U2 | 1.14, 0.23 | 0.41, 0.39 |
| S1–U2 | 2.19, 0.41 | 0.50, 0.43 | | **tolerance** (max) | **2.41, 0.41** | **0.91, 0.83** |
| S2–U0 | 1.36, 0.02 | 0.43, 0.40 | | batched–S1 | 1.50, 0.11 | 0.41, 0.40 |
| S2–U1 | 2.15, 0.03 | 0.91, 0.83 | | batched–S2 | 1.24, 0.04 | 0.41, 0.40 |
| S2–U2 | 1.93, 0.26 | 0.50, 0.43 | | batched–U0 | 0.20, 0.02 | 0.05, 0.00 |
| | | | | batched–U1 | 1.08, 0.07 | 0.53, 0.43 |
| | | | | batched–U2 | 0.69, 0.30 | 0.12, 0.04 |

Batched is within the sequential spread against every sequential run (worst: level 1 1.50 / 0.30, level 3
0.53 / 0.43). The test runs level 1 with these level-1 tolerances; both attacks also beat the blind guess on every house.

**Benchmark**: `python -m attacks.bench --n 20 --steps 500` (the first cell after setup in both attack notebooks)
times one synthetic n = 20 level-1 recording sequentially and batched (and with CUDA graphs on cuda) and prints
ms per step and the speedup on the current runtime.

## Aux set (shared by both attacks)

`attacks/aux_gradients.py` builds, per recording, 4096 attacker-pool samples (update, windows) at the recording's
weights, with the public protection settings (level, C, sigma, n). The attacker pool is disjoint from every
neighbourhood. With g = `common.local_update` of 4 windows of one attacker house on 4 random train dates:

| Level | Sample (what the server would see) | Noise std per coordinate |
|---|---|---|
| 1 | g | 0 |
| 2 | `common.protect(g, 2, C, σ, n)` = clip(g, C) + N(0, σ²) | σ |
| 3 | mean over n attacker houses of `common.protect(g_h, 3, C, σ, n)` = mean_h [clip(g_h, C) + N(0, σ²/n)] | **σ / n** |

Level 2 in training is Flower's `LocalDpMod` in weight space, which clips −lr·g to lr·C and adds
N(0, (lr·C·√(2 ln(1.25/δ))/ε)²). The server's g_hat = (w − returned)/lr is therefore clip(g, C) + N(0, σ²) with σ =
`sigma_for(eps, C, δ)`, the recording's sigma as long as `dp.sigma` in config.yaml stays null. Level 3: each house's
share is N(0, σ²/n), the n shares sum to N(0, σ²), and the server's view is their **mean**, so its noise is σ/n. SecAgg+'s
stochastic rounding (about 4e-6) is not modelled. The window draw and the noise use separate seeded streams, so
changing σ changes only the noise. The dates are drawn from those valid for every house in the sample. It reads only
through `data.py`, on the train split.

The set is seeded from `aux_seed(run_seed(n, nb), round)` and cached on disk (`--aux-cache DIR`, default
`OUT/_aux_cache`; in the gate `MyDrive/smart-meter-fl/attacks/aux_cache`, in the full grid local scratch). The key is the recording name, level, C, σ,
n, aux size, seed, windows per house, lr and the aux version, so TS-Inverse and the learned inverter on one recording
share one set, and changing σ (or anything else in the key) makes a new one. A set is about 0.17–0.3 GB (4096 ×
10,416 float32 gradients plus the windows), about 34 GB for the 162-recording grid, so the Colab notebook runs both
attacks per recording and deletes that recording's set once both have succeeded.

## Learned inverter

`python -m attacks.learned_inverter --recording PATH ... --out attack_outputs --aux-cache DIR` (our own code). A
network is **retrained for every recording** at its weights on its aux set. Its input is the update [P]: one house's
row at levels 1–2, `server_view` (the mean) at level 3. It outputs 4 windows at levels 1–2 and 4n at level 3, each
[96] in 0–1, in any order.

- **Prior:** each output slot starts from the attacker pool's same-date mean window for its date
  (`eval.baseline.blind_guess(dates, "same_date")`; at level 3 the 4 date priors repeated for the n houses). The
  network predicts a correction on top: out = clamp(prior + (2·sigmoid(z) − 1), 0, 1), with the head initialised to
  zero. An **untrained inverter outputs exactly the blind guess**, so anything better is learned from the update.
- **Network:** a residual MLP trunk (768, 512; Linear → BatchNorm → ReLU → dropout 0.05 → Linear → BatchNorm plus a
  projected skip), the same architecture as TS-Inverse's inversion model, written independently. Then a linear head
  to K × 96.
- **Loss:** MSE after Hungarian matching of the outputs to the true windows inside each sample (the update does not
  say which window is which; the matching is computed without gradient).
- **Training:** AdamW 1e-3, batches of 32, 75 epochs, `ReduceLROnPlateau` (0.1, patience 7) on the held-out loss: the
  same settings as TS-Inverse's inversion model. The last 10 % of the aux set is held out to pick the best epoch;
  epoch 0 (the blind guess) is a candidate too. No other tuning. Settings: config.yaml `attacks.learned_inverter`.
- **Seeds:** every draw (model init and dropout, shuffling) from (`run_seed(n, nb)`, round, house index −1 = the
  recording, purpose); the aux set from `aux_seed`, the same as TS-Inverse's.
- **Outputs:** `attack_outputs/<recording name>__inverter.pt` = `{"rebuilt": tensor}` ("Attack output format"), and
  `<recording name>__inverter.json` with diagnostics only: train and held-out loss per epoch, best epoch, seeds and
  the aux set used. No scores. Resumable: skipped if both exist with the same settings and aux key, redone otherwise.
  Scored with TS-Inverse in one table by `python -m eval.score_all --blind same_date`.

## Flower wiring (flwr 1.45.0)

All three levels share one server/client API path. Level 1 is that path with nothing added. This is the path that
`SecAggPlusWorkflow` and `secaggplus_mod` require (read from the installed source):

- `SecAggPlusWorkflow.__call__` refuses any context that is not a `LegacyContext`. It drives the
  `LegacyContext`'s legacy `Strategy`: `configure_fit` in its setup stage, and `aggregate_fit` after unmasking.
- `secaggplus_mod` reads the client's reply with `compat.recorddict_to_fitres`, i.e. the legacy FitRes layout
  that a `NumPyClient` produces.

**Simulation:** `flwr.simulation.run_simulation(server_app, client_app, num_supernodes=n)` on the Ray backend
(`train/run.py`). It is the only Python API for Flower's simulation runtime in 1.45.0. It prints a deprecation
notice in favour of the `flwr run` CLI, which runs the same `ServerApp`/`ClientApp` objects.

**Server** (`train/app.py`, `train/fedsgd.py`):
`ServerApp` with `@app.main()` → `LegacyContext(strategy=FedSGD, config=ServerConfig(num_rounds=T))` →
`DefaultWorkflow(fit_workflow=RoundRunner(inner))`, run on a `MeteredGrid` that wraps the `Grid`.

- `FedSGD` is a legacy `flwr.server.strategy.Strategy`. `configure_fit` samples all n clients and puts the 4
  dates in the fit config. `aggregate_fit` takes the mean of the updates and applies `w -= lr * mean`.
- `RoundRunner` times the inner fit workflow, then logs val MSE and writes the recordings.
- `MeteredGrid.send_and_receive` adds up the protobuf size of every reply's content per node.
- Levels 1–2: `inner = flwr.server.workflow.default_workflows.default_fit_workflow`. Level 3:
  `inner = SecAggPlusWorkflow(...)`.

**Client** (`train/client.py`): `ClientApp(client_fn=..., mods=[])`. `client_fn` maps
`node_config["partition-id"]` i to `house_ids[i]` and returns a `NumPyClient`. Its `fit` returns
`(arrays, weight, {"house_id": ...})`. Every house reports the same weight (`simulation.client_weight` = 1000,
see level 3). Just before returning, the client seeds numpy's global generator from
`noise_seed(run_seed, round, partition id)`. LocalDpMod's noise (level 2) and SecAgg+'s stochastic rounding
(level 3) both draw from it, so reruns give identical files.

**Level 2: Flower's built-in local DP (`LocalDpMod`).** `mods=[LocalDpMod(clipping_norm=lr·C, sensitivity=lr·C,
epsilon=eps, delta=delta)]`. LocalDpMod clips "parameters returned minus parameters received" and then adds
N(0, std²) with std = sensitivity·√(2 ln(1.25/δ))/ε from numpy's global RNG (read from the flwr 1.45.0 source,
`flwr/supercore/differential_privacy.py: add_localdp_gaussian_noise_to_params`). So at level 2 the client
returns its **new weights** w − lr·g instead of the gradient, which makes "returned minus received" the true update
−lr·g. The server converts each reply back to gradient space, ĝ = (w − returned)/lr. Since the update is lr times
the gradient, clipping it to lr·C is clipping g to C, and the noise std lr·C·√(2 ln(1.25/δ))/ε becomes exactly
`sigma_for(eps, C, delta)` in gradient terms. `server_view [n, P]` holds the ĝ rows in `house_ids` order, and
the aggregate step is the same FedSGD step as level 1, `w -= lr · mean(ĝ)`.

**Level 3: Flower's SecAgg+ plus our `noise_share_mod`.**
- Server: `inner = SecAggPlusWorkflow(num_shares=5, reconstruction_threshold=3, clipping_range=...)`, with
  quantisation and modulus at Flower's defaults (2²² and 2³²). **`num_shares` = 5, not 4: flwr 1.45.0 bumps even
  share counts to odd, and 4 crashes the clients.** Its `setup_stage` turns an even `num_shares` (≠ n) into
  `num_shares + 1` for the neighbour ring *after* it has sent the even value to the clients, which then crash
  with an IndexError in `_share_keys`. 5 is what Flower itself would use for 4. `reconstruction_threshold`
  stays 3.
- Client: `mods=[secaggplus_mod, NoiseShareMod(C, sigma, n, run_seed, clipping_range)]`
  (`train/noise_share_mod.py`). The first mod is the outermost, so `noise_share_mod` sees the client's plaintext
  gradient. It clips it to C and adds the noise share N(0, (σ/√n)²) via `common.protect(update, 3, ...)`, seeded
  from (run_seed, round, partition id), before `secaggplus_mod` quantises and masks it. eps = none means clip only.
  It also counts the values with |x| > clipping_range and reports the count in the fit metrics, which SecAgg+
  forwards unmasked, so the server can log it and fail the run.
- SecAgg+ multiplies each update by `num_examples / max_weight` before clipping it to ±clipping_range and quantising
  it. `client_weight` is 1000 = Flower's default `max_weight`, so the factor is exactly 1: the quantisation step
  is 2·clipping_range/2²² (3.8e-6 for 8.0) and SecAgg+ clips at exactly clipping_range. (With weight 1 the step
  would be about 1000× coarser.)
- `FedSGD.aggregate_fit` gets results whose parameters all hold the same unmasked, de-quantised vector. Flower
  divides it by the total weight, so with equal weights it is the **mean** of the n protected updates, not their
  sum (read from the 1.45.0 source and confirmed by `test_level3_view_times_n_is_sum_of_clipped_updates`: with
  n = 5, eps = none, clipping_range 8.0, the max per-coordinate |server_view·n − sum of clipped true updates| was
  1.39e-05, against a quantisation step of 2·8.0/2²² = 3.81e-06 and the test's bound n·step = 1.91e-05). That
  vector is the `[P]` `server_view`, recorded with `view_is_sum = False`. **Attacks multiply it by n** to get the
  sum. The aggregate step is `w -= lr · server_view`.
- `MeteredGrid` counts the bytes of all four SecAgg+ stages.

## Handshakes

These are the agreements both halves of the project code against. Change them only by agreement, and update this
section when you do.

### common.py

- `load_config(path="config.yaml")`
- `Model`: Linear(48,64) -> sigmoid -> Linear(64,64) -> sigmoid -> Linear(64,48). MSE loss.
- `num_params(model)` -> P (P = 10416)
- `local_update(model, windows, lr)`: windows is a float tensor [4, 96] scaled 0–1. Inputs are the first 48
  readings, targets the last 48. One FedSGD step: compute the mean MSE gradient over the 4 windows and return
  it as a flat tensor [P]. Do NOT modify the model in place. The update is defined as the gradient; the server
  applies model -= lr * aggregate. (TS-Inverse matches gradients.)
- `protect(update, level, C, sigma, n, *, generator=None)`:
  - level 1: return unchanged
  - level 2: clip to L2 norm C, add N(0, sigma^2) per coordinate
  - level 3: clip to L2 norm C, add N(0, (sigma/sqrt(n))^2) per coordinate (the noise share)
  - sigma None or 0 means no noise (level 3, eps = none)

  The generator comes from run_seed so the noise is reproducible.
- `sigma_for(eps, C, delta)` = C * sqrt(2*ln(1.25/delta)) / eps; returns 0 when eps is None.
  Caveat: the classic Gaussian bound is only proven for eps < 1, so eps = 8 is a per-round label
  and the zCDP accountant's total is the reported guarantee.
- `run_seed(n, k)` = 1000*n + 10*k, plus `set_seeds(seed)` for torch, numpy and random.
- `flatten` / `unflatten` helpers between state_dict and [P].

### config.yaml

config.yaml is the single source of settings. Nothing is hard-coded elsewhere. Values that calibration
produces (lr, T per n, C, clipping_range, sigma per eps) stay null until `train.freeze_calibration` fills them
in (see "Calibration"). How they are chosen is in `calibration_procedure`.

### Recording format

One `torch.save` dict per run per attacked round at

```
recordings/L{level}_eps{eps}_n{n}_nb{k}_r{round}.pt
```

(`eps0` for level 1 and level-3 no-noise), with keys:

| Key | Content |
|---|---|
| `level`, `eps`, `n`, `nb`, `round` | run identifiers |
| `server_view` | `[n, P]` for levels 1–2; `[P]` for level 3, as returned by Flower's aggregate step, de-quantised |
| `view_is_sum` | bool |
| `global_model` | state_dict at the start of that round |
| `true_windows` | `[n, 4, 96]` |
| `house_ids` | list of n, same order |
| `dates` | 4 `"YYYY-MM-DD"` |
| `lr`, `C`, `sigma` | |
| `round_time_s` | |
| `bytes_per_house` | |
| `env` | dict: `python`, `flwr`, `torch` (str), `cpu_model` (str), `cpu_cores` (int), `gpu_visible` (bool) |

`view_is_sum` only matters at level 3, where `server_view` is the single `[P]` aggregate instead of one row per
house. It is always False at levels 1–2. At level 3 it is also False, because Flower's SecAgg+ aggregate is the
**mean** of the n updates: attacks multiply `server_view` by n to get the sum. At level 2 `server_view` holds
the gradient-space rows ĝ = (w − returned)/lr (see "Flower wiring"). At level 3 with eps = none, `sigma` is 0.0.
`env` was added in Stage 4 by agreement. At level 1, `C` and `sigma` are None (no clipping, no noise).
`attacks/recording.py: load_recording(path)` checks every key and shape. It loads with `weights_only=True`, so a
file from the shared Drive cannot run code.

### data.py interface

- `get_neighbourhood(n, k)` -> n house IDs (deterministic in n, k)
- `valid_dates(house_ids, split)` -> list of `"YYYY-MM-DD"`
- `get_windows(house_ids, dates, split)` -> tensor `[houses, dates, 96]` in 0–1
- `attacker_houses()` -> 500 IDs
- `unscale(x)`

`data.py` only routes: with `SMART_METER_DATA` unset or `real` it loads `data_real.py`, with
`SMART_METER_DATA=fake` it loads `data_fake.py`. `tests/conftest.py` sets `fake`, so pytest never needs the
real data. `data.FAKE` says which one is loaded. The real loader reads the cleaned file
`data.processed_file` (default `data/processed/clean_2013.npz`, gitignored); the env var
`SMART_METER_PROCESSED` points it somewhere else, e.g. the copy on the shared Drive in Colab. If neither
exists it stops with an error rather than falling back to fake data. In the real data, for one n the
neighbourhoods k = 0, 1, 2 never share a house.

### Attack output format

One `torch.save({"rebuilt": tensor})` per recording per attack, scaled 0–1 like `true_windows`, at

```
attack_outputs/L{level}_eps{eps}_n{n}_nb{k}_r{round}__{attack}.pt     attack = inverter | tsinverse
```

(the recording's own name plus `__inverter` or `__tsinverse`). Shape `[n, 4, 96]` at levels 1–2 (row i =
house i's 4 windows, in any order) and `[4n, 96]` at level 3 (every window rebuilt from the aggregate, in any
order). Scoring pairs them with the true windows itself (Hungarian matching). Loaded with
`weights_only=True`.

### Seed convention

Houses depend only on (n, k). run_seed sets the model init, per-round dates and noise. The same run_seed is used
at every level.

## Evaluation

```bash
python data_real.py prepare        # once: data/raw/ -> data/processed/clean_2013.npz, then a summary
python -m eval.score_all           # recordings/ + attack_outputs/ -> results/summary.md, summary.csv, per_house.csv, per_day.csv
python -m eval.figures             # results/fig_attack_vs_houses_r{round}.png
python -m eval.exposure            # results/exposure.csv, fig_exposure.png (level 3)
python -m eval.forecast_table      # logs/*_test.json -> results/forecast.md, forecast.csv
```

`score_all` takes `--recordings`, `--attacks`, `--out` and `--blind weekday|same_date`.

**Definitions** (`eval/metrics.py`, `eval/baseline.py`):

- **Blind guess:** for each of the window's 2 days, the attacker pool's mean day for that weekday over its
  train days (`--blind same_date`: the pool's mean on that exact date, a stronger baseline).
- **sMAPE** in kWh, 0 to 200 %. Readings where both values are 0 count as a match.
- **Matching:** one-to-one, minimising total sMAPE (Hungarian), within a house's 4 windows at levels 1–2 and
  over all 4n windows at level 3. Caveat: because the matching sees the truth, an attacker that outputs many
  varied windows gets a small selection advantage (a noisy blind guess scores slightly below blind on sMAPE in
  `tests/test_eval.py`).
- **Routine timing:** morning rise = the largest jump between 04:00 and 12:00; evening peak = the highest
  reading between 16:00 and midnight; both on a 3-reading moving average. Error in hours, mean of the 2 days.
- **Home or away:** a day is "away" if mean use 09:00–17:00 is below 1.3 × the median 01:00–05:00 use.
  Accuracy per house, plus pooled balanced accuracy (away days are rarer).
- **Protection holds:** per score, the attack's improvement over the blind guess, paired per house over all
  houses and neighbourhoods, is at most 2 standard errors. `protection_holds` = this holds for sMAPE, rise
  error, peak error and home/away.
- **Per-house exposure (level 3):** Spearman correlation of attack success (blind sMAPE − attack sMAPE) with
  the house's share of the neighbourhood's use and with its RMSE distance from the blind guess.
- **Forecast cost:** test MAE and RMSE in kWh from each run's `_test.json`, mean ± SE over k.

## Future work

- **Dropouts:** what happens when some meters drop out during a round, since this is where SecAgg's protection may
  weaken.
- **Microcontroller cost:** running the protected client on a meter-class microcontroller (an EFR32MG24 / Arm
  Cortex-M33 development kit) and measuring time, memory and energy, including key agreement.
- **Side channels:** whether power or timing measurements of the on-device noise and mask generation leak the
  values the protection depends on.

These are planned as a follow-up directed research project.

## Key references

- Meijer et al. *TS-Inverse: A Gradient Inversion Attack Tailored for Federated Time Series Forecasting Models.*
  IEEE SaTML 2025. [arXiv:2503.20952](https://arxiv.org/abs/2503.20952)
- Delgado Fernández et al. Privacy-preserving federated learning for residential short-term load forecasting. 2021.
- Wu et al. *Learning to Invert: Simple Adaptive Attacks for Gradient Inversion in Federated Learning.* UAI 2023.
- Abadi et al. *Deep Learning with Differential Privacy.* ACM CCS 2016.
- Bonawitz et al. *Practical Secure Aggregation for Privacy-Preserving Machine Learning.* ACM CCS 2017.
- Bell et al. *Secure Single-Server Aggregation with (Poly)Logarithmic Overhead* (SecAgg+). ACM CCS 2020.
- Kairouz et al. *The Distributed Discrete Gaussian Mechanism for Federated Learning with Secure Aggregation.*
  ICML 2021.
