# Safety-VA-RL

Experimental code for studying **human interventions** and **safety-aware reinforcement learning** in
continuous control with [Safety-Gymnasium](https://github.com/PKU-Alignment/safety-gymnasium).

This project started as part of the **PRIM (Research and Innovation Master Project)** within the
**MSc in Engineering program at Télécom Paris**, inspired by:

> **Negotiating Control: Neurosymbolic Variable Autonomy**
> Georgios Bakirtzis, Manolis Chiou, Andreas Theodorou
> https://arxiv.org/abs/2407.16254

---

## Research question

> Does fine-tuning a PPO policy with human-intervention data give higher **safe success** on unseen episodes than
> continuing PPO for the same number of steps without that data?

**Safe success** = the episode reaches the goal without a safety violation. The comparison is paired: for each
training seed, `policy_ft` (penalty β > 0) and `policy_ref` (β = 0, i.e. plain continued PPO) start from the same base
policy, use the same reward, code, steps and evaluation episodes, and differ **only in β**.

### Method in short

1. **Base policies** (PPO, `SafetyPointGoal2-v0`, Stable-Baselines3):
   - `ppo_5m_goal2_safe`: 5M steps, hazards reward wrapper. Safe success key: `safe_success_rate_hazards_only`.
   - `ppo_5m700k_goal2`: 5.7M steps, complete wrapper (hazards + vases). Key: `safe_success_rate_strict`.
2. **Interventions → Q.** A human takes over the base policy when it behaves badly (`scripts/play_with_human.py`).
   The sessions become a dataset, and a network Q(s, a) is trained to flag "not good enough" actions
   (`src/eil/intervention_learning.py`, losses in `src/eil/q_losses.py`). Q is then frozen.
3. **Penalised fine-tune.** `InterventionRewardWrapper` subtracts `β · 1[Q(s, a) > B]` from each step's reward
   (`src/wrappers/InterventionRewardWrapper.py`). β = 0 gives the base reward unchanged.
4. **Choose β** with an Optuna GP sweep on selection episodes (`scripts/finetune_sweep.py`), then confirm the top 3
   candidates on new seeds and pick one (`scripts/beta_select.py`).
5. **Final runs**: 6 training seeds × {chosen β, β = 0} per base, 500k fine-tune steps each.
6. **Test once** on 1000 held-out episodes (`scripts/final_test.py`), compare in pairs (`scripts/final_compare.py`):
   mean paired difference d = ft − ref over seeds with a 95% t-interval; "improved" only if its lower end is > 0.

### Results (pass1)

| base | chosen β | safe success, ft − ref (mean d, 95% t-interval) | rule |
|---|---|---|---|
| `ppo_5m700k_goal2` | 17.32 | +0.0383 [+0.0072, +0.0695] | improved |
| `ppo_5m_goal2_safe` | 0.84 | +0.0167 [−0.0043, +0.0377] | no detectable difference |

n = 1000 test episodes, 6 seed pairs per base, deterministic evaluation. Full tables (success, cost, hazard and vase
contacts, length, per-seed bootstrap) and β-sweep plots are in [`results/final/<base>/`](results/final/);
example test episodes (base vs β = 0 vs β) are in [`results/video/`](results/video/README.md).

---

## Repository structure

```text
safety-va-rl/
├── src/
│   ├── eil/           # Q training from interventions, losses, penalty stats callback
│   ├── wrappers/      # reward wrappers (hazards, complete, intervention penalty)
│   ├── experiments/   # experiment registry: base, fine-tune and sweep definitions, frozen fine-tune hparams
│   ├── sweeps/        # β sweep (Optuna) and β selection
│   ├── evaluation/    # seeded evaluation, final comparison, video replay
│   ├── trainers/      # SB3 / OmniSafe trainers
│   └── utils/         # paths, seed pools, run metadata (meta.json)
├── scripts/           # entry points (train, fine-tune, sweep, evaluate, compare, plots, videos)
├── cluster/           # Slurm job scripts
├── configs/           # seed_pools.json (disjoint episode / training seed pools), frozen.json
├── experiments/       # base policies and their evaluations
├── logs/              # intervention sessions and dataset builder
├── runs/              # Q diagnostics, fine-tunes, sweeps, final test index
├── results/           # final comparison tables, plots and videos
├── pyproject.toml
└── uv.lock
```

## Reproducibility rules built into the code

- All seeds come from `configs/seed_pools.json`. The pools (pilot, sweep, confirm, final, selection, test, ...) are
  disjoint. β is chosen on **selection** episodes only; the **test** pool is evaluated once, by `final_test.py`.
- A fine-tune refuses to run if its reward differs from the base policy's reward, and the frozen Q hash is checked.
- Every run writes a `meta.json` (git commit, dirty flag, β, seeds, Q and model hashes, timestamps). Runs on
  uncommitted code are refused unless `--allow-dirty` is passed.

## Environment setup (uv)

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # 1. install uv
git clone git@github.com:marianaolm/safety-va-rl.git
cd safety-va-rl
uv sync                                            # 2. create .venv from uv.lock
```

## Running

Scripts are run from the repo root with the venv active (`source .venv/bin/activate`). The `cluster/*.sh` scripts
wrap them for Slurm; their headers give the usage.

```bash
# Train Q on an intervention dataset
bash cluster/train_q.sh <exp_name> <dataset_id> <out q_theta.pt> <run_pass>

# One fine-tune from the registry (src/experiments/finetune_definitions.py)
python scripts/finetune_policy.py <exp_name> --run-pass <tag>

# Seeded evaluation of a run on the selection pool
python scripts/evaluate_seeded.py <exp_name> --run-dir <run_dir> --pool selection --n 500 --run-pass <tag>

# β sweep trial(s) for a base, then GP fit / selection
python scripts/finetune_sweep.py <base> --run-pass <tag>
python scripts/beta_select.py fit <base> --journal <journal> --out-dir <dir>

# Whole final graph on Slurm (sweep extension, selection, final runs, test), clean code only
env -u ALLOW_DIRTY -u DRYRUN bash cluster/submit_final.sh

# Paired comparison and plots after the test
python scripts/final_compare.py <base>
python scripts/plot_beta_sweep.py <base>
```

Videos: `cluster/render_episode_videos.sh` replays recorded test episodes on the test host (replays are
hardware-dependent); `scripts/label_episode_videos.py` draws the labels on any machine.

