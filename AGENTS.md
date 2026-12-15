# AGENTS.md — ABM_Uni_v3 (Scientific Verification & Exploration)

This repository is a scientific instrument: changes must make the simulator **more correct, more reproducible, and more falsifiable**. Prefer clarity over cleverness, and tests/diagnostics over vibes.

## Mission
- Primary goal: enable **scientific verification** (replication, invariants, sanity checks) and **exploration** (parameter sweeps, counterfactuals).
- Default posture: be skeptical. When changing behavior, also add checks that would catch if the change is wrong.

## Repo map (quick orientation)
- `scripts/run.py` is the main simulation runner; simulations are configured via YAML scenario files.
- Example scenario configs live under `configs/scenarios/` (e.g. `configs/scenarios/section4_microstructure_model0_static.yml`).
- Per-scenario outputs (plots/logs/results) are written under `abm_results/scenarios/<scenario_name>/`.
- Core mechanics:
  - v3 pool math: `core/uniswapv3_pool.py`
  - LP agents and position accounting: `core/agents.py`
  - reference market + utilities: `core/utils.py`

## Non-negotiables (scientific hygiene)
1. **Reproducibility first**
   - All experiments must be reproducible from a scenario YAML and a seed.
   - If you add RNG usage, thread the seed explicitly and keep it discoverable in logs/outputs.
   - Never rely on wall-clock time or non-deterministic iteration order for scientific results.

2. **Every behavioral change needs a “why it’s true” artifact**
   - Add or update at least one of:
     - a unit test / property test,
     - an invariant check (assertion with informative message),
     - a diagnostic plot/statistic written to results,
     - or a documented derivation/assumption in `docs/`.

3. **Do not silently overwrite results**
   - Treat result folders as experimental records.
   - If generating new outputs, use a new `config_name` (scenario name) or a timestamped/numbered subfolder.

4. **Keep the simulator falsifiable**
   - Prefer exposing parameters in YAML over hard-coding.
   - Prefer explicit assumptions to “magic numbers”.

## How to run (local workflow)
- Activate conda env: `conda activate main`
- Run a scenario (example): `python -m scripts.run --config configs/scenarios/section4_microstructure_model0_static.yml`
- Run tests: `pytest -q`

If you add new CLI flags or scenario keys, update `docs/` and ensure at least one `configs/scenarios/*.yml` example stays runnable.

## What to do when asked to change something
Always follow this sequence:
1. **Restate the scientific claim** in one sentence (what should become measurably true?).
2. Identify the *minimum* mechanism(s) that must change.
3. Add/extend a check that would fail before the change and pass after.
4. Implement.
5. Re-run the smallest scenario + tests.
6. Summarize: what changed, which evidence supports correctness, what assumptions were introduced.

## Coding standards (pragmatic, scientific)
- Keep functions small and explicit; prefer readability over micro-optimizations.
- Add docstrings for nontrivial math (state units! token0/token1, sqrt-price S vs price P).
- Avoid “silent” behavior: validate inputs early (especially YAML configs).
- When performance matters, measure first; if optimizing, keep a clear baseline and add regression checks.

## Verification checklist (use these as guardrails)
When touching pool math / swaps / fee allocation:
- Check invariants: no negative active liquidity beyond eps; monotonic tick movement inside segment; fee-on-input consistency.
- Add tests around boundary cases (near tick boundaries, zero liquidity “desert”, tiny swaps, large swaps).

When touching LP accounting (PnL, IL/LVR, fees):
- Verify units and numéraire (token1 valuation).
- Add at least one conservation-style check (e.g., value changes match realized flows + fees within tolerance).

When touching stochastic components:
- Ensure seeds control all RNGs used (Python `random` + NumPy).
- Add a distribution sanity test (mean/variance within tolerance over many draws) only if it’s stable enough.

## Results & diagnostics conventions
- Outputs should be written under the scenario’s results root (`abm_results/scenarios/<scenario_name>/...`).
- Any new metric should be:
  - logged in a machine-readable form (CSV/JSON),
  - and optionally plotted (Plotly is already used in `run.py`).

## “Exploration mode” patterns (approved)
- Parameter sweeps should live in scripts like `run_multiple.py` / dashboard runners, but always:
  - record the full config used,
  - record the code version (git commit hash if available),
  - and output a single summary table to compare runs.

## What NOT to do
- Don’t refactor large sections without preserving outputs/behavior or adding equivalence checks.
- Don’t change defaults in ways that break existing scenarios without a migration note.
- Don’t remove diagnostics just to make code “cleaner” unless replaced by better ones.

## Evidence-driven planning
- After new evidence or a review, assess whether it changes the scientific conclusions, priorities or remaining work. Update the active plan and next actions accordingly; do not follow the initial plan mechanically.
- Add, revise, deprioritize or remove proposed analyses when justified by the evidence, or narrow the intended claims instead. If the plan remains appropriate, retain it and briefly explain why.
- Document updates follow this substantive reassessment; bookkeeping is not a substitute for deciding what still needs to be done. Keep relevant notes consistent without requiring a particular document or checklist to drive the science.
- Preserve historical results and distinguish completed work from proposals. Plan changes do not authorize additional simulations or manuscript edits; respect the user's approval boundaries. Do not rerun unchanged tests or simulations solely to update planning notes.

## Communication format for agent output (when making a PR / patch)
Provide:
- **Claim:** what should now be true
- **Evidence:** tests run + key metrics/plots (paths)
- **Risk:** what might still be wrong / assumptions
- **Reproduce:** exact command(s) + scenario file used
