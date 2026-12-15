# Overleaf Bidirectional Synchronization (`paper/` <-> `../ABM_Uni_v3_overleaf`)

This repository keeps its LaTeX manuscript sources under `paper/` while collaborating with coauthors on a **separate** Overleaf Git clone (`../ABM_Uni_v3_overleaf`). Synchronization is managed by [`scripts/sync_overleaf.py`](../scripts/sync_overleaf.py) using the explicit configuration in [`configs/overleaf_sync.yml`](../configs/overleaf_sync.yml).

## What is synced (and what is never touched)

- **Synced automatically** (discovered from active `\includegraphics`, `\input`, `\include`, `\bibliography`, and `\addbibresource` in `entrypoints`, ignoring `%` comments and `\iffalse...\fi`):
  - `ABM_paper.tex`
  - `response_to_reviewers.tex` (pdflatex-ready LaTeX mirror of `docs/jedc_response_to_reviewers.md`)
  - `bibliography.bib`
  - Active figures in `images/` (`.pdf`)
  - Active LaTeX tables in `tables/` (`.tex`)
- **Excluded from Overleaf:** simulator CSVs, JSON manifests, build artifacts (`.aux`, `.log`, `.pdf`, `.bbl`), `extended_abstract.*`, `ABM_JEDC.tex`, `paper/AGENTS.md`, and internal notes.
- **Protected on Overleaf (never overwritten or pruned):** `cover_letter.tex`.

## One-time token setup (outside the repository)

Store the Overleaf Git token in a dedicated credential file outside both repos:

```bash
git config --global credential.https://git.overleaf.com.helper "store --file $HOME/.git-credentials-overleaf"
cd /home/danielemdn/Documents/repositories
git clone https://git@git.overleaf.com/680a029fb239647dc7aedf80 ABM_Uni_v3_overleaf
chmod 600 ~/.git-credentials-overleaf
```

## Daily workflow with coauthors

Always run from the `ABM_Uni_v3` repository root (`conda activate main`).

### 1. Check status before working
```bash
python -m scripts.sync_overleaf status
```

### 2. Pull coauthor edits from Overleaf into `paper/`
```bash
python -m scripts.sync_overleaf pull
```
If both you (locally) and a coauthor (on Overleaf) edited the same `.tex` file since the last sync, `pull` blocks safely instead of overwriting either side. Re-run with 3-way merge:
```bash
python -m scripts.sync_overleaf pull --merge
```
- Non-overlapping edits auto-merge cleanly.
- Overlapping edits write standard `<<<<<<<` / `=======` / `>>>>>>>` conflict markers into `paper/<file>` for manual resolution.

### 3. Push local manuscript / figure / table updates to Overleaf
Preview first:
```bash
python -m scripts.sync_overleaf push --dry-run
```
Copy into `../ABM_Uni_v3_overleaf` (add `--prune` when removing obsolete figures/tables):
```bash
python -m scripts.sync_overleaf push
```
Inspect and push to Overleaf remote:
```bash
git -C ../ABM_Uni_v3_overleaf status
git -C ../ABM_Uni_v3_overleaf diff --stat
git -C ../ABM_Uni_v3_overleaf add -A
git -C ../ABM_Uni_v3_overleaf commit -m "Sync revised manuscript from ABM_Uni_v3"
git -C ../ABM_Uni_v3_overleaf push origin main
```
*(Or use `python -m scripts.sync_overleaf push --commit "Message" --push-remote` once comfortable.)*

## Safety guardrails

- `push` automatically runs `git fetch origin` in `../ABM_Uni_v3_overleaf` and **refuses to run** if Overleaf has unpulled coauthor commits, uncommitted local edits, or modified files since the last sync baseline (`.git/overleaf_sync_state/`).
- Override only intentionally (e.g., initial migration) with `--force`.
