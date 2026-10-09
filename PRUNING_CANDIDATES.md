# Repository pruning candidates (paper-focused)

**Repository:** `ABM_Uni_v3`  
**Purpose:** identify material that appears outside the reproducible production path for the paper manuscript.  
**Status:** requested cleanup applied in the working tree and verified. See the cleanup record at the end of this document.

## Scope and safety rule

The target is not merely a clean checkout: retain the manuscript(s), the scripts and inputs needed to regenerate manuscript figures/tables/results, the exact paper figures/tables, and the simulator/model code and configuration on which those scripts depend. A file not directly included by LaTeX can still be a data source, a provenance record, or a dependency. Therefore this document separates high-confidence generated clutter from material needing review; it is not an instruction to mass-delete directories.

The working tree had pre-existing edits and untracked material when audited. Do not stage, discard, or remove any such material as part of this cleanup without identifying its owner and preserving it. Before deleting tracked files, first commit the intended cleanup changes (including this manifest and any ignore-rule updates), as requested. Then verify the commit and rebuild the paper from a clean checkout.

## A. High-confidence removable after the cleanup commit

These are generated build/profiling artifacts, not manuscript sources. They can be regenerated or are not part of the paper production chain. They are currently tracked, so removing them requires a commit.

- `paper/ABM_paper.aux`
- `paper/ABM_paper.blg`
- `paper/ABM_paper.fdb_latexmk`
- `paper/ABM_paper.fls`
- `paper/ABM_paper.out`
- `paper/ABM_paper.synctex.gz`
- `scripts/profile_results.prof`

Retain the manuscript PDF unless the project explicitly adopts a source-only policy: it is a useful deliverable and was not classified as disposable build state.

## B. Strong candidates, but confirm retention policy first

### `tmp/` generated regeneration outputs

`tmp/manifest.json` identifies these files as temporary outputs from `scripts/analysis/regenerate_paper_figures.py`. The script's paper-stable outputs live under `paper/images/`; no tracked source references to `tmp/` files were found. The temporary files can likely be removed after confirming the manifest is no longer needed for provenance/debugging:

- `tmp/259572_static_LPpassiveshare1_pjit0.0_1_price_steps10000.html`
- `tmp/259572_static_LPpassiveshare1_pjit0.0_1_price_steps10000.png`
- `tmp/analysis/html/pnl_heatmap.html`
- `tmp/analysis/png/pnl_heatmap.png`
- `tmp/microstructure_acf_static_vs_toxicity.pdf`
- `tmp/microstructure_acf_static_vs_toxicity.png`
- `tmp/microstructure_price_static_vs_toxicity.pdf`
- `tmp/microstructure_price_static_vs_toxicity.png`
- `tmp/model2_blocksize_ratio_combined.html`
- `tmp/model2_blocksize_ratio_combined.pdf`
- `tmp/model2_blocksize_ratio_combined.png`
- `tmp/model2_blocksize_ratio_combined_manifest.json`
- `tmp/model2_blocksize_ratio_values.csv`
- `tmp/model2_delta_lvr_blocksize_combined.html`
- `tmp/model2_delta_lvr_blocksize_combined.pdf`
- `tmp/model2_delta_lvr_blocksize_combined.png`
- `tmp/model2_delta_lvr_blocksize_combined_manifest.json`
- `tmp/model2_delta_lvr_blocksize_values.csv`
- `tmp/pnl_heatmap_values.csv`
- `tmp/representative_static_price_values.csv`

Retain `tmp/manifest.json` until its provenance information is deliberately moved to a durable location or confirmed redundant.

### Slide deck and slide-only assets

These are not referenced by the tracked TeX manuscripts checked during this audit, and are apparently a separate deliverable. If the slide deck is no longer maintained, the following tracked files can be removed together:

- `slides/deck.md`
- Every tracked file under `slides/assets/figures/` (all slide-only image assets)

Do not remove if the AMASES 2026 deck remains an active deliverable. There are also untracked slide-related items in the working tree; they were not inventoried as deletion candidates.

## C. Unreferenced paper image exports: review individually, not yet safe

The audit scanned all tracked `.tex` files for `\\includegraphics` references. These tracked exports under `paper/images/` did not match a TeX image reference. They may be redundant interactive/alternate exports, but could be useful for exploration, supplementary material, or external sharing. Remove only after checking the intended paper package and any non-TeX consumers.

- `paper/images/259572_static_LPpassiveshare1_pjit0.0_1_price_steps10000.html`
- All files under `paper/images/analysis/html/`
- `paper/images/analysis/png/dex_share_barplot.png`
- `paper/images/analysis/png/fee_value_barplot.png`
- `paper/images/analysis/png/mean_fee_barplot.png`
- All files under `paper/images/analysis/png/vol_cond_*.png`
- `paper/images/microstructure_acf_static_vs_toxicity.png`
- `paper/images/microstructure_price_static_vs_toxicity.png`
- `paper/images/model2_blocksize_ratio_combined.html`
- `paper/images/model2_blocksize_ratio_combined.png`
- `paper/images/model2_delta_lvr_blocksize_combined.html`
- `paper/images/model2_delta_lvr_blocksize_combined.png`

For the last four combined figures, the PDF variants are referenced by the manuscript and must be retained; only the unreferenced HTML/PNG variants are candidates. Do not delete figures simply because they are not included in the main `ABM_paper.tex`: other TeX entrypoints/appendix files may use them.

## D. Not safe to classify from filename/reference scan alone

These contain research results, data, code, or likely reproducibility dependencies. They are deliberately **not** listed as removable pending a paper-content and dependency trace:

- `paper/tables/**`: tables, CSV source values, and figure/table provenance manifests.
- `paper/images/**` files referenced by any tracked TeX manuscript, plus all `paper/figures_st_app/**` referenced figures.
- `paper/*.tex`, bibliography files, `.bbl` files, and manuscript PDFs. The `.bbl` files are generated, but retaining them can make the current paper snapshot buildable without rerunning bibliography processing; decide policy before removal.
- `scripts/analysis/**` and other scripts. Some are paper figure/table generation tools; others may be unrelated. Establish a script-to-figure/table/content map before pruning scripts.
- `core/**`, `configs/paper/**`, the scenario YAMLs used for microstructure figures, and `abm_results/**` source snapshots. Paper regeneration depends on a combination of model code, configurations, caches, and data; no complete dependency closure has yet been established.
- `literature/**`, `biblio_additions.md`, `paper/results_provenance.md`, and paper notes. These may support citations, provenance, or textual claims even if not loaded by LaTeX.
- `docs/**`, tests, package/dependency metadata, root instructions, and `abm_webapp/**`. These are outside manuscript figure inclusion but may be needed for project maintenance, model execution, tests, deployment, or other maintained outputs.

In particular, do not delete all simulator code, configs, or result snapshots merely because the manuscript PDF already exists: doing so would retain the rendered paper but lose the ability to reproduce its scientific content.

## E. Untracked and modified working-tree material: preserve pending owner review

At audit time, tracked local modifications included `.gitignore`, `docs/agents_spec.md`, paper LaTeX/build outputs, two paper plotting scripts, and a test. `TODO.md`, many `abm_results/scenarios/lvr_summary_only_test/...` run directories, and slide/document files were untracked. These are not approved removal candidates. Inspect and preserve, commit, or separately archive them before cleanup; do not rely on `git clean` or broad recursive deletion.

## Cleanup execution record

- Before deleting anything, committed the pre-existing tracked working-tree edits and this pruning manifest as checkpoint commit `55b7c10653e55b5b3f07f9ca7eee497bf1c7f673` (`chore: checkpoint paper work before repository pruning`). This intentionally included the user's pre-existing tracked edits as authorized; unrelated untracked work was not included.
- Removed the tracked candidates from sections A, B, and C, except `tmp/manifest.json` (not listed for removal) and all slide material. Total removed: 81 tracked files.
- No files under `slides/` were selected or removed. `paper/images/model2_blocksize_ratio_combined.pdf` and `paper/images/model2_delta_lvr_blocksize_combined.pdf` and other TeX-referenced figures were retained.
- Validated a clean copy of the staged post-removal tree with `latexmk -cd -pdf paper/ABM_paper.tex`; exit code 0, 37-page PDF generated. LaTeX emitted pre-existing layout warnings (overfull/underfull boxes), but no missing-figure errors.
- Ran `tests/test_paper_figure_style_config.py` and `tests/test_run_paper_figures.py`: 10 passed. `conda run` emitted an environment activation diagnostic even though pytest completed successfully; these tests also ran against the pre-cleanup code, which was unchanged by the deletions.
- Untracked `TODO.md`, experimental `abm_results` runs, and untracked slide/document items were left untouched.

## Verification performed

- Confirmed the repository root and inspected `git status`, tracked paths, recent commit, and the current diff summary.
- Scanned all tracked TeX files for image inclusions and compared references with tracked paper images.
- Read `paper/AGENTS.md`: it identifies `paper/images/` as paper-stable snapshots, recommends `latexmk -cd -pdf` for builds, and describes cleaning generated auxiliaries.
- Read `tmp/manifest.json`: it records `tmp/` files as regeneration outputs and identifies corresponding paper-stable outputs.
- Checked tracked-text references for `tmp/` and `scripts/profile_results.prof`; no references were found.

This is a conservative first pruning manifest, not a proven complete allowlist for deleting every non-paper file. A complete allowlist requires tracing the invoked paper-runner and plotting scripts through imports, configs, cached inputs, and tables, then building the manuscript and checking the resulting figures/tables against the committed versions.
