"""Tests for scripts/sync_overleaf.py and Overleaf manuscript asset integrity."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts import sync_overleaf as so

REPO_ROOT = Path(__file__).resolve().parents[1]


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path, *, branch: str = "main", bare: bool = False) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    if bare:
        _git(repo, "init", "--bare", "-b", branch)
        return
    _git(repo, "init", "-b", branch)
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")


def _make_fixture_env(tmp_path: Path) -> tuple[so.SyncConfig, Path, Path, Path]:
    """Create isolated local repo, Overleaf clone, Overleaf bare origin, and state dir."""
    origin_bare = tmp_path / "overleaf_origin.git"
    _init_git_repo(origin_bare, bare=True)

    overleaf = tmp_path / "overleaf_clone"
    _init_git_repo(overleaf)
    _git(overleaf, "remote", "add", "origin", str(origin_bare))
    (overleaf / "ABM_paper.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\nOld Overleaf text.\n\\end{document}\n",
        encoding="utf-8",
    )
    (overleaf / "cover_letter.tex").write_text("% Protected cover letter\n", encoding="utf-8")
    (overleaf / "ABM_JEDC.tex").write_text("% Stale old submission\n", encoding="utf-8")
    (overleaf / "images" / "old_dir").mkdir(parents=True)
    (overleaf / "images" / "old_dir" / "legacy.png").write_bytes(b"OLD_PNG")
    (overleaf / "images" / "tables").mkdir(parents=True)
    (overleaf / "images" / "tables" / "old_tab.tex").write_text("% old\n", encoding="utf-8")
    _git(overleaf, "add", "-A")
    _git(overleaf, "commit", "-m", "Initial Overleaf state")
    _git(overleaf, "push", "-u", "origin", "main")

    local_root = tmp_path / "local_repo"
    paper_dir = local_root / "paper"
    (paper_dir / "images").mkdir(parents=True)
    (paper_dir / "tables").mkdir(parents=True)
    (paper_dir / "ABM_paper.tex").write_text(
        "\n".join(
            [
                r"\documentclass{article}",
                r"\begin{document}",
                r"Section 1: Intro.",
                r"\includegraphics[width=\linewidth]{images/active_fig.pdf}",
                r"\input{tables/active_tab.tex}",
                r"% \includegraphics{images/commented_out.png}",
                r"\iffalse",
                r"\includegraphics{images/disabled_fig.png}",
                r"\iftrue",
                r"\input{tables/nested_disabled.tex}",
                r"\fi",
                r"\fi",
                r"Section 2: Body.",
                r"\bibliography{bibliography}",
                r"\end{document}",
                r"\includegraphics{images/after_end_doc.png}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (paper_dir / "response_to_reviewers.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\nResponse.\n\\end{document}\n",
        encoding="utf-8",
    )
    (paper_dir / "bibliography.bib").write_text("@article{k,title={T}}\n", encoding="utf-8")
    (paper_dir / "images" / "active_fig.pdf").write_bytes(b"%PDF-1.4 active")
    (paper_dir / "images" / "unused_local.png").write_bytes(b"UNUSED")
    (paper_dir / "tables" / "active_tab.tex").write_text("a & b \\\\\n", encoding="utf-8")
    (paper_dir / "tables" / "metrics.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (paper_dir / "AGENTS.md").write_text("# internal\n", encoding="utf-8")

    cfg = so.SyncConfig(
        repo_root=local_root,
        overleaf_repo=overleaf,
        overleaf_branch="main",
        paper_dir=paper_dir,
        entrypoints=("ABM_paper.tex", "response_to_reviewers.tex"),
        extra_text_files=("bibliography.bib",),
        overleaf_only_protected=("cover_letter.tex",),
        managed_dirs=("images", "tables"),
    )
    state_dir = tmp_path / "sync_state"
    return cfg, origin_bare, overleaf, state_dir


def test_discover_active_manifest_ignores_comments_iffalse_and_post_end_document(
    tmp_path: Path,
) -> None:
    cfg, _, _, _ = _make_fixture_env(tmp_path)
    manifest = so.discover_active_manifest(
        cfg.paper_dir, cfg.entrypoints, cfg.extra_text_files, strict=True
    )
    assert manifest == (
        "ABM_paper.tex",
        "bibliography.bib",
        "images/active_fig.pdf",
        "response_to_reviewers.tex",
        "tables/active_tab.tex",
    )


def test_discover_active_manifest_raises_on_missing_asset(tmp_path: Path) -> None:
    cfg, _, _, _ = _make_fixture_env(tmp_path)
    (cfg.paper_dir / "images" / "active_fig.pdf").unlink()
    with pytest.raises(FileNotFoundError, match="active_fig.pdf"):
        so.discover_active_manifest(
            cfg.paper_dir, cfg.entrypoints, cfg.extra_text_files, strict=True
        )


def test_push_blocks_without_force_on_initial_diff_and_dry_run_is_non_mutating(
    tmp_path: Path,
) -> None:
    cfg, _, overleaf, state_dir = _make_fixture_env(tmp_path)
    before_tex = (overleaf / "ABM_paper.tex").read_text(encoding="utf-8")

    with pytest.raises(so.SyncError, match="Refusing to overwrite Overleaf"):
        so.cmd_push(
            cfg,
            state_dir,
            dry_run=False,
            prune=True,
            do_fetch=True,
            force=False,
            commit_message=None,
            push_remote=False,
        )

    # Dry run with --force must not write any files or state.
    rc = so.cmd_push(
        cfg,
        state_dir,
        dry_run=True,
        prune=True,
        do_fetch=True,
        force=True,
        commit_message=None,
        push_remote=False,
    )
    assert rc == 0
    assert (overleaf / "ABM_paper.tex").read_text(encoding="utf-8") == before_tex
    assert (overleaf / "images" / "old_dir" / "legacy.png").is_file()
    assert not (state_dir / "state.json").exists()


def test_push_prune_copies_active_only_and_preserves_protected_cover_letter(
    tmp_path: Path,
) -> None:
    cfg, _, overleaf, state_dir = _make_fixture_env(tmp_path)
    rc = so.cmd_push(
        cfg,
        state_dir,
        dry_run=False,
        prune=True,
        do_fetch=True,
        force=True,
        commit_message="Initial synced manuscript",
        push_remote=True,
    )
    assert rc == 0

    # Active files synced; non-manuscript local files excluded.
    assert (overleaf / "ABM_paper.tex").read_text(encoding="utf-8") == (
        cfg.paper_dir / "ABM_paper.tex"
    ).read_text(encoding="utf-8")
    assert (overleaf / "response_to_reviewers.tex").is_file()
    assert (overleaf / "images" / "active_fig.pdf").read_bytes() == b"%PDF-1.4 active"
    assert (overleaf / "tables" / "active_tab.tex").is_file()
    assert not (overleaf / "tables" / "metrics.csv").exists()
    assert not (overleaf / "images" / "unused_local.png").exists()
    assert not (overleaf / "AGENTS.md").exists()

    # Stale Overleaf files & empty dirs pruned, while protected cover_letter.tex stays intact.
    assert not (overleaf / "ABM_JEDC.tex").exists()
    assert not (overleaf / "images" / "old_dir").exists()
    assert not (overleaf / "images" / "tables").exists()
    assert (overleaf / "cover_letter.tex").read_text(encoding="utf-8") == "% Protected cover letter\n"


def test_bidirectional_coauthor_guardrail_and_three_way_merge(tmp_path: Path) -> None:
    cfg, origin_bare, overleaf, state_dir = _make_fixture_env(tmp_path)
    # Initial baseline push + commit + push to origin.
    so.cmd_push(
        cfg,
        state_dir,
        dry_run=False,
        prune=True,
        do_fetch=True,
        force=True,
        commit_message="Baseline",
        push_remote=True,
    )

    # Simulate a coauthor editing Section 1 directly on Overleaf via a second clone.
    coauthor = tmp_path / "coauthor_clone"
    _git(tmp_path, "clone", str(origin_bare), str(coauthor))
    _git(coauthor, "config", "user.email", "coauthor@example.com")
    _git(coauthor, "config", "user.name", "Coauthor")
    co_tex = (coauthor / "ABM_paper.tex").read_text(encoding="utf-8")
    (coauthor / "ABM_paper.tex").write_text(
        co_tex.replace("Section 1: Intro.", "Section 1: Coauthor-revised Intro."),
        encoding="utf-8",
    )
    _git(coauthor, "commit", "-am", "Coauthor edit on Overleaf")
    _git(coauthor, "push", "origin", "main")

    # Simultaneously edit Section 2 locally.
    loc_tex = (cfg.paper_dir / "ABM_paper.tex").read_text(encoding="utf-8")
    (cfg.paper_dir / "ABM_paper.tex").write_text(
        loc_tex.replace("Section 2: Body.", "Section 2: Local-revised Body."),
        encoding="utf-8",
    )

    # Push MUST block because Overleaf remote has an unpulled coauthor commit.
    with pytest.raises(so.SyncError, match="unpulled commit"):
        so.cmd_push(
            cfg,
            state_dir,
            dry_run=False,
            prune=False,
            do_fetch=True,
            force=False,
            commit_message=None,
            push_remote=False,
        )

    # Pull without --merge MUST block because both sides modified ABM_paper.tex.
    with pytest.raises(so.SyncError, match="Conflicting local and Overleaf edits"):
        so.cmd_pull(
            cfg,
            state_dir,
            dry_run=False,
            merge=False,
            pull_remote=True,
            force=False,
        )

    # Pull WITH --merge auto-merges cleanly (non-overlapping sections).
    rc = so.cmd_pull(
        cfg,
        state_dir,
        dry_run=False,
        merge=True,
        pull_remote=False,
        force=False,
    )
    assert rc == 0
    merged = (cfg.paper_dir / "ABM_paper.tex").read_text(encoding="utf-8")
    assert "Section 1: Coauthor-revised Intro." in merged
    assert "Section 2: Local-revised Body." in merged
    assert "<<<<<<<" not in merged

    # Subsequent push succeeds cleanly without --force and delivers both edits to Overleaf.
    rc = so.cmd_push(
        cfg,
        state_dir,
        dry_run=False,
        prune=False,
        do_fetch=True,
        force=False,
        commit_message="Push merged edits",
        push_remote=True,
    )
    assert rc == 0
    assert (overleaf / "ABM_paper.tex").read_text(encoding="utf-8") == merged


def test_repo_overleaf_config_and_active_manifest_exist() -> None:
    cfg = so.load_config(REPO_ROOT / "configs" / "overleaf_sync.yml", repo_root=REPO_ROOT)
    manifest = so.discover_active_manifest(
        cfg.paper_dir, cfg.entrypoints, cfg.extra_text_files, strict=True
    )
    assert "ABM_paper.tex" in manifest
    assert "response_to_reviewers.tex" in manifest
    assert "bibliography.bib" in manifest
    assert sum(1 for m in manifest if m.startswith("images/")) == 11
    assert sum(1 for m in manifest if m.startswith("tables/") and m.endswith(".tex")) == 7
    assert not any(m.endswith(".csv") or m.endswith(".json") for m in manifest)


def test_response_to_reviewers_tex_preserves_all_reviewer_ids_and_ascii_safety() -> None:
    tex_path = REPO_ROOT / "paper" / "response_to_reviewers.tex"
    md_path = REPO_ROOT / "docs" / "jedc_response_to_reviewers.md"
    tex = tex_path.read_text(encoding="utf-8")
    md = md_path.read_text(encoding="utf-8")

    # pdflatex safety: zero raw non-ASCII bytes.
    assert all(ord(ch) <= 127 for ch in tex)
    # Every R1.1..R1.13 and R2.1..R2.15 heading present in both documents.
    for rid in [f"R1.{i}" for i in range(1, 14)] + [f"R2.{i}" for i in range(1, 16)]:
        assert f"### {rid} " in md
        assert f"\\subsection*{{{rid} " in tex
    # Key Feller N=10 headline figures preserved verbatim.
    for token in ("1.10", "4.52", "68.2", "98.34", "24.08", "28.25", "13.68"):
        assert token in tex
