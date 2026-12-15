"""Bidirectional synchronization between ``paper/`` and a separate Overleaf git repo.

Usage examples (from repository root):
    python -m scripts.sync_overleaf status
    python -m scripts.sync_overleaf pull --merge
    python -m scripts.sync_overleaf push --dry-run
    python -m scripts.sync_overleaf push --prune
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "overleaf_sync.yml"

TEXT_EXTENSIONS = {
    ".tex",
    ".bib",
    ".bst",
    ".cls",
    ".sty",
    ".txt",
    ".md",
    ".yml",
    ".yaml",
    ".cfg",
    ".def",
}
GRAPHIC_FALLBACK_EXTENSIONS = (".pdf", ".png", ".jpg", ".jpeg", ".eps")

_IF_START_RE = re.compile(
    r"\\if(?:false|true|x|num|dim|odd|vmode|hmode|mmode|inner|cat|void|hbox|vbox|eof|case|defined|csname|etex)\b"
)
_IF_OR_FI_RE = re.compile(
    r"(\\iffalse\b|\\fi\b|\\if(?:true|x|num|dim|odd|vmode|hmode|mmode|inner|cat|void|hbox|vbox|eof|case|defined|csname|etex)\b)"
)
_INCLUDEGRAPHICS_RE = re.compile(r"\\includegraphics(?:\s*\[[^\]]*\])?\s*\{([^}]+)\}")
_INPUT_RE = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")
_BIBLIOGRAPHY_RE = re.compile(r"\\bibliography\s*\{([^}]+)\}")
_ADDBIBRESOURCE_RE = re.compile(r"\\addbibresource(?:\s*\[[^\]]*\])?\s*\{([^}]+)\}")


class SyncError(RuntimeError):
    """Raised when a safety guardrail or validation check blocks synchronization."""


@dataclasses.dataclass(frozen=True)
class SyncConfig:
    """Validated configuration loaded from ``configs/overleaf_sync.yml``."""

    repo_root: Path
    overleaf_repo: Path
    overleaf_branch: str
    paper_dir: Path
    entrypoints: tuple[str, ...]
    extra_text_files: tuple[str, ...]
    overleaf_only_protected: tuple[str, ...]
    managed_dirs: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class OverleafGitStatus:
    """Git working-tree and remote tracking status of the Overleaf repository."""

    branch: str
    head: str | None
    dirty_lines: tuple[str, ...]
    has_origin: bool
    ahead: int
    behind: int


def _normalize_relpath(raw: str) -> str:
    """Normalize a relative POSIX path and reject traversal outside the root."""
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned:
        raise SyncError("Empty relative path in configuration or LaTeX reference.")
    path = Path(cleaned)
    if path.is_absolute() or ".." in path.parts:
        raise SyncError(f"Path must stay within directory root, got: {raw!r}")
    return path.as_posix()


def load_config(config_path: Path, repo_root: Path | None = None) -> SyncConfig:
    """Load and validate an Overleaf sync YAML configuration file."""
    cfg_path = config_path.resolve()
    if not cfg_path.is_file():
        raise SyncError(f"Sync config not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SyncError(f"Sync config must be a YAML mapping: {cfg_path}")

    root = (repo_root or REPO_ROOT).resolve()

    def _req_str(key: str) -> str:
        val = raw.get(key)
        if not isinstance(val, str) or not val.strip():
            raise SyncError(f"Missing or invalid string key {key!r} in {cfg_path}")
        return val.strip()

    def _req_str_list(key: str, *, allow_empty: bool = False) -> tuple[str, ...]:
        val = raw.get(key)
        if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
            raise SyncError(f"Missing or invalid string list key {key!r} in {cfg_path}")
        if not allow_empty and not val:
            raise SyncError(f"Config list key {key!r} must not be empty in {cfg_path}")
        return tuple(_normalize_relpath(x) for x in val)

    overleaf_raw = Path(_req_str("overleaf_repo"))
    overleaf_repo = overleaf_raw if overleaf_raw.is_absolute() else (root / overleaf_raw).resolve()
    paper_raw = Path(_req_str("paper_dir"))
    paper_dir = paper_raw if paper_raw.is_absolute() else (root / paper_raw).resolve()

    return SyncConfig(
        repo_root=root,
        overleaf_repo=overleaf_repo,
        overleaf_branch=_req_str("overleaf_branch"),
        paper_dir=paper_dir,
        entrypoints=_req_str_list("entrypoints"),
        extra_text_files=_req_str_list("extra_text_files", allow_empty=True),
        overleaf_only_protected=_req_str_list("overleaf_only_protected", allow_empty=True),
        managed_dirs=_req_str_list("managed_dirs", allow_empty=True),
    )


def strip_latex_comments_and_inactive(text: str) -> str:
    """Remove LaTeX ``%`` comments, ``\\iffalse ... \\fi`` blocks, and trailing text after ``\\end{document}``."""
    stripped_lines: list[str] = []
    for line in text.splitlines():
        out: list[str] = []
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch == "%":
                # Count consecutive preceding backslashes: even -> real comment.
                bs = 0
                j = i - 1
                while j >= 0 and line[j] == "\\":
                    bs += 1
                    j -= 1
                if bs % 2 == 0:
                    break
            out.append(ch)
            i += 1
        stripped_lines.append("".join(out))
    no_comments = "\n".join(stripped_lines)

    end_doc = re.search(r"\\end\{document\}", no_comments)
    if end_doc is not None:
        no_comments = no_comments[: end_doc.start()]

    # Remove \iffalse ... \fi blocks while tracking nested \if... conditionals.
    result: list[str] = []
    pos = 0
    skip_depth = 0
    for match in _IF_OR_FI_RE.finditer(no_comments):
        token = match.group(1)
        if skip_depth == 0:
            if token == r"\iffalse":
                result.append(no_comments[pos : match.start()])
                skip_depth = 1
                pos = match.end()
        else:
            if token == r"\fi":
                skip_depth -= 1
                if skip_depth == 0:
                    pos = match.end()
            elif token == r"\iffalse" or _IF_START_RE.fullmatch(token):
                skip_depth += 1
    if skip_depth == 0:
        result.append(no_comments[pos:])
    return "".join(result)


def _resolve_tex_reference(base_dir: Path, target: str, *, suffixes: tuple[str, ...]) -> str:
    """Resolve a LaTeX asset path inside ``base_dir`` using optional fallback suffixes."""
    rel = _normalize_relpath(target)
    candidate = base_dir / rel
    if candidate.is_file():
        return rel
    if not candidate.suffix:
        for ext in suffixes:
            with_ext = base_dir / f"{rel}{ext}"
            if with_ext.is_file():
                return f"{rel}{ext}"
    raise FileNotFoundError(f"Referenced LaTeX asset not found under {base_dir}: {rel}")


def discover_active_manifest(
    base_dir: Path,
    entrypoints: Iterable[str],
    extra_text_files: Iterable[str] = (),
    *,
    strict: bool = True,
) -> tuple[str, ...]:
    """Return sorted relative POSIX paths for entrypoints, extras, and all active LaTeX dependencies.

    Parameters
    ----------
    base_dir:
        Directory corresponding to LaTeX compilation root (e.g., ``paper/`` or Overleaf root).
    entrypoints:
        Primary ``.tex`` files to parse recursively.
    extra_text_files:
        Additional files always included (e.g., ``bibliography.bib``).
    strict:
        If True, raise ``FileNotFoundError`` when any referenced asset is missing.
        If False, omit missing files instead of raising (useful for inspecting stale trees).
    """
    discovered: set[str] = set()
    parsed_tex: set[str] = set()
    queue: list[str] = []

    for extra in extra_text_files:
        rel = _normalize_relpath(extra)
        if (base_dir / rel).is_file():
            discovered.add(rel)
        elif strict:
            raise FileNotFoundError(f"Configured extra file not found under {base_dir}: {rel}")

    for ep in entrypoints:
        rel = _normalize_relpath(ep)
        if (base_dir / rel).is_file():
            discovered.add(rel)
            queue.append(rel)
        elif strict:
            raise FileNotFoundError(f"Configured entrypoint not found under {base_dir}: {rel}")

    while queue:
        tex_rel = queue.pop(0)
        if tex_rel in parsed_tex:
            continue
        parsed_tex.add(tex_rel)
        content = (base_dir / tex_rel).read_text(encoding="utf-8", errors="replace")
        active = strip_latex_comments_and_inactive(content)

        for target in _INCLUDEGRAPHICS_RE.findall(active):
            try:
                resolved = _resolve_tex_reference(
                    base_dir, target, suffixes=GRAPHIC_FALLBACK_EXTENSIONS
                )
                discovered.add(resolved)
            except FileNotFoundError:
                if strict:
                    raise FileNotFoundError(
                        f"Missing figure referenced by {tex_rel}: {target!r} (under {base_dir})"
                    )

        for target in _INPUT_RE.findall(active):
            try:
                resolved = _resolve_tex_reference(base_dir, target, suffixes=(".tex",))
                discovered.add(resolved)
                if resolved.endswith(".tex") and resolved not in parsed_tex:
                    queue.append(resolved)
            except FileNotFoundError:
                if strict:
                    raise FileNotFoundError(
                        f"Missing \\input/\\include file referenced by {tex_rel}: "
                        f"{target!r} (under {base_dir})"
                    )

        for bib_list in _BIBLIOGRAPHY_RE.findall(active):
            for entry in bib_list.split(","):
                entry = entry.strip()
                if not entry:
                    continue
                try:
                    resolved = _resolve_tex_reference(base_dir, entry, suffixes=(".bib",))
                    discovered.add(resolved)
                except FileNotFoundError:
                    if strict:
                        raise FileNotFoundError(
                            f"Missing bibliography referenced by {tex_rel}: "
                            f"{entry!r} (under {base_dir})"
                        )

        for bib_file in _ADDBIBRESOURCE_RE.findall(active):
            try:
                resolved = _resolve_tex_reference(base_dir, bib_file, suffixes=(".bib",))
                discovered.add(resolved)
            except FileNotFoundError:
                if strict:
                    raise FileNotFoundError(
                        f"Missing \\addbibresource file referenced by {tex_rel}: "
                        f"{bib_file!r} (under {base_dir})"
                    )

    return tuple(sorted(discovered))


def is_text_relpath(rel: str) -> bool:
    """Return True if ``rel`` should be treated as a mergeable text file."""
    return Path(rel).suffix.lower() in TEXT_EXTENSIONS


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_git(repo: Path, args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        capture_output=True,
        check=check,
    )


def default_state_dir(repo_root: Path) -> Path:
    """Locate local sync state directory inside ``<repo_root>/.git/overleaf_sync_state``."""
    proc = _run_git(repo_root, ["rev-parse", "--git-dir"], check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        git_dir = Path(proc.stdout.strip())
        if not git_dir.is_absolute():
            git_dir = (repo_root / git_dir).resolve()
        return git_dir / "overleaf_sync_state"
    return repo_root / ".git" / "overleaf_sync_state"


def load_sync_state(state_dir: Path) -> dict:
    """Load persisted sync state (hashes and last Overleaf HEAD), or empty state."""
    state_file = state_dir / "state.json"
    if not state_file.is_file():
        return {"last_overleaf_head": None, "files": {}}
    return json.loads(state_file.read_text(encoding="utf-8"))


def save_sync_state(
    state_dir: Path,
    synced_root: Path,
    relpaths: Iterable[str],
    overleaf_head: str | None,
) -> None:
    """Persist SHA-256 hashes and text baselines after a clean synchronization."""
    base_dir = state_dir / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    existing = load_sync_state(state_dir)
    files_meta: dict[str, dict[str, str]] = dict(existing.get("files", {}))

    for rel in sorted(set(relpaths)):
        src = synced_root / rel
        if not src.is_file():
            files_meta.pop(rel, None)
            continue
        kind = "text" if is_text_relpath(rel) else "binary"
        files_meta[rel] = {"sha256": sha256_file(src), "kind": kind}
        if kind == "text":
            dst = base_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    payload = {
        "last_overleaf_head": overleaf_head,
        "files": dict(sorted(files_meta.items())),
    }
    (state_dir / "state.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def inspect_overleaf_git(
    overleaf_repo: Path,
    branch: str,
    *,
    do_fetch: bool = True,
) -> OverleafGitStatus:
    """Inspect branch, cleanliness, and ahead/behind state of the Overleaf repository."""
    if not overleaf_repo.is_dir():
        raise SyncError(f"Overleaf repo directory does not exist: {overleaf_repo}")
    probe = _run_git(overleaf_repo, ["rev-parse", "--is-inside-work-tree"], check=False)
    if probe.returncode != 0 or probe.stdout.strip() != "true":
        raise SyncError(f"Directory is not a git repository: {overleaf_repo}")

    branch_proc = _run_git(overleaf_repo, ["rev-parse", "--abbrev-ref", "HEAD"], check=False)
    current_branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else "UNKNOWN"

    head_proc = _run_git(overleaf_repo, ["rev-parse", "HEAD"], check=False)
    head = head_proc.stdout.strip() if head_proc.returncode == 0 else None

    remotes_proc = _run_git(overleaf_repo, ["remote"], check=False)
    has_origin = "origin" in remotes_proc.stdout.split()

    if do_fetch and has_origin:
        fetch_proc = _run_git(overleaf_repo, ["fetch", "origin"], check=False)
        if fetch_proc.returncode != 0:
            raise SyncError(
                f"git fetch failed in {overleaf_repo}:\n{fetch_proc.stderr.strip()}"
            )

    status_proc = _run_git(overleaf_repo, ["status", "--porcelain"], check=True)
    dirty_lines = tuple(line for line in status_proc.stdout.splitlines() if line.strip())

    ahead, behind = 0, 0
    if has_origin and head is not None:
        tracking = f"origin/{branch}"
        verify = _run_git(overleaf_repo, ["rev-parse", "--verify", tracking], check=False)
        if verify.returncode == 0:
            counts = _run_git(
                overleaf_repo,
                ["rev-list", "--left-right", "--count", f"HEAD...{tracking}"],
                check=True,
            ).stdout.strip().split()
            if len(counts) == 2:
                ahead, behind = int(counts[0]), int(counts[1])

    return OverleafGitStatus(
        branch=current_branch,
        head=head,
        dirty_lines=dirty_lines,
        has_origin=has_origin,
        ahead=ahead,
        behind=behind,
    )


def list_overleaf_files(overleaf_repo: Path) -> tuple[str, ...]:
    """Return sorted relative POSIX paths of all non-git files in ``overleaf_repo``."""
    files: list[str] = []
    for path in overleaf_repo.rglob("*"):
        if ".git" in path.relative_to(overleaf_repo).parts:
            continue
        if path.is_file():
            files.append(path.relative_to(overleaf_repo).as_posix())
    return tuple(sorted(files))


def find_stale_overleaf_files(
    overleaf_repo: Path,
    active_manifest: Iterable[str],
    protected: Iterable[str],
    managed_dirs: Iterable[str],
) -> tuple[str, ...]:
    """Identify obsolete files in ``overleaf_repo`` eligible for ``--prune``.

    Checks root-level files (excluding ``.gitignore`` and protected files) plus
    all files under ``managed_dirs``.
    """
    active_set = set(active_manifest)
    protected_set = set(protected) | {".gitignore", ".gitattributes"}
    managed_prefixes = tuple(f"{d.rstrip('/')}/" for d in managed_dirs)
    stale: list[str] = []
    for rel in list_overleaf_files(overleaf_repo):
        if rel in active_set or rel in protected_set:
            continue
        is_root_file = "/" not in rel
        is_managed_subdir = any(rel.startswith(prefix) for prefix in managed_prefixes)
        if is_root_file or is_managed_subdir:
            stale.append(rel)
    return tuple(sorted(stale))


def _remove_empty_dirs(root: Path, subdirs: Iterable[str]) -> list[str]:
    removed: list[str] = []
    for sub in subdirs:
        base = root / sub
        if not base.is_dir():
            continue
        for candidate in sorted(base.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if candidate.is_dir() and not any(candidate.iterdir()):
                candidate.rmdir()
                removed.append(candidate.relative_to(root).as_posix())
    return removed


def _classify_pair(
    local_file: Path,
    overleaf_file: Path,
    base_hash: str | None,
) -> str:
    """Classify sync relationship between local and Overleaf copies of one file."""
    loc_exists = local_file.is_file()
    ol_exists = overleaf_file.is_file()
    if loc_exists and not ol_exists:
        return "missing-on-overleaf"
    if ol_exists and not loc_exists:
        return "missing-locally"
    if not loc_exists and not ol_exists:
        return "missing-both"
    loc_h = sha256_file(local_file)
    ol_h = sha256_file(overleaf_file)
    if loc_h == ol_h:
        return "synced"
    if base_hash is None:
        return "differ-no-baseline"
    if loc_h == base_hash and ol_h != base_hash:
        return "overleaf-modified"
    if ol_h == base_hash and loc_h != base_hash:
        return "local-modified"
    return "both-modified"


def cmd_status(cfg: SyncConfig, state_dir: Path, *, do_fetch: bool) -> int:
    """Inspect and print synchronization status between local ``paper/`` and Overleaf."""
    git_st = inspect_overleaf_git(cfg.overleaf_repo, cfg.overleaf_branch, do_fetch=do_fetch)
    state = load_sync_state(state_dir)
    manifest = discover_active_manifest(cfg.paper_dir, cfg.entrypoints, cfg.extra_text_files, strict=True)
    stale = find_stale_overleaf_files(
        cfg.overleaf_repo, manifest, cfg.overleaf_only_protected, cfg.managed_dirs
    )

    print(f"Paper dir:     {cfg.paper_dir}")
    print(f"Overleaf repo: {cfg.overleaf_repo} (branch={git_st.branch}, head={(git_st.head or 'none')[:8]})")
    if git_st.has_origin:
        print(f"Overleaf git:  ahead={git_st.ahead}, behind={git_st.behind}, dirty={len(git_st.dirty_lines)}")
    else:
        print(f"Overleaf git:  no origin remote, dirty={len(git_st.dirty_lines)}")
    print(f"Sync baseline: {'present' if state.get('files') else 'none (not yet initialized)'}")
    print(f"\nActive manifest ({len(manifest)} files):")

    files_meta = state.get("files", {})
    counts: dict[str, int] = {}
    for rel in manifest:
        base_hash = files_meta.get(rel, {}).get("sha256")
        status = _classify_pair(cfg.paper_dir / rel, cfg.overleaf_repo / rel, base_hash)
        counts[status] = counts.get(status, 0) + 1
        marker = "==" if status == "synced" else "!!"
        print(f"  [{marker}] {status:20s}  {rel}")

    if stale:
        print(f"\nStale files on Overleaf ({len(stale)} eligible for push --prune):")
        for rel in stale:
            print(f"  [stale] {rel}")

    protected_present = [r for r in cfg.overleaf_only_protected if (cfg.overleaf_repo / r).is_file()]
    if protected_present:
        print(f"\nProtected Overleaf-only files (never touched): {', '.join(protected_present)}")

    if git_st.behind > 0:
        print(
            f"\nWARNING: Overleaf remote is ahead by {git_st.behind} commit(s). "
            "Run `pull` before pushing."
        )
    return 0


def cmd_push(
    cfg: SyncConfig,
    state_dir: Path,
    *,
    dry_run: bool,
    prune: bool,
    do_fetch: bool,
    force: bool,
    commit_message: str | None,
    push_remote: bool,
) -> int:
    """Copy active manuscript files from ``paper/`` to the Overleaf repository."""
    if push_remote and not commit_message:
        raise SyncError("--push-remote requires --commit MESSAGE.")

    manifest = discover_active_manifest(cfg.paper_dir, cfg.entrypoints, cfg.extra_text_files, strict=True)
    git_st = inspect_overleaf_git(cfg.overleaf_repo, cfg.overleaf_branch, do_fetch=do_fetch)

    if git_st.branch != cfg.overleaf_branch and not force:
        raise SyncError(
            f"Overleaf repo is on branch {git_st.branch!r}, expected {cfg.overleaf_branch!r}. "
            "Switch branch or pass --force."
        )
    if git_st.behind > 0 and not force:
        raise SyncError(
            f"Overleaf remote has {git_st.behind} unpulled commit(s). "
            "Run `python -m scripts.sync_overleaf pull` first to avoid overwriting coauthor edits."
        )
    if git_st.dirty_lines and not force:
        raise SyncError(
            f"Overleaf working tree has {len(git_st.dirty_lines)} uncommitted change(s). "
            "Commit/review them in Overleaf repo first, or pass --force."
        )

    state = load_sync_state(state_dir)
    files_meta = state.get("files", {})
    blocked: list[str] = []
    to_copy: list[str] = []

    for rel in manifest:
        base_hash = files_meta.get(rel, {}).get("sha256")
        status = _classify_pair(cfg.paper_dir / rel, cfg.overleaf_repo / rel, base_hash)
        if status in {"overleaf-modified", "both-modified", "differ-no-baseline"} and not force:
            blocked.append(f"{rel} ({status})")
        elif status != "synced":
            to_copy.append(rel)

    if blocked:
        details = "\n  - ".join(blocked)
        raise SyncError(
            "Refusing to overwrite Overleaf changes without --force:\n"
            f"  - {details}\n"
            "Run `pull` first (or pass --force for an explicit initial overwrite)."
        )

    stale = (
        find_stale_overleaf_files(
            cfg.overleaf_repo, manifest, cfg.overleaf_only_protected, cfg.managed_dirs
        )
        if prune
        else ()
    )

    prefix = "[DRY-RUN] " if dry_run else ""
    for rel in to_copy:
        src = cfg.paper_dir / rel
        dst = cfg.overleaf_repo / rel
        action = "UPDATE" if dst.is_file() else "ADD"
        print(f"{prefix}{action:6s}  {rel}")
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    for rel in stale:
        print(f"{prefix}PRUNE   {rel}")
        if not dry_run:
            (cfg.overleaf_repo / rel).unlink()

    if prune and not dry_run:
        removed_dirs = _remove_empty_dirs(cfg.overleaf_repo, cfg.managed_dirs)
        for d in removed_dirs:
            print(f"RMDIR   {d}")

    if not to_copy and not stale:
        print(f"{prefix}Already up to date ({len(manifest)} manifest files synced).")

    if dry_run:
        return 0

    if commit_message:
        _run_git(cfg.overleaf_repo, ["add", "-A"], check=True)
        diff_cached = _run_git(cfg.overleaf_repo, ["diff", "--cached", "--quiet"], check=False)
        if diff_cached.returncode != 0:
            _run_git(cfg.overleaf_repo, ["commit", "-m", commit_message], check=True)
            print(f"Committed changes in {cfg.overleaf_repo}.")
        else:
            print("Nothing new to commit in Overleaf repo.")
        if push_remote:
            _run_git(cfg.overleaf_repo, ["push", "origin", cfg.overleaf_branch], check=True)
            print(f"Pushed {cfg.overleaf_branch} to Overleaf origin.")

    new_head_proc = _run_git(cfg.overleaf_repo, ["rev-parse", "HEAD"], check=False)
    new_head = new_head_proc.stdout.strip() if new_head_proc.returncode == 0 else None
    save_sync_state(state_dir, cfg.paper_dir, manifest, new_head)
    print(f"Synced {len(manifest)} manifest files ({len(to_copy)} copied, {len(stale)} pruned).")
    return 0


def _three_way_merge_text(local_file: Path, base_file: Path, overleaf_file: Path) -> tuple[str, bool]:
    """Run ``git merge-file`` without mutating inputs; returns ``(merged_text, has_conflicts)``."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_local = Path(tmp) / "local"
        shutil.copy2(local_file, tmp_local)
        proc = subprocess.run(
            [
                "git",
                "merge-file",
                "-L",
                "local (paper/)",
                "-L",
                "last-sync-base",
                "-L",
                "overleaf",
                str(tmp_local),
                str(base_file),
                str(overleaf_file),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode < 0:
            raise SyncError(f"git merge-file failed: {proc.stderr.strip()}")
        merged = tmp_local.read_text(encoding="utf-8", errors="replace")
        return merged, proc.returncode > 0


def cmd_pull(
    cfg: SyncConfig,
    state_dir: Path,
    *,
    dry_run: bool,
    merge: bool,
    pull_remote: bool,
    force: bool,
) -> int:
    """Pull coauthor edits from the Overleaf repository back into ``paper/``."""
    git_st = inspect_overleaf_git(cfg.overleaf_repo, cfg.overleaf_branch, do_fetch=False)

    if pull_remote and git_st.has_origin:
        if git_st.dirty_lines:
            raise SyncError(
                f"Cannot git pull in {cfg.overleaf_repo}: working tree has uncommitted changes."
            )
        if git_st.branch != cfg.overleaf_branch:
            raise SyncError(
                f"Overleaf repo is on branch {git_st.branch!r}, expected {cfg.overleaf_branch!r}."
            )
        if not dry_run:
            pull_proc = _run_git(
                cfg.overleaf_repo, ["pull", "--ff-only", "origin", cfg.overleaf_branch], check=False
            )
            if pull_proc.returncode != 0:
                raise SyncError(
                    f"git pull --ff-only failed in {cfg.overleaf_repo}:\n{pull_proc.stderr.strip()}"
                )
            if pull_proc.stdout.strip():
                print(f"[overleaf git pull] {pull_proc.stdout.strip()}")

    ol_manifest = discover_active_manifest(
        cfg.overleaf_repo, cfg.entrypoints, cfg.extra_text_files, strict=False
    )
    state = load_sync_state(state_dir)
    files_meta = state.get("files", {})
    base_dir = state_dir / "base"

    prefix = "[DRY-RUN] " if dry_run else ""
    copied: list[str] = []
    merged_clean: list[str] = []
    merged_conflicts: list[str] = []
    blocked: list[str] = []
    synced_ok: list[str] = []

    for rel in ol_manifest:
        loc_file = cfg.paper_dir / rel
        ol_file = cfg.overleaf_repo / rel
        base_hash = files_meta.get(rel, {}).get("sha256")
        status = _classify_pair(loc_file, ol_file, base_hash)

        if status == "synced":
            synced_ok.append(rel)
            continue
        if status == "local-modified":
            print(f"{prefix}KEEP    {rel} (modified locally only; not overwritten)")
            continue
        if status in {"missing-locally", "overleaf-modified"} or force:
            print(f"{prefix}PULL    {rel} ({status})")
            if not dry_run:
                loc_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ol_file, loc_file)
            copied.append(rel)
            synced_ok.append(rel)
            continue

        # status is both-modified or differ-no-baseline
        base_file = base_dir / rel
        if merge and is_text_relpath(rel) and base_file.is_file():
            merged_text, has_conflicts = _three_way_merge_text(loc_file, base_file, ol_file)
            if has_conflicts:
                print(f"{prefix}CONFLICT {rel} (3-way merge markers written)")
                if not dry_run:
                    loc_file.write_text(merged_text, encoding="utf-8")
                merged_conflicts.append(rel)
            else:
                print(f"{prefix}MERGE   {rel} (clean 3-way merge)")
                if not dry_run:
                    loc_file.write_text(merged_text, encoding="utf-8")
                merged_clean.append(rel)
                synced_ok.append(rel)
        else:
            blocked.append(f"{rel} ({status})")

    # Report any unknown extra files added on Overleaf so coauthor additions aren't missed.
    known = set(ol_manifest) | set(cfg.overleaf_only_protected) | {".gitignore", ".gitattributes"}
    extras = [r for r in list_overleaf_files(cfg.overleaf_repo) if r not in known]
    if extras:
        print("\nNotice: extra file(s) present on Overleaf outside active manifest:")
        for rel in extras:
            print(f"  [extra] {rel}")

    if blocked:
        details = "\n  - ".join(blocked)
        raise SyncError(
            "Conflicting local and Overleaf edits detected:\n"
            f"  - {details}\n"
            "Re-run with --merge (3-way text merge) or --force (overwrite local with Overleaf)."
        )

    if not dry_run and synced_ok:
        new_head_proc = _run_git(cfg.overleaf_repo, ["rev-parse", "HEAD"], check=False)
        new_head = new_head_proc.stdout.strip() if new_head_proc.returncode == 0 else None
        save_sync_state(state_dir, cfg.overleaf_repo, synced_ok, new_head)

    if merged_conflicts:
        print(
            "\nResolve the conflict markers in the file(s) above, then run `push` "
            "to send the resolved version back to Overleaf."
        )
        return 2

    if not copied and not merged_clean:
        print(f"{prefix}No incoming Overleaf changes to pull.")
    else:
        print(
            f"{prefix}Pull summary: {len(copied)} copied, {len(merged_clean)} auto-merged."
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bidirectional sync between ABM_Uni_v3/paper/ and a separate Overleaf repo."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to YAML sync config (default: {DEFAULT_CONFIG_PATH.relative_to(REPO_ROOT)})",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Optional override for sync baseline state directory (defaults to .git/overleaf_sync_state).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show sync status and active manifest diff.")
    p_status.add_argument(
        "--no-fetch",
        action="store_true",
        help="Skip `git fetch origin` in the Overleaf repository.",
    )

    p_push = sub.add_parser("push", help="Copy active manuscript files from paper/ to Overleaf.")
    p_push.add_argument("--dry-run", action="store_true", help="Preview actions without modifying files.")
    p_push.add_argument(
        "--prune",
        action="store_true",
        help="Remove obsolete root/managed files on Overleaf (keeps protected files).",
    )
    p_push.add_argument(
        "--no-fetch",
        action="store_true",
        help="Skip `git fetch origin` check before pushing.",
    )
    p_push.add_argument(
        "--force",
        action="store_true",
        help="Override safety guardrails (use intentionally for initial migration or conflict override).",
    )
    p_push.add_argument(
        "--commit",
        metavar="MESSAGE",
        default=None,
        help="Optionally create a git commit in the Overleaf repo after copying.",
    )
    p_push.add_argument(
        "--push-remote",
        action="store_true",
        help="Optionally push the commit to Overleaf origin (requires --commit).",
    )

    p_pull = sub.add_parser("pull", help="Pull coauthor edits from Overleaf back into paper/.")
    p_pull.add_argument("--dry-run", action="store_true", help="Preview actions without modifying files.")
    p_pull.add_argument(
        "--merge",
        action="store_true",
        help="Attempt a 3-way merge (`git merge-file`) if both local and Overleaf edited a text file.",
    )
    p_pull.add_argument(
        "--no-pull-remote",
        action="store_true",
        help="Skip `git pull --ff-only` in the Overleaf repo before copying.",
    )
    p_pull.add_argument(
        "--force",
        action="store_true",
        help="Overwrite local files with Overleaf copies even when both changed.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        state_dir = args.state_dir.resolve() if args.state_dir else default_state_dir(cfg.repo_root)
        if args.command == "status":
            return cmd_status(cfg, state_dir, do_fetch=not args.no_fetch)
        if args.command == "push":
            return cmd_push(
                cfg,
                state_dir,
                dry_run=args.dry_run,
                prune=args.prune,
                do_fetch=not args.no_fetch,
                force=args.force,
                commit_message=args.commit,
                push_remote=args.push_remote,
            )
        if args.command == "pull":
            return cmd_pull(
                cfg,
                state_dir,
                dry_run=args.dry_run,
                merge=args.merge,
                pull_remote=not args.no_pull_remote,
                force=args.force,
            )
        raise SyncError(f"Unknown command: {args.command}")
    except (SyncError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
