#!/usr/bin/env python3
"""Skills Sync -- manifest-based seeding and updating of bundled skills. Copies repo skills/ into
~/.hermes/skills/, tracking each synced skill's origin hash in .bundled_manifest (v2 "name:hash"
lines; v1 plain names auto-migrate). NEW skills are copied and recorded; EXISTING skills update
only when bundled changed AND the user copy still matches the origin hash (else user-customized
-> SKIP); user-DELETED skills are not re-added; upstream-REMOVED ones leave the manifest once no active or
archived copy remains (the entry is that copy's only built-in provenance record)."""

import hashlib
import logging
import os
import shutil
import stat
import sys
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

# Force UTF-8 stdout/stderr: GBK-style Windows locales can't encode the glyphs
# printed here (✓ ↑ →), and install.ps1 parses this script's stdout as UTF-8.
for _stream in (sys.stdout, sys.stderr):
    _reconfigure = getattr(_stream, "reconfigure", None)
    if callable(_reconfigure):
        with suppress(ValueError, TypeError):
            _reconfigure(encoding="utf-8", errors="replace")
from hermes_constants import get_bundled_skills_dir, get_hermes_home, get_optional_skills_dir
from agent.skill_utils import ESSENTIAL_SKILLS, is_excluded_skill_path
from tools.skill_usage import read_skill_name
from tools.skills_sync_optional import (
    _backfill_optional_provenance, _ignore_runtime_cache, _is_runtime_cache, _read_hub_install_paths,
)
from utils import atomic_write_text

logger = logging.getLogger(__name__)

HERMES_HOME = get_hermes_home()
SKILLS_DIR = HERMES_HOME / "skills"
MANIFEST_FILE = SKILLS_DIR / ".bundled_manifest"

# Import-time snapshots backing the call-time accessors: long-lived multi-profile runtimes
# retarget HERMES_HOME after import, and frozen constants would resolve (and for
# reset_bundled_skill() DELETE) against the wrong profile. Accessors honor an explicitly
# patched module global and otherwise re-resolve on every call.
# Same bug class and same fix as skills_tool (f8723c478) and skill_manager_tool (c6a3d412d): long-lived
# multi-profile runtimes (Dashboard console, TUI/Desktop backend, cron, kanban workers) import this module
# once under the launch HERMES_HOME and later scope requests to a different profile via
# set_hermes_home_override(). See #65828.
_HERMES_HOME_AT_IMPORT = HERMES_HOME
_SKILLS_DIR_AT_IMPORT = SKILLS_DIR
_MANIFEST_FILE_AT_IMPORT = MANIFEST_FILE


def _live(configured, at_import: Path, fallback) -> Path:
    """The patched module global if it changed since import, else the live value."""
    return Path(configured) if Path(configured) != at_import else fallback()


def _hermes_home() -> Path:
    return _live(HERMES_HOME, _HERMES_HOME_AT_IMPORT, get_hermes_home)


def _skills_dir() -> Path:
    return _live(SKILLS_DIR, _SKILLS_DIR_AT_IMPORT, lambda: _hermes_home() / "skills")


def _manifest_file() -> Path:
    return _live(MANIFEST_FILE, _MANIFEST_FILE_AT_IMPORT, lambda: _skills_dir() / ".bundled_manifest")


# Written by `hermes profile create --no-skills` / installer `--no-skills`: sync seeds only
# essential skills. Mirrors hermes_cli.profiles.NO_BUNDLED_SKILLS_MARKER (no CLI import here).
NO_BUNDLED_SKILLS_MARKER = ".no-bundled-skills"


def _get_bundled_dir() -> Path:  # HERMES_BUNDLED_SKILLS env first, then repo-relative
    from hermes_cli._startup_fast import project_root_str
    return get_bundled_skills_dir(Path(project_root_str()) / "skills")


def _get_optional_dir() -> Path:
    from hermes_cli._startup_fast import project_root_str
    return get_optional_skills_dir(Path(project_root_str()) / "optional-skills")


def _rel_skills_posix(path: Path) -> str:
    return path.relative_to(_skills_dir()).as_posix()


def _iter_skill_mds(root: Path, sort: bool = False) -> Iterator[Path]:
    """Yield every non-excluded SKILL.md under ``root`` (nothing when it does not exist)."""
    found = root.rglob("SKILL.md") if root.exists() else iter(())
    for skill_md in sorted(found) if sort else found:
        if not is_excluded_skill_path(skill_md):
            yield skill_md


def _iter_active_skill_mds(sort: bool = False) -> Iterator[Path]:
    """Yield every non-excluded SKILL.md in the user's skills tree."""
    return _iter_skill_mds(_skills_dir(), sort)


def _build_external_skill_index() -> set[str]:
    """Names (directory and frontmatter) of every skill provided by external_dirs,
    so sync_skills never shadows an externally-delegated skill."""
    from agent.skill_utils import get_external_skills_dirs, _external_dirs_cache_clear
    _external_dirs_cache_clear()  # so a config edit (or a test patch) is seen
    external_names: set[str] = set()
    for ext_dir in get_external_skills_dirs():
        for skill_md in _iter_skill_mds(ext_dir):
            external_names.update({skill_md.parent.name, read_skill_name(skill_md, "")})
    external_names.discard("")
    return external_names


def _read_manifest() -> dict[str, str]:
    """``{skill_name: origin_hash}``; v1 plain-name lines get an empty hash (migrates next sync)."""
    try:
        result = {}
        for line in _manifest_file().read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            if ":" in line:
                # v2 format: name:hash
                name, _, hash_val = line.partition(":")
                result[name.strip()] = hash_val.strip()
            else:
                # v1 format: plain name — empty hash triggers migration
                result[line] = ""
        return result
    except OSError:
        return {}


def _read_suppressed_names() -> set:
    """Built-in skills the curator pruned — must NOT be re-seeded on sync.

    Delegates to ``tools.skill_usage`` (single source of truth) and falls back
    to reading ``~/.hermes/skills/.curator_suppressed`` directly if that import
    is unavailable in a packaged/update context.
    """
    try:
        from tools.skill_usage import read_suppressed_names

        return read_suppressed_names()
    except Exception:
        path = _skills_dir() / ".curator_suppressed"
        if not path.exists():
            return set()
        names = set()
        try:
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    names.add(line)
        except OSError:
            pass
        return names


def _write_manifest(entries: dict[str, str]):
    """Atomic v2 write, preserving an existing file's mode/owner (not mkstemp's 0600)."""
    from hermes_constants import mkdir_under_hermes_home
    mkdir_under_hermes_home(_manifest_file().parent)
    try:
        data = "".join(f"{n}:{h}\n" for n, h in sorted(entries.items()))
        atomic_write_text(_manifest_file(), data, tmp_prefix=".bundled_manifest_", preserve_mode=True)
    except Exception as e:
        logger.debug("Failed to write skills manifest %s: %s", _manifest_file(), e, exc_info=True)


def _discover_bundled_skills(bundled_dir: Path) -> list[tuple[str, Path]]:
    """``(skill_name, skill_dir)`` per SKILL.md under the bundled dir. Exclusions are evaluated
    relative to the bundled tree: the install prefix itself may contain ``venv``/``site-packages``
    (which once made wheel installs discover zero skills)."""
    if not bundled_dir.exists():
        return []
    return [
        (read_skill_name(md, md.parent.name), md.parent)
        for md in bundled_dir.rglob("SKILL.md")
        if not is_excluded_skill_path(md.relative_to(bundled_dir), root=bundled_dir)]


def _compute_relative_dest(skill_dir: Path, bundled_dir: Path) -> Path:
    """Destination preserving category structure (bundled/mlops/axolotl -> skills/mlops/axolotl)."""
    return _skills_dir() / skill_dir.relative_to(bundled_dir)


def dir_hash(directory: Path, *, include_runtime_cache: bool = False) -> str:
    """MD5 of package paths/content, excluding generated runtime state.

    The legacy option is only for proving an exact pre-filter origin match.
    Keep the original path encoding so clean existing manifests remain valid.
    """
    hasher = hashlib.md5(usedforsecurity=False)
    with suppress(OSError):
        for fpath in sorted(directory.rglob("*")):
            if (include_runtime_cache or not _is_runtime_cache(fpath, directory)) and fpath.is_file():
                hasher.update(str(fpath.relative_to(directory)).encode("utf-8"))
                hasher.update(fpath.read_bytes())
    return hasher.hexdigest()


def _matches_origin_hash(directory: Path, origin_hash: str, user_hash: Optional[str] = None) -> bool:
    """Prove unchanged package ownership against a clean OR exact legacy hash.

    Never re-baseline a differing package merely because it contains a cache:
    if legacy cached bytes changed/disappeared, the old origin cannot be proven.
    A genuinely edited package must remain protected in that case.
    """
    if not origin_hash:
        return False
    current = dir_hash(directory) if user_hash is None else user_hash
    return current == origin_hash or dir_hash(directory, include_runtime_cache=True) == origin_hash


def _move_dir(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dest))


def _copy_dir(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest, ignore=_ignore_runtime_cache)


def _recover_renamed_skill(st: "_SyncState", skill_name: str, dest: Path) -> Optional[str]:
    """Move a bundled skill's stale copy to its new canonical path after an upstream RENAME /
    RECATEGORIZATION (else it is misread as user-deleted and stranded forever). Only a copy
    byte-identical to the origin hash — proof *we* placed it — moves. Returns rel source path."""
    origin_hash = st.manifest.get(skill_name, "")
    if not origin_hash:
        return None
    if st.active_index is None:  # by frontmatter name
        st.active_index = {}
        for md in _iter_active_skill_mds():
            st.active_index.setdefault(read_skill_name(md, md.parent.name), []).append(md.parent)
        st.hub_paths = _read_hub_install_paths()
    for candidate in st.active_index.get(skill_name, []):
        if candidate == dest or not candidate.is_dir():
            continue
        try:
            rel = _rel_skills_posix(candidate)
        except ValueError:
            continue
        if rel in st.hub_paths:  # the hub owns its install paths
            continue
        if not _matches_origin_hash(candidate, origin_hash):  # moving a customized copy would edit user work
            st.say(
                f"  ⚠ {skill_name}: upstream moved this skill to {_rel_skills_posix(dest)}, but your "
                f"modified copy at {rel} was kept — it will not receive updates. "
                f"Run `hermes skills reset {skill_name} --restore` to move to the new location.")
            continue
        try:
            _move_dir(candidate, dest)
        except OSError:
            logger.warning("Could not relocate renamed skill %s -> %s", candidate, dest, exc_info=True)
            return None
        logger.info("Relocated renamed bundled skill: %s -> %s", candidate, dest)
        st.say(f"  → {skill_name} (moved {rel} → {_rel_skills_posix(dest)})")
        return rel
    return None


@dataclass
class _SyncState:
    """Mutable accumulator threaded through one sync_skills() run."""
    manifest: dict[str, str]
    quiet: bool
    skipped: int = 0
    copied: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    user_modified: list[str] = field(default_factory=list)
    suppressed: list[str] = field(default_factory=list)
    relocated: list[str] = field(default_factory=list)
    shadowed_by_external: list[str] = field(default_factory=list)
    category_descriptions: list[str] = field(default_factory=list)  # DESCRIPTION.md paths (re)written
    active_index: Optional[dict[str, list[Path]]] = None  # rename-recovery indexes are expensive on
    hub_paths: set[str] = field(default_factory=set)  # bind mounts: built lazily, only when needed

    def say(self, msg: str) -> None:
        if not self.quiet:
            print(msg)


def _recover_orphan_backup(dest: Path) -> None:
    """If an interrupted update left the user's only copy in ``dest.bak`` with dest gone, move it
    back so the skill isn't misread as user-deleted."""
    orphan = dest.with_suffix(".bak")
    if orphan.exists() and not dest.exists():
        try:
            _move_dir(orphan, dest)
            logger.info("Recovered orphaned skill backup: %s", orphan)
        except OSError:
            logger.warning("Could not recover orphaned skill backup %s", orphan, exc_info=True)


def _defer_to_external(st: _SyncState, skill_name: str, dest: Path, bundled_hash: str) -> None:
    """An external_dirs source provides this skill; a local copy would be a name collision the
    loader refuses. Defer for ALL manifest states; remove a stale local shadow from an earlier
    sync only when byte-identical (a user's own skill differs)."""
    st.shadowed_by_external.append(skill_name)
    st.skipped += 1
    st.say(f"  ⇢ {skill_name} (deferred to external_dirs, not written to local tree)")
    if dest.exists() and dir_hash(dest) == bundled_hash:
        _rmtree_writable(dest)
        st.say(f"  ✓ removed stale shadow of {skill_name}")
        st.manifest.pop(skill_name, None)


def _install_new_skill(st: _SyncState, skill_name: str, skill_src: Path, dest: Path, bundled_hash: str) -> None:
    """Handle a skill never offered before (not in manifest)."""
    try:
        if dest.exists():
            # Never overwrite a same-named user skill. Baseline the manifest only when
            # byte-identical: a differing copy's bundled_hash reads as "user-modified" forever.
            st.skipped += 1
            if dir_hash(dest) == bundled_hash:
                st.manifest[skill_name] = bundled_hash
            else:
                st.say(
                    f"  ⚠ {skill_name}: bundled version shipped but you already have a local skill "
                    f"by this name — yours was kept. Run `hermes skills reset {skill_name}` to "
                    f"replace it with the bundled version.")
        else:
            _copy_dir(skill_src, dest)
            st.copied.append(skill_name)
            st.manifest[skill_name] = bundled_hash
            st.say(f"  + {skill_name}")
    except OSError as e:
        st.say(f"  ! Failed to copy {skill_name}: {e}")  # not in manifest — next sync retries


def _replace_skill_dir(skill_src: Path, dest: Path) -> None:
    """Replace ``dest`` with a fresh copy of ``skill_src`` via a .bak sibling; restore on failure."""
    backup = dest.with_suffix(".bak")
    if backup.exists():  # a stale .bak would make shutil.move() nest dest INSIDE it
        _rmtree_writable(backup)
    shutil.move(str(dest), str(backup))
    try:
        shutil.copytree(skill_src, dest, ignore=_ignore_runtime_cache)
    except OSError:
        if backup.exists():  # clear a partially-written dest so it can't shadow/block the restore
            if dest.exists():
                try:
                    _rmtree_writable(dest)
                except OSError:
                    logger.warning("Could not clear partial copy %s during restore", dest,
                                   exc_info=True)
            if not dest.exists():
                shutil.move(str(backup), str(dest))
        raise
    try:
        _rmtree_writable(backup)
    except OSError:
        logger.debug("Could not remove backup %s", backup, exc_info=True)


def _update_existing_skill(st: _SyncState, skill_name: str, skill_src: Path, dest: Path, bundled_hash: str) -> None:
    """Handle a skill that is in the manifest AND on disk."""
    origin_hash = st.manifest.get(skill_name, "")
    if origin_hash and bundled_hash == origin_hash:  # bundled unchanged: skip without hashing the user copy
        st.skipped += 1
        return
    user_hash = dir_hash(dest)
    if not origin_hash:  # v1 migration: baseline from user's copy (can't tell edit from upstream)
        st.manifest[skill_name] = user_hash
        st.skipped += 1
        return
    if not _matches_origin_hash(dest, origin_hash, user_hash):
        st.user_modified.append(skill_name)
        st.say(f"  ~ {skill_name} (user-modified, skipping)")
        return
    # bundled changed and the user copy is pristine -> update
    try:
        _replace_skill_dir(skill_src, dest)
    except OSError as e:
        st.say(f"  ! Failed to update {skill_name}: {e}")
        return
    st.manifest[skill_name] = bundled_hash
    st.updated.append(skill_name)
    st.say(f"  ↑ {skill_name} (updated)")


# --- category descriptions -------------------------------------------------------------------
# A category's DESCRIPTION.md is prose about the skills in that directory, and BOTH trees install
# into the same ``~/.hermes/skills/<category>/``: the bundled ``skills/`` seed and the official
# ``optional-skills/`` installs. The file is therefore profile state owned by the updater only
# while it still holds the bytes the updater wrote, tracked by content hash under this manifest
# key namespace (never by mtime, never by guesswork).
CATEGORY_DESC_KEY_PREFIX = "@category-description/"

# Every text either tree has ever committed at a category path, current versions included. Generated
# once from this repo's history and frozen here because a profile seeded before this module tracked
# description hashes holds one of these byte-for-byte with no provenance entry; matching proves the
# copy is ours, so the next sync may refresh (or merely baseline) it. Content-addressed only — a user
# edit cannot match by accident. Regenerate by listing the paths with
# `git log origin/main --format= --name-only -- 'skills/*/DESCRIPTION.md' 'optional-skills/*/DESCRIPTION.md'`
# and taking the md5 of every historical blob (`git show <commit>:<path>`).
_LEGACY_CATEGORY_DESCRIPTION_HASHES = frozenset({
    "0353b0693e7844d9afb994128cb68ad1", "0ea7fd3847b52fecb4460d94e3404475", "12da8461b735ef5dd75c842708d40463",
    "19f1e13c479482f525d7de07bc09a1c4", "1a0dc731ad2385cb16759a9b738194b3", "1b976a44891eeeb80654e8c312036ce6",
    "1f30b2323fa5042c42bd0f661aeb930a", "1f3234609e13f82366d9a0da1060cd96", "23e2d8062d8665194dea61709527fe0f",
    "27d5ebda7bef44b630797f7c82190b1f", "29ab4486a120a6b8a85b0d8419d5e3ff", "2d085a97d6ffeb9a5d6838be43f85811",
    "2d86c1c9413e52656baf84ff6ad29fae", "2e489341b5b5fa9c50cfd0290c143cdb", "2f8f42416bb7898666468e50d4346f65",
    "2f911cdca2d7d194f0304f17d814df89", "359f2c8f21e18472f416a67eb9d87643", "361140da354fd41f1d0c8847ff462a0a",
    "3cdc38a40fde78fa581f685ac99c778d", "50c13c9f14d5e6394904f71abebaef21", "612e16e7815156a72baecda990c6efbf",
    "6a5da46b1c254ef88aa794b6c06cb0ab", "6ba0babf07ee315e9898e5c1a3708c25", "6e9a2f802b0eee93455f2166c20ec886",
    "6fc429b76ff775f5da5276f77607e766", "74d997958cc777934834a261ef0f12fa", "781887568eaa45f3e8f45bc9038fb1c6",
    "7be45ed949560ffcba2d8f1479e2a0ed", "7c3bdc83490775373dd65683cbbae034", "7ca21f8c7a919b24163acca0599e5ae7",
    "83c01eba12b00d8b1ed409d1288f6513", "980690130f2eaf858a33ddaba476cb16", "9ef828f6e88c16ad2d4cf66cb1d91d79",
    "a052ed894acfb23ff3e0f1e3e721fffe", "aaed8f1c21007ccf5d20c754e8ee4c8a", "af8338e9d60a011c0546f0913805ad08",
    "bbabead69e0a469d7c82baa625db65c5", "be51cce171fd4dc34478a96b5ff6debb", "bf06971ae54a132bec86a47a4da8ceae",
    "c8906e635813e8da147485a4de3e7c0c", "cb971274f965e9c283ddd295e50800d1", "cf956ea969dc0d54022a015897aea126",
    "dd183e3fdd759ed059662b8a7c95b9c1", "decba1975518bbf6579ee91e6f5c02a3", "df3a0ef8a06af9f7c79a6f6db80ec8b8",
    "f20c8fad3b470accb5dc1a502ef918f7", "f73568a8b60c238a53ccb904f1c13f25", "f7d7519b51f48ec54f798dbf6d9768db",
    "fc2c231137e42e7c2b5f054a7f2bafdb", "fcde153624f18804b2bbde6d0cb9a30c",
})


def is_category_description_key(name: str) -> bool:
    """Whether a manifest key tracks a category DESCRIPTION.md rather than a skill."""
    return name.startswith(CATEGORY_DESC_KEY_PREFIX)


def _category_desc_key(rel_posix: str) -> str:
    return CATEGORY_DESC_KEY_PREFIX + rel_posix


def _file_hash(path: Optional[Path]) -> str:
    """MD5 of one file's bytes; "" when it is absent or unreadable."""
    if path is None:
        return ""
    try:
        return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    except OSError:
        return ""


def _write_category_description(st: "_SyncState", desc_md: Path, dest_desc: Path, key: str) -> None:
    try:
        dest_desc.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(desc_md, dest_desc)
    except OSError as e:
        st.say(f"  ! Failed to write category description {dest_desc}: {e}")
        return
    st.manifest[key] = _file_hash(dest_desc)
    st.category_descriptions.append(dest_desc.relative_to(_skills_dir()).as_posix())


def _materialize_category_description(st: "_SyncState", desc_md: Path, dest_desc: Path,
                                      peer_desc: Optional[Path], keep_peer: bool = True) -> None:
    """Bring one category DESCRIPTION.md in line with the tree that owns the category.

    The decision is the hash the last seed recorded in the manifest (``CATEGORY_DESC_KEY_PREFIX``),
    never a timestamp:

    * absent destination -> copy and record;
    * recorded hash still matching -> ours, refresh when the source text moved on;
    * recorded hash no longer matching -> the user edited it: keep it and report ``user_modified``;
    * no record (seeded before hashes were tracked) -> adopt only when the bytes are one of the
      texts this repo ships (either tree, or the legacy fingerprints above); anything else is
      indistinguishable from a hand edit and is left alone.

    ``peer_desc`` is the same category's description in the OTHER tree. Its bytes always prove the
    copy is upstream's, but they are only *kept in place* when ``keep_peer`` is set: the bundled
    seed passes True so a merged category whose prose came from an official optional install is
    never reverted, while installing an official skill passes False so a stale bundled copy is
    upgraded to the optional description that describes the skills the user just added.
    """
    try:
        rel = dest_desc.relative_to(_skills_dir()).as_posix()
    except ValueError:
        return  # not under this profile's skills tree (bad join) — never touch it
    src_hash = _file_hash(desc_md)
    if not src_hash:
        return
    key = _category_desc_key(rel)
    recorded = st.manifest.get(key, "")
    peer_hash = _file_hash(peer_desc)
    shipping = {src_hash, peer_hash} - {""}                    # proof that the bytes are ours
    current = shipping if keep_peer else {src_hash}            # ... and that they need no rewrite
    dest_hash = _file_hash(dest_desc) if dest_desc.exists() else ""

    if not dest_hash:                                          # nothing seeded here yet
        _write_category_description(st, desc_md, dest_desc, key)
        return
    if recorded:
        if dest_hash != recorded:                              # user edit: keep, report, never overwrite
            st.user_modified.append(rel)
            st.say(f"  ~ {rel} (user-modified category description, kept)")
            return
        if dest_hash in current:                               # already the text this tree wants
            return
        _write_category_description(st, desc_md, dest_desc, key)
        return
    if dest_hash in shipping or dest_hash in _LEGACY_CATEGORY_DESCRIPTION_HASHES:
        if dest_hash == src_hash:
            st.manifest[key] = dest_hash                       # pristine copy: baseline, nothing to do
            return
        _write_category_description(st, desc_md, dest_desc, key)
        return
    st.user_modified.append(rel)
    st.say(f"  ~ {rel} (category description of unknown origin, kept)")


def _seed_category_descriptions(st: "_SyncState", root: Path, only_dirs: Optional[set[Path]],
                                peer_dir: Optional[Path] = None, keep_peer: bool = True) -> None:
    """Track category DESCRIPTION.md files under ``root`` into the profile.

    ``root`` is the bundled tree during a sync and the official ``optional-skills/`` tree when an
    optional skill is installed; ``only_dirs`` restricts seeding to the categories in it (an
    opted-out profile only seeds its essential ones, an install only its own category).
    ``peer_dir`` is the other tree, whose text also counts as updater-owned; ``keep_peer`` decides
    whether that text is left in place or upgraded to ``root``'s (see
    :func:`_materialize_category_description`).
    """
    for desc_md in root.rglob("DESCRIPTION.md"):
        rel = desc_md.relative_to(root)
        if rel.parent == Path("."):
            continue  # tree-level readme (e.g. optional-skills/DESCRIPTION.md), not a category
        dest_desc = _skills_dir() / rel
        if only_dirs is not None and dest_desc.parent not in only_dirs:
            continue
        _materialize_category_description(
            st, desc_md, dest_desc, peer_dir / rel if peer_dir else None, keep_peer=keep_peer)


def sync_skills(quiet: bool = False) -> dict:
    """Sync bundled skills into ~/.hermes/skills/ using the manifest; returns the per-category
    result dict. Opted-out profiles seed ONLY ESSENTIAL_SKILLS (the system prompt always
    points at ``hermes-agent``)."""
    essential_only = (_hermes_home() / NO_BUNDLED_SKILLS_MARKER).exists()
    if essential_only and not quiet:
        print("  (profile opted out of bundled skills via .no-bundled-skills — seeding essential skills only)")
    bundled_dir = _get_bundled_dir()
    if not bundled_dir.exists():
        return {"copied": [], "updated": [], "skipped": 0, "user_modified": [], "cleaned": [],
                "suppressed": [], "total_bundled": 0, "optional_provenance_backfilled": [],
                "category_descriptions": []}
    _skills_dir().mkdir(parents=True, exist_ok=True)
    bundled_skills = _discover_bundled_skills(bundled_dir)
    if essential_only:
        bundled_skills = [(name, src) for name, src in bundled_skills if name in ESSENTIAL_SKILLS]
    suppressed = _read_suppressed_names()
    external_index = _build_external_skill_index()
    st = _SyncState(manifest=_read_manifest(), quiet=quiet)

    for skill_name, skill_src in bundled_skills:
        # Curator-pruned built-ins must not resurrect on every update; essentials are exempt.
        if skill_name in suppressed and skill_name not in ESSENTIAL_SKILLS:
            st.suppressed.append(skill_name)
            continue
        dest = _compute_relative_dest(skill_src, bundled_dir)
        bundled_hash = dir_hash(skill_src)
        # Recoveries run BEFORE classification so a missing dest isn't misread as user-deleted.
        _recover_orphan_backup(dest)
        if not dest.exists() and skill_name in st.manifest and _recover_renamed_skill(st, skill_name, dest):
            st.relocated.append(skill_name)
        if skill_name in external_index:
            _defer_to_external(st, skill_name, dest, bundled_hash)
        elif skill_name not in st.manifest:
            _install_new_skill(st, skill_name, skill_src, dest, bundled_hash)
        elif dest.exists():
            _update_existing_skill(st, skill_name, skill_src, dest, bundled_hash)
        else:
            st.skipped += 1  # in manifest but not on disk — user deleted it
    # Clean manifest entries for skills removed upstream once no copy is left. A dropped built-in still
    # on disk (active or archived) keeps its entry: it is the only provenance record, and without it the
    # copy reads as agent-authored ("Learned", editable) (#95415). Skipped when opted out: bundled_skills
    # is only the essential set there, so cleaning would drop tracking for everything else.
    removed = [] if essential_only else sorted(
        set(st.manifest) - {name for name, _ in bundled_skills} - {k for k in st.manifest if is_category_description_key(k)})
    present = set()
    if removed:  # curator archive is flat: directory name == skill name
        archive = _skills_dir() / ".archive"
        present = {read_skill_name(md, md.parent.name) for md in _iter_active_skill_mds()} | (
            {p.name for p in archive.iterdir() if p.is_dir()} if archive.is_dir() else set())
    cleaned = [name for name in removed if name not in present]
    for name in cleaned:
        del st.manifest[name]
    _seed_category_descriptions(
        st, bundled_dir,
        {_compute_relative_dest(src, bundled_dir).parent for _, src in bundled_skills} if essential_only else None,
        peer_dir=_get_optional_dir())
    _write_manifest(st.manifest)
    return {
        "copied": st.copied, "updated": st.updated, "skipped": st.skipped, "user_modified": st.user_modified,
        "cleaned": cleaned, "suppressed": st.suppressed, "relocated": st.relocated,
        "total_bundled": len(bundled_skills),
        "category_descriptions": st.category_descriptions,
        "optional_provenance_backfilled": _backfill_optional_provenance(quiet=quiet),
        "shadowed_by_external": st.shadowed_by_external,
        "skipped_opt_out": essential_only}  # lets callers report "opted out", not a normal sync


def _rmtree_writable(path: Path) -> None:
    """rmtree that first makes read-only entries writable (Nix/deb/rpm keep r-x dirs; unlinking
    a child needs a writable parent, so chmod both). Scope guard: refuses anything not a STRICT
    child of the active skills root (bad join / missing HERMES_HOME / malicious manifest entry).

    Handles immutable package sources (Nix store, deb/rpm installs) that preserve read-only permissions on
    copied files *and* directories (``r-xr-xr-x``). Removing a child requires write permission on its parent
    directory, so the retry handler makes the failing path **and its parent** writable before re-attempting.
    See #34860, #34972.
    """
    target = Path(path).resolve()
    skills_root = _skills_dir().resolve()
    if skills_root not in target.parents:
        raise ValueError(f"refusing to rmtree {target!r}: not strictly under {skills_root!r} (scope guard — see #48200)")

    def _on_error(func, fpath, _exc):
        for p in (os.path.dirname(fpath), fpath):
            with suppress(OSError):
                os.chmod(p, stat.S_IRWXU)
        func(fpath)
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_on_error)
    else:
        shutil.rmtree(path, onerror=_on_error)


if __name__ == "__main__":
    print("Syncing bundled skills into ~/.hermes/skills/ ...")
    result = sync_skills(quiet=False)
    parts = [f"{len(result['copied'])} new", f"{len(result['updated'])} updated", f"{result['skipped']} unchanged"]
    if names := result["user_modified"]:
        shown = ", ".join(names[:5]) + (f", +{len(names) - 5} more" if len(names) > 5 else "")
        parts.append(f"{len(names)} user-modified (kept): {shown}")
    if result["cleaned"]:
        parts.append(f"{len(result['cleaned'])} cleaned from manifest")
    if descs := result.get("category_descriptions"):
        parts.append(f"{len(descs)} category description(s) refreshed")
    if backfilled := result.get("optional_provenance_backfilled"):
        parts.append(f"{len(backfilled)} official optional backfilled")
    print(f"\nDone: {', '.join(parts)}. {result['total_bundled']} total bundled.")
