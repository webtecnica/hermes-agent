"""Archive entry writing and the symlink/directory entries of a Hermes backup.

``hermes_cli.backup`` owns the walk policy and the restore loop; this module owns the archive
representation those entries use:

* regular members (a failed partial write must not stay in the central directory),
* directory members (trailing slash, ``S_IFDIR`` in ``external_attr``),
* symlink members (reserved ``_symlinks/`` subtree, target text as content, ``S_IFLNK`` in
  ``external_attr``, never the target's bytes),
* the restore side of symlinks and directories, including the containment checks that keep a
  crafted archive from writing or linking outside HERMES_HOME.
"""

import os
import stat
import zipfile
import zlib
from contextlib import suppress
from pathlib import Path, PureWindowsPath
from typing import Optional

from hermes_cli.archive_safe import normalize_archive_parts

# Reserved archive subtree for symlinks inside HERMES_HOME. A zip member cannot carry both a
# regular file and a link at the same path, and older imports would read a link member as file
# content, so link entries live here. The import recreates each one at its real home-relative
# path, never reading through it.
_SYMLINK_PREFIX = "_symlinks/"

try:  # zipfile already imports lzma (free); it is absent only from Pythons built without liblzma
    import lzma
    _LZMA_ERRORS: tuple[type[BaseException], ...] = (lzma.LZMAError,)
except ImportError:  # pragma: no cover
    _LZMA_ERRORS = ()

# What reading a member's data raises when the archive itself is bad (a bzip2 bad stream and a
# media read error are OSError, caught alongside): bad deflate stream, bad CRC, truncated stream.
ZIP_MEMBER_READ_ERRORS: tuple[type[BaseException], ...] = (
    zipfile.BadZipFile, zlib.error, EOFError, *_LZMA_ERRORS)


# --- Regular archive members ---

def discard_failed_zip_members(zf: zipfile.ZipFile, filelist_len: int) -> None:
    """Drop the member(s) created by a failed write, both from the central directory and the file.

    ZipFile.write finalizes its destination member while unwinding a source-read
    failure, so the partial bytes can otherwise become a CRC-valid archive member.
    This runs immediately after that failed write, so the dropped bytes are the tail
    of the file: truncate at the first dropped local header and rewind start_dir so
    later members overwrite it. Leaving the bytes (with a valid local header) would
    still expose a ghost member to streaming readers. Rebuilding NameToInfo from the
    surviving file list also restores the previous entry when a duplicate name failed.
    """
    if len(zf.filelist) <= filelist_len:
        return
    offset = zf.filelist[filelist_len].header_offset
    zf.fp.seek(offset)
    zf.fp.truncate()
    zf.start_dir = offset
    del zf.filelist[filelist_len:]
    zf.NameToInfo.clear()
    zf.NameToInfo.update((info.filename, info) for info in zf.filelist)


def write_zip_file(zf: zipfile.ZipFile, path: Path, arcname: str) -> None:
    """Write one member while keeping a failed partial write out of the central directory."""
    filelist_len = len(zf.filelist)
    try:
        zf.write(path, arcname=arcname)
    except Exception:
        discard_failed_zip_members(zf, filelist_len)
        raise


# --- Directory and symlink archive entries ---

def write_zip_directory(zf: zipfile.ZipFile, rel_path: Path) -> None:
    """Record one directory member (trailing slash, S_IFDIR in ``external_attr``)."""
    info = zipfile.ZipInfo(rel_path.as_posix().rstrip("/") + "/")
    info.create_system = 3  # Unix: external_attr carries the mode
    info.external_attr = ((stat.S_IFDIR | 0o755) << 16) | 0x10  # 0x10: MS-DOS directory bit
    info.compress_type = zipfile.ZIP_STORED
    zf.writestr(info, b"")


def write_zip_symlink(zf: zipfile.ZipFile, rel_path: Path, target: str) -> None:
    """Record one symlink member: the target text as content, S_IFLNK in ``external_attr``.

    The member lives under ``_SYMLINK_PREFIX`` so it can never be mistaken for (or overwrite)
    a regular file member, and its content is the target text — never the target's bytes.
    """
    info = zipfile.ZipInfo(_SYMLINK_PREFIX + rel_path.as_posix())
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    zf.writestr(info, os.fsencode(target))


def write_zip_directories(zf: zipfile.ZipFile, rel_paths: list[Path], errors: list[str]) -> None:
    """Write every directory member, recording a failure instead of aborting the archive."""
    for rel_path in rel_paths:
        try:
            write_zip_directory(zf, rel_path)
        except (OSError, ValueError) as exc:
            errors.append(f"{rel_path}: {exc}")


def write_zip_symlinks(zf: zipfile.ZipFile, links: list[tuple[Path, str]], errors: list[str]) -> None:
    """Write every symlink member, recording a failure instead of aborting the archive."""
    for rel_path, target in links:
        try:
            write_zip_symlink(zf, rel_path, target)
        except (OSError, ValueError) as exc:
            errors.append(f"{rel_path}: {exc}")


def read_link_target(path: Path) -> Optional[str]:
    """The text a symlink points at, or None when the link vanished or cannot be read."""
    try:
        return os.readlink(path)
    except OSError:
        return None


def portable_link_target(hermes_root: Path, link_path: Path, target: str) -> str:
    """Keep a relative target as written; make an absolute target inside the home relative.

    The import refuses absolute targets (a malicious archive could point anywhere), so a
    dotfiles-style absolute link that stays inside HERMES_HOME is rewritten relative to the
    link's own directory. Absolute targets outside the home are archived untouched and the
    import reports them instead of following them.
    """
    if not os.path.isabs(target):
        return target
    try:
        resolved = Path(target).resolve(strict=False)
        if not resolved.is_relative_to(hermes_root.resolve()):
            return target
        return os.path.relpath(resolved, link_path.parent.resolve())
    except (OSError, RuntimeError, ValueError):
        return target


def read_symlink_member(zf: zipfile.ZipFile, member: str) -> str:
    """The target text stored as a ``_symlinks/`` member's content."""
    return os.fsdecode(zf.read(member))


def collect_symlink_member(
    rel: str, zf: zipfile.ZipFile, member: str, should_skip, skipped_runtime: list[str],
    errors: list[str],
) -> list[tuple[str, str]]:
    """Turn one ``_symlinks/<rel>`` member into ``[(real_rel, target_text)]`` (or ``[]``).

    ``should_skip(rel, parts)`` applies the import's runtime/keep-host classification to the
    link's real path. A rejected traversal, a skipped runtime path or an unreadable member is
    recorded on *skipped_runtime*/*errors* and yields no entry.
    """
    link_rel = rel[len(_SYMLINK_PREFIX):]
    if not link_rel:
        return []
    try:
        parts = tuple(normalize_archive_parts(link_rel))
    except ValueError:
        errors.append(f"  {link_rel}: path traversal blocked")
        return []
    link_rel_posix = "/".join(parts)
    if should_skip(link_rel_posix, parts):
        skipped_runtime.append(link_rel_posix)
        return []
    try:
        return [(link_rel_posix, read_symlink_member(zf, member))]
    except (OSError, *ZIP_MEMBER_READ_ERRORS) as exc:
        errors.append(f"  {link_rel_posix}: {exc}")
        return []


def find_corrupt_members(zf: zipfile.ZipFile, members: list[str]) -> list[str]:
    """Return ``"<member>: <error>"`` for every member whose data does not decompress or
    fails its CRC, streaming each one in 1 MiB chunks so a multi-GB ``state.db`` is never
    held in memory.

    ``is_zipfile()``/``namelist()`` only read the central directory, so an archive with a
    rotten member passes them and the damage surfaces as ``zlib.error``/``BadZipFile`` in
    the middle of the restore, after earlier members already replaced the user's files
    (#121258). Not ``zf.testzip()``: it lets ``zlib.error`` escape and names at most the
    first bad member.
    """
    bad: list[str] = []
    for member in members:
        try:
            with zf.open(member) as src:
                while src.read(1 << 20):  # CRC is checked when the stream hits EOF
                    pass
        except (OSError, *ZIP_MEMBER_READ_ERRORS) as exc:
            bad.append(f"{member}: {exc}")
    return bad


# --- Restore side ---

def path_through_symlink(root: Path, target: Path) -> Optional[Path]:
    """First symlinked ancestor of *target* below *root* (excluding *target* itself), or None.

    Writing a directory or a link through an existing symlinked ancestor would land outside the
    path the archive names, so the import refuses instead of following it.
    """
    try:
        rel = target.relative_to(root)
    except ValueError:
        return target
    current = root
    for part in rel.parts[:-1]:
        current = current / part
        if current.is_symlink():
            return current
    return None


def link_target_problem(root: Path, target: Path, link_text: str) -> Optional[str]:
    """Why *link_text* cannot be recreated at *target*, or None when it stays inside *root*.

    Absolute targets are refused outright: an archive must not name the location a link points
    at. A relative target is accepted only when both its lexical and its resolved location stay
    inside HERMES_HOME, so ``..`` cannot walk out even through another link.
    """
    if not link_text or "\x00" in link_text:
        return "invalid symlink target"
    if os.path.isabs(link_text) or PureWindowsPath(link_text).is_absolute() or PureWindowsPath(link_text).drive:
        return "absolute symlink target blocked"
    root_res = root.resolve()
    try:
        parent = target.parent.resolve(strict=False)
        lexical = Path(os.path.abspath(os.path.join(os.fspath(parent), link_text)))
        lexical.relative_to(root_res)
        resolved = (parent / link_text).resolve(strict=False)
        resolved.relative_to(root_res)
    except (OSError, RuntimeError, ValueError):
        return "symlink target escapes HERMES_HOME"
    return None


def restore_directory_entry(root: Path, rel: str, errors: list[str]) -> bool:
    """Create one archived directory without following an existing link or replacing a file."""
    target = root / rel
    linked = path_through_symlink(root, target)
    if linked is not None:
        errors.append(f"  {rel}: refusing to create a directory through symlink {linked}")
        return False
    if target.is_symlink():
        errors.append(f"  {rel}: refusing to replace a symlink with a directory")
        return False
    if target.exists():
        if target.is_dir():
            return True
        errors.append(f"  {rel}: exists and is not a directory; not replaced")
        return False
    try:
        target.mkdir(parents=True, exist_ok=True)
        return True
    except OSError as exc:
        errors.append(f"  {rel}: {exc}")
        return False


def restore_directories(
    dir_members: tuple[str, ...], prefix: str, root: Path, should_skip, errors: list[str],
) -> None:
    """Recreate the archive's directory entries, before any regular member is published."""
    for member in dir_members:
        rel = member[len(prefix):] if prefix and member.startswith(prefix) else member
        rel = rel.rstrip("/")
        if not rel:
            continue
        try:
            parts = tuple(normalize_archive_parts(rel))
        except ValueError:
            errors.append(f"  {rel}: path traversal blocked")
            continue
        rel_posix = "/".join(parts)
        if should_skip(rel_posix, parts):
            continue
        restore_directory_entry(root, rel_posix, errors)


def restore_symlink_entry(
    root: Path, rel: str, link_text: str, errors: list[str], created: Optional[list[Path]] = None,
) -> bool:
    """Recreate one archived symlink at *rel* with its recorded target text.

    Never follows or writes through the link, never replaces a regular file or an existing
    directory with it, and refuses a target that is absolute or leaves HERMES_HOME. A link this
    call creates is appended to *created* so the caller can re-check containment once every link
    exists (a later link can change what an earlier relative target resolves to).
    """
    target = root / rel
    problem = link_target_problem(root, target, link_text)
    if problem is not None:
        errors.append(f"  {rel}: {problem}")
        return False
    linked = path_through_symlink(root, target)
    if linked is not None:
        errors.append(f"  {rel}: refusing to create a symlink through symlink {linked}")
        return False
    try:
        if target.is_symlink():
            if os.readlink(target) == link_text:
                return True
            target.unlink()
        elif target.exists():
            errors.append(f"  {rel}: exists and is not a symlink; not replaced")
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(link_text, target, target_is_directory=(target.parent / link_text).is_dir())
        if created is not None:
            created.append(target)
        return True
    except (OSError, ValueError) as exc:
        errors.append(f"  {rel}: {exc}")
        return False


def restore_symlinks(pending_links: list[tuple[str, str]], root: Path, errors: list[str]) -> int:
    """Recreate every collected link (last) and return how many stayed inside *root*.

    The final pass re-checks every link this restore created, now that they all exist: an
    archive can make an earlier relative target resolve outside through a link that came later.
    Such a link is removed and reported instead of left pointing out of HERMES_HOME.
    """
    created_links: list[Path] = []
    for link_rel, link_text in pending_links:
        restore_symlink_entry(root, link_rel, link_text, errors, created_links)
    restored = 0
    for link_path in created_links:
        try:
            link_path.resolve(strict=False).relative_to(root)
        except (OSError, RuntimeError, ValueError):
            with suppress(OSError):
                link_path.unlink()
            errors.append(f"  {link_path.relative_to(root)}: symlink target escapes HERMES_HOME")
        else:
            restored += 1
    return restored
