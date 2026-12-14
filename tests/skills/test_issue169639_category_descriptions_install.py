"""#169639 — a category's DESCRIPTION.md must follow the skills actually installed in it.

Both trees install into the same ``~/.hermes/skills/<category>/``: the bundled ``skills/`` seed and
the official ``optional-skills/`` installs. ``optional-skills/`` is not a runtime skill root, so its
category prose has to be materialized into the profile — and the bundled seeder used to be
copy-if-absent, which froze the first copy forever.

Every scenario below runs against a temporary ``HERMES_HOME`` (the suite sandboxes it) and the real
repo trees: the install path is exercised end to end through ``install_from_quarantine`` with the
repo's own ``optional-skills/`` bundles, so no network and no hub catalog are involved.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import skills_sync
from tools.skills_sync import _read_manifest, sync_skills

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLED_MEDIA_DESC = (REPO_ROOT / "skills" / "media" / "DESCRIPTION.md").read_text(encoding="utf-8")
OPTIONAL_MEDIA_DESC = (REPO_ROOT / "optional-skills" / "media" / "DESCRIPTION.md").read_text(encoding="utf-8")

# Manifest key namespace the updater uses to track a category description it wrote (see
# `CATEGORY_DESC_KEY_PREFIX` in tools/skills_sync.py). Spelled out here so a missing namespace
# fails as a test assertion, not as a collection error.
CATEGORY_DESC_KEY_PREFIX = "@category-description/"
MEDIA_DESC_KEY = CATEGORY_DESC_KEY_PREFIX + "media/DESCRIPTION.md"

# `git show 183b5ddd5f^:skills/media/DESCRIPTION.md` — the wording a profile seeded before
# 2026-10-28 still holds. Frozen so the test proves the legacy fingerprint, not just the flow.
PRE_SPLIT_MEDIA_DESC = (
    "---\n"
    "description: Skills for working with media content — YouTube transcripts, GIF search, "
    "music generation, and audio visualization.\n"
    "---\n"
)
PRE_SPLIT_MEDIA_DESC_MD5 = "decba1975518bbf6579ee91e6f5c02a3"

USER_EDITED_DESC = "---\ndescription: My own notes on the media skills I actually use.\n---\n"

CORE_DESC = "---\ndescription: Core skills the system prompt always points at.\n---\n"


def _md5_text(text: str) -> str:
    return hashlib.md5(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def _md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


@pytest.fixture()
def profile(tmp_path, monkeypatch):
    """Temporary HERMES_HOME with a bundled tree holding ``media`` + an essential category."""
    import tools.skills_hub as hub

    home = tmp_path / "hermes_home"
    skills = home / "skills"
    skills.mkdir(parents=True)
    bundled = tmp_path / "bundled"
    for category, skill, skill_md in (
        ("media", "youtube-content", "---\nname: youtube-content\n---\n# YouTube\n"),
        ("core", "hermes-agent", "---\nname: hermes-agent\n---\n# Agent\n"),
    ):
        (bundled / category / skill).mkdir(parents=True)
        (bundled / category / skill / "SKILL.md").write_text(skill_md, encoding="utf-8")
    (bundled / "media" / "DESCRIPTION.md").write_text(BUNDLED_MEDIA_DESC, encoding="utf-8")
    (bundled / "core" / "DESCRIPTION.md").write_text(CORE_DESC, encoding="utf-8")

    hub_dir = skills / ".hub"
    monkeypatch.setattr(skills_sync, "HERMES_HOME", home)
    monkeypatch.setattr(skills_sync, "SKILLS_DIR", skills)
    monkeypatch.setattr(skills_sync, "MANIFEST_FILE", skills / ".bundled_manifest")
    monkeypatch.setattr(skills_sync, "_get_bundled_dir", lambda: bundled)
    monkeypatch.setattr(hub, "SKILLS_DIR", skills)
    monkeypatch.setattr(hub, "HUB_DIR", hub_dir)
    monkeypatch.setattr(hub, "LOCK_FILE", hub_dir / "lock.json")
    monkeypatch.setattr(hub, "QUARANTINE_DIR", hub_dir / "quarantine")
    monkeypatch.setattr(hub, "AUDIT_LOG", hub_dir / "audit.log")
    monkeypatch.setattr(hub, "TAPS_FILE", hub_dir / "taps.json")
    monkeypatch.setattr(hub, "INDEX_CACHE_DIR", hub_dir / "index-cache")
    return SimpleNamespace(home=home, skills=skills, bundled=bundled, manifest=skills / ".bundled_manifest")


def _install_official(identifier: str, category: str) -> None:
    """Install one official optional skill through the real hub install choke point."""
    from tools.skills_hub_install import install_from_quarantine, quarantine_bundle
    from tools.skills_hub_official import OptionalSkillSource

    bundle = OptionalSkillSource().fetch(identifier)
    assert bundle is not None and bundle.source == "official", f"bundle not available: {identifier}"
    scan_result = SimpleNamespace(verdict="pass", findings=[], scan_provenance=None)
    install_from_quarantine(quarantine_bundle(bundle), bundle.name, category, bundle, scan_result)


def _desc(profile) -> Path:
    return profile.skills / "media" / "DESCRIPTION.md"


def _read_desc(profile) -> str:
    return _desc(profile).read_text(encoding="utf-8")


def test_fresh_profile_install_replaces_the_bundled_category_description(profile):
    """Criteria 1/2: installing gif-search and songsee must leave media/ describing media."""
    sync_skills(quiet=True)
    assert _read_desc(profile) == BUNDLED_MEDIA_DESC  # the seed still writes the bundled prose

    _install_official("official/media/gif-search", "media")
    _install_official("official/media/songsee", "media")

    assert (profile.skills / "media" / "gif-search" / "SKILL.md").is_file()
    assert (profile.skills / "media" / "songsee" / "SKILL.md").is_file()
    installed = _read_desc(profile)
    assert installed == OPTIONAL_MEDIA_DESC, f"category description not refreshed, still: {installed!r}"
    assert installed != BUNDLED_MEDIA_DESC, f"category description is still the bundled copy: {installed!r}"

    # The merged category must not flip back to the bundled prose on the next sync.
    result = sync_skills(quiet=True)
    assert _read_desc(profile) == OPTIONAL_MEDIA_DESC
    assert "media/DESCRIPTION.md" not in result["category_descriptions"]


def test_seeded_copy_is_refreshed_when_the_bundled_description_changes(profile):
    """Criterion 3 (tracked copy): the hash the last seed recorded proves the copy is ours."""
    (profile.bundled / "media" / "DESCRIPTION.md").write_text(PRE_SPLIT_MEDIA_DESC, encoding="utf-8")
    sync_skills(quiet=True)
    assert _read_desc(profile) == PRE_SPLIT_MEDIA_DESC
    assert _read_manifest()[MEDIA_DESC_KEY] == _md5_file(_desc(profile))

    (profile.bundled / "media" / "DESCRIPTION.md").write_text(BUNDLED_MEDIA_DESC, encoding="utf-8")
    result = sync_skills(quiet=True)

    assert _read_desc(profile) == BUNDLED_MEDIA_DESC
    assert "media/DESCRIPTION.md" in result["category_descriptions"]


def test_untracked_pre_split_copy_is_refreshed(profile):
    """Criterion 3 (pre-manifest profile): the exact pre-split bytes are still our own copy."""
    _desc(profile).parent.mkdir(parents=True, exist_ok=True)
    _desc(profile).write_text(PRE_SPLIT_MEDIA_DESC, encoding="utf-8")
    assert _md5_file(_desc(profile)) == PRE_SPLIT_MEDIA_DESC_MD5, "pre-split literal drifted"

    result = sync_skills(quiet=True)

    assert _read_desc(profile) == BUNDLED_MEDIA_DESC
    assert "media/DESCRIPTION.md" in result["category_descriptions"]
    assert "media/DESCRIPTION.md" not in result["user_modified"]


def test_user_edited_description_is_never_overwritten(profile):
    """Criterion 4: bytes that no longer match what we seeded mean the user owns the file."""
    sync_skills(quiet=True)
    _desc(profile).write_text(USER_EDITED_DESC, encoding="utf-8")

    sync_skills(quiet=True)  # a normal update must leave the edit alone

    assert _read_desc(profile) == USER_EDITED_DESC
    # Installing an official skill of the same category must leave it alone too.
    _install_official("official/media/gif-search", "media")
    assert _read_desc(profile) == USER_EDITED_DESC
    assert (profile.skills / "media" / "gif-search" / "SKILL.md").is_file()


def test_resync_reports_the_user_edited_description(profile):
    """Criterion 4: the run report names the description it refused to touch."""
    sync_skills(quiet=True)
    _desc(profile).write_text(USER_EDITED_DESC, encoding="utf-8")

    result = sync_skills(quiet=True)

    assert "media/DESCRIPTION.md" in result["user_modified"]
    # Provenance still points at the text we wrote, so the file stays classified as the user's.
    assert _read_manifest()[MEDIA_DESC_KEY] == _md5_text(BUNDLED_MEDIA_DESC)


def test_opt_out_profile_still_only_seeds_essential_categories(profile, monkeypatch):
    """Criterion 5: the ``only_dirs`` filter keeps opted-out profiles off every other category."""
    monkeypatch.setattr(skills_sync, "ESSENTIAL_SKILLS", frozenset({"hermes-agent"}))
    (profile.home / skills_sync.NO_BUNDLED_SKILLS_MARKER).write_text("opted out\n", encoding="utf-8")

    result = sync_skills(quiet=True)

    assert result["skipped_opt_out"] is True
    assert (profile.skills / "core" / "DESCRIPTION.md").read_text(encoding="utf-8") == CORE_DESC
    assert not _desc(profile).exists()
    assert "media/DESCRIPTION.md" not in result.get("category_descriptions", [])
