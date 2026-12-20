"""Lookup and loading of master frames (master offset, dark, flat)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

from image_io import ImageArray, read_image

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Priority order when several files share the same base name.
MASTER_EXTENSIONS = (".fits", ".fit", ".fts", ".png", ".jpg", ".jpeg")


def find_master(directory: Path, name: str) -> Path | None:
    """Find a master's file from its name (with or without extension).

    Args:
        directory: Search directory (ignored if ``name`` is an absolute path).
        name: Base name (``master_dark``) or full name (``master_dark.fits``).

    Returns:
        The file found (FITS first, then PNG, then JPEG), or ``None``.
    """
    candidate = directory / name
    if candidate.suffix.lower() in MASTER_EXTENSIONS and candidate.is_file():
        return candidate
    found = [
        directory / f"{name}{variant}"
        for extension in MASTER_EXTENSIONS
        for variant in (extension, extension.upper())
        if (directory / f"{name}{variant}").is_file()
    ]
    if len(found) > 1:
        logger.warning(
            "Several files for '%s': %s; using: %s",
            name, ", ".join(path.name for path in found), found[0].name,
        )
    return found[0] if found else None


def load_masters(directory: Path, names: Mapping[str, str]) -> dict[str, ImageArray | None]:
    """Load the requested masters; a missing or unreadable master is ``None`` (with a warning).

    Args:
        directory: Masters directory.
        names: Name of each master, for example ``{"offset": "master_offset", ...}``.
            An empty name disables the matching correction, without a warning.

    Returns:
        One array (or ``None``) per key of ``names``.
    """
    logger.info("Looking for masters in %s", directory)
    masters: dict[str, ImageArray | None] = {}
    directory_ok = directory.is_dir()
    if not directory_ok:
        logger.warning("Masters directory not found: %s", directory)
    for kind, name in names.items():
        masters[kind] = None
        if not name:
            logger.info("Master %s disabled (empty name)", kind)
            continue
        if not directory_ok:
            continue
        path = find_master(directory, name)
        if path is None:
            logger.warning(
                "Master %s not found: %s (extensions searched: %s)",
                kind, directory / name, ", ".join(MASTER_EXTENSIONS[::2] + MASTER_EXTENSIONS[3:4]),
            )
            continue
        try:
            masters[kind] = read_image(path)
        except (OSError, ValueError) as exc:
            logger.warning("Master %s unreadable (%s): %s", kind, path.name, exc)
            continue
        logger.info("Master %s: %s (%d × %d px)", kind, path.name, *reversed(masters[kind].shape))
    return masters
