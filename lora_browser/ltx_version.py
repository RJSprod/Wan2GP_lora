"""Which LTX release a LoRA was made for: 2.3, 2.5, or not known.

WanGP lists the LoRAs of every LTX-2 checkpoint from one folder, so a 2.3
checkpoint offers the 2.5 LoRAs too, and the other way round.  The panel can
filter them by release; this works out each LoRA's.  The first source that
names one release wins:

``you``
    set by hand in the panel -- for the whole LTX family, since its
    checkpoints share the folder;
``civitai``
    the base model in the LoRA's Civitai catalogue ("LTXV 2.3");
``name``
    its Civitai model or version name, its file name or its folder
    ("Petite.LD.LTX2.3", "ltx-2.5", "ltx23_style");
``file``
    the metadata in its safetensors header, read only for a LoRA none of
    the others place.

A text naming both releases places it in neither: "for LTX 2.3 and 2.5" is no
answer to which one.
"""

from __future__ import annotations

import os
import re
from typing import Callable, Iterable

V23 = "2.3"
V25 = "2.5"
VERSIONS = (V23, V25)
UNKNOWN = ""

#: "LTX" (or "LTXV", "LTX-Video"), then 2, then the release: 2.3, 2-3, 2_3, 23.
#: Not inside a longer word or number -- "ltx2-35mm" is not 2.3 -- and not a
#: "3D" or "2.5D" look, which is a style, not a release.
_RELEASE = re.compile(
    r"(?<![a-z0-9])ltx(?:[-_ ]?video)?[-_ ]?v?[-_ ]?2[._-]?([35])(?![0-9])(?!d(?:[^a-z]|$))",
    re.IGNORECASE,
)

#: WanGP's architecture for a 2.5 checkpoint ("ltx2_25_22B"); a 2.3 one is
#: "ltx2_22B".
_ARCH_25 = re.compile(r"^ltx2_?25(?![0-9])", re.IGNORECASE)
_ARCH_23 = re.compile(r"^ltx2_?(?:23(?![0-9])|22b)", re.IGNORECASE)

#: Header metadata keys worth reading: a base model, an architecture, a title.
#: Training logs and tag counts can be long and say nothing about it.
_METADATA_KEYS = ("model", "arch", "base", "title", "version", "name")
_METADATA_VALUE_LIMIT = 4000


def from_text(text) -> str:
    """The one release ``text`` names, or ``UNKNOWN``."""
    found = {match.group(1) for match in _RELEASE.finditer(str(text or ""))}
    if len(found) != 1:
        return UNKNOWN
    return "2." + found.pop()


def from_metadata(metadata: dict | None) -> str:
    """The release a safetensors header's metadata names, or ``UNKNOWN``."""
    found = set()
    for key, value in (metadata or {}).items():
        name = str(key).lower()
        if not any(word in name for word in _METADATA_KEYS):
            continue
        release = from_text(str(value)[:_METADATA_VALUE_LIMIT])
        if release:
            found.add(release)
        elif _RELEASE.search(str(value)[:_METADATA_VALUE_LIMIT]):
            return UNKNOWN
    return found.pop() if len(found) == 1 else UNKNOWN


def checkpoint_version(model_def: dict | None) -> str:
    """The release of the LTX checkpoint WanGP has loaded, where it says."""
    model_def = model_def or {}
    named = from_text(model_def.get("name", ""))
    if named:
        return named
    architecture = str(model_def.get("architecture", "") or "")
    if _ARCH_25.search(architecture):
        return V25
    if _ARCH_23.search(architecture):
        return V23
    return UNKNOWN


def detect(
    override: str = "",
    base_model: str = "",
    names: Iterable[str] = (),
    metadata: Callable[[], dict] | None = None,
) -> tuple[str, str]:
    """``(release, source)`` for one LoRA; ``(UNKNOWN, "")`` when none says.

    ``names`` go most telling first: the Civitai version name, the Civitai
    model name, the file name, its folder.  ``metadata`` is called only when
    nothing before it answers, since it reads the file.
    """
    if override in VERSIONS:
        return override, "you"
    release = from_text(base_model)
    if release:
        return release, "civitai"
    for text in names:
        release = from_text(text)
        if release:
            return release, "name"
    if metadata is not None:
        release = from_metadata(metadata())
        if release:
            return release, "file"
    return UNKNOWN, ""


class MetadataReleases:
    """The release each file's header metadata names, read once per file
    version (size and modification time) -- the panel asks on every payload."""

    def __init__(self, reader: Callable[[str], dict]):
        self._reader = reader
        self._cache: dict[str, tuple[tuple[int, float], dict]] = {}

    def metadata(self, path: str) -> dict:
        if not path:
            return {}
        try:
            stat = os.stat(path)
        except OSError:
            return {}
        stamp = (stat.st_size, stat.st_mtime)
        cached = self._cache.get(path)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        try:
            found = self._reader(path) or {}
        except Exception:
            found = {}
        self._cache[path] = (stamp, found)
        return found
