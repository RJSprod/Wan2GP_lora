"""Preview videos a browser can actually play.

A Civitai example or a preview beside a LoRA is whatever its creator uploaded:
an MP4 may hold HEVC, H.264 with 10-bit or 4:4:4 colour, MPEG-4 Part 2 or
ProRes, none of which most browsers decode.  Firefox then shows "No video with
supported format and MIME type found."; others show a black box.  The file's
name and its MIME type are right -- what is inside is not playable.

So before a video is handed to the browser, ffmpeg (which WanGP ships) is
asked what it holds.  Anything outside the small set every current browser
plays is re-encoded once to H.264, 8-bit 4:2:0, in an MP4 that starts playing
before it has fully loaded, and the copy is kept in a cache keyed by the
source's path, size and modification time.  The browser can also ask for the
converted copy when it fails to play an original this module passed.

Nothing here ever touches the original file.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass

#: Bumped whenever the converted output changes, which retires every cached copy.
CONVERT_VERSION = "play-v1"

#: Converted copies are at most this wide; previews are watched in a card.
MAX_WIDTH = 1280

#: Only the start of a long clip is converted: a preview, not an archive.
MAX_SECONDS = 60

#: A conversion taking longer than this is abandoned.
CONVERT_TIMEOUT = 300

#: The cache is trimmed, oldest first, back under this many bytes.
CACHE_BUDGET = 512 * 1024 * 1024

#: Codecs every current desktop browser decodes, per container as sniffed by
#: ``catalogue.sniff_media``.  HEVC is not here: Firefox and Chrome play it only
#: with the right graphics hardware and drivers, so it is converted too.
_SAFE_CODECS = {
    ".mp4": ("h264", "av1", "vp9"),
    ".mov": ("h264", "av1", "vp9"),
    ".webm": ("vp8", "vp9", "av1"),
}

#: 8-bit 4:2:0: the only colour layout all of those decoders take.
_SAFE_PIXELS = ("yuv420p", "yuvj420p")

_CODEC_NAMES = {
    "h264": "H.264",
    "hevc": "HEVC (H.265)",
    "h265": "HEVC (H.265)",
    "mpeg4": "MPEG-4 Part 2",
    "prores": "ProRes",
    "av1": "AV1",
    "vp8": "VP8",
    "vp9": "VP9",
    "mjpeg": "Motion JPEG",
    "dnxhd": "DNxHD",
}

_CONTAINER_NAMES = {".mkv": "an MKV file", ".webm": "a WebM file", ".mov": "a QuickTime file", ".mp4": "an MP4 file"}


@dataclass
class VideoInfo:
    """The first video stream, as ffmpeg describes it."""

    codec: str = ""
    profile: str = ""
    pixels: str = ""
    width: int = 0
    height: int = 0

    @property
    def codec_name(self) -> str:
        return _CODEC_NAMES.get(self.codec, self.codec.upper() or "an unknown codec")


def _split_top_level(text: str) -> list[str]:
    """``text`` split on commas that are not inside parentheses or brackets."""
    parts, depth, current = [], 0, []
    for char in text:
        if char in "([":
            depth += 1
        elif char in ")]" and depth:
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    parts.append("".join(current).strip())
    return parts


_STREAM_RE = re.compile(r"Stream #\d+:\d+[^:]*: Video: (.*)")
_SIZE_RE = re.compile(r"(?<![0-9a-fx])(\d{2,5})x(\d{2,5})(?![0-9])")


def parse_probe(text: str) -> VideoInfo | None:
    """The first video stream in ``ffmpeg -i`` output, or ``None``.

    ``ffmpeg -i`` is used rather than ffprobe because every ffmpeg install has
    it, including the single binary imageio-ffmpeg ships.  Its line reads::

        Stream #0:0[0x1](und): Video: hevc (Main 10) (hvc1 / 0x31637668),
            yuv420p10le(tv, bt2020nc), 1280x720 [SAR 1:1 DAR 16:9], 24 fps ...
    """
    for line in str(text or "").splitlines():
        match = _STREAM_RE.search(line)
        if not match:
            continue
        parts = _split_top_level(match.group(1))
        head = parts[0].split()
        codec = head[0].lower() if head else ""
        profile_match = re.match(r"\S+\s+\(([^)]*)\)", parts[0])
        profile = profile_match.group(1) if profile_match and "/" not in profile_match.group(1) else ""
        pixels = parts[1].split("(", 1)[0].strip().lower() if len(parts) > 1 else ""
        width = height = 0
        for part in parts[2:]:
            size = _SIZE_RE.search(part)
            if size:
                width, height = int(size.group(1)), int(size.group(2))
                break
        return VideoInfo(codec=codec, profile=profile, pixels=pixels, width=width, height=height)
    return None


def unplayable_reason(info: VideoInfo | None, container: str) -> str:
    """Why a browser cannot play this, in words; ``""`` when it can.

    ``container`` is the sniffed extension (``.mp4``, ``.mov``, ``.webm``,
    ``.mkv``).  Without an ``info`` nothing is known, so nothing is claimed.
    """
    if info is None:
        return ""
    container = str(container or "").lower()
    safe = _SAFE_CODECS.get(container)
    if safe is None:
        return f"{_CONTAINER_NAMES.get(container, 'this kind of file')}, which browsers do not open"
    if info.codec not in safe:
        if info.codec in ("hevc", "h265"):
            return "HEVC (H.265), which most browsers cannot play"
        return f"{info.codec_name}, which browsers cannot play"
    if info.pixels and info.pixels not in _SAFE_PIXELS:
        return f"{info.codec_name} with {_colour(info.pixels)}, which browsers cannot play"
    if info.codec == "h264" and any(mark in info.profile for mark in ("4:4:4", "4:2:2", "10", "Intra")):
        # Lossless H.264 (crf 0) is High 4:4:4 Predictive even in 4:2:0 colour.
        return f"H.264 in its {info.profile} profile, which browsers cannot play"
    return ""


def _colour(pixels: str) -> str:
    """``yuv444p10le`` as words: ``10-bit 4:4:4 colour``."""
    depth = re.search(r"p(9|10|12|14|16)", pixels)
    layout = next((words for key, words in (("444", "4:4:4"), ("422", "4:2:2"), ("420", "4:2:0"))
                   if key in pixels), "")
    if pixels.startswith(("rgb", "bgr", "gbr", "argb", "abgr")):
        layout = "RGB"
    elif pixels.startswith("yuva"):
        layout = (layout + " colour with transparency").strip()
        return f"{depth.group(1)}-bit {layout}" if depth else layout
    named = " ".join(part for part in ((depth.group(1) + "-bit") if depth else "", layout) if part)
    return f"{named} colour" if named else f"{pixels} colour"


_FFMPEG: list[str] = []


def find_ffmpeg() -> str:
    """The ffmpeg WanGP uses, or ``""`` when there is none.

    WanGP puts its own copy in ``FFMPEG_BINARY`` and on ``PATH``; imageio-ffmpeg,
    one of its requirements, carries another.
    """
    if _FFMPEG:
        return _FFMPEG[0]
    found = ""
    candidate = os.environ.get("FFMPEG_BINARY", "")
    if candidate and os.path.isfile(candidate):
        found = candidate
    if not found:
        found = shutil.which("ffmpeg") or ""
    if not found:
        try:
            import imageio_ffmpeg  # type: ignore

            found = imageio_ffmpeg.get_ffmpeg_exe() or ""
        except Exception:
            found = ""
    _FFMPEG.append(found)
    return found


def _run(command: list[str], timeout: float) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def probe(path: str, ffmpeg: str) -> VideoInfo | None:
    """What ``path`` holds, asked of ``ffmpeg``; ``None`` when it cannot say."""
    if not ffmpeg:
        return None
    result = _run([ffmpeg, "-hide_banner", "-nostdin", "-i", path], timeout=30)
    if result is None:
        return None
    # With no output file ffmpeg exits with an error; the description is still there.
    return parse_probe(result.stderr)


#: Square pixels, at most MAX_WIDTH wide, both sides even (H.264 4:2:0 needs it).
_SCALE = (
    f"scale=w='trunc(min({MAX_WIDTH},iw*sar)/2)*2':h='trunc(ow/(iw*sar)*ih/2)*2':flags=bicubic,"
    "setsar=1,format=yuv420p"
)


def convert_command(ffmpeg: str, source: str, target: str) -> list[str]:
    return [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-y",
        "-i", source,
        "-map", "0:v:0", "-map", "0:a:0?",
        "-t", str(MAX_SECONDS),
        "-vf", _SCALE,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-profile:v", "high",
        "-c:a", "aac", "-b:a", "128k", "-ac", "2",
        "-movflags", "+faststart",
        "-f", "mp4",
        target,
    ]


class PlayableVideos:
    """Converted copies of preview videos, made on demand and cached."""

    def __init__(self, cache_dir: str, ffmpeg: str | None = None):
        self.cache_dir = cache_dir
        self._ffmpeg = ffmpeg
        self._lock = threading.Lock()
        self._busy: dict[str, threading.Lock] = {}
        self._infos: dict[tuple, VideoInfo | None] = {}

    @property
    def ffmpeg(self) -> str:
        if self._ffmpeg is None:
            self._ffmpeg = find_ffmpeg()
        return self._ffmpeg

    @staticmethod
    def _identity(path: str) -> tuple:
        stat = os.stat(path)
        return (os.path.abspath(path), stat.st_size, stat.st_mtime_ns)

    def info(self, path: str) -> VideoInfo | None:
        """What ``path`` holds, remembered while the file is unchanged."""
        try:
            identity = self._identity(path)
        except OSError:
            return None
        if identity not in self._infos:
            self._infos[identity] = probe(path, self.ffmpeg)
        return self._infos[identity]

    def cached_path(self, path: str) -> str:
        identity = self._identity(path)
        raw = f"{CONVERT_VERSION}|{identity[0]}|{identity[1]}|{identity[2]}"
        key = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return os.path.join(self.cache_dir, f"{key}.mp4")

    def convert(self, path: str) -> tuple[str, str]:
        """``(converted_path, "")``, or ``("", why_not)``."""
        if not self.ffmpeg:
            return "", "ffmpeg was not found to convert it"
        try:
            target = self.cached_path(path)
        except OSError as error:
            return "", f"the video could not be read ({error.strerror or error})"

        with self._lock:
            busy = self._busy.setdefault(target, threading.Lock())
        with busy:
            if os.path.isfile(target):
                _touch(target)
                return target, ""
            try:
                os.makedirs(self.cache_dir, exist_ok=True)
            except OSError as error:
                return "", f"the video cache could not be created ({error.strerror or error})"
            partial = target + ".part"
            result = _run(convert_command(self.ffmpeg, path, partial), timeout=CONVERT_TIMEOUT)
            if result is None or result.returncode != 0 or not os.path.isfile(partial):
                _remove(partial)
                detail = ""
                if result is not None:
                    lines = [line.strip() for line in (result.stderr or "").splitlines() if line.strip()]
                    detail = f": {lines[-1]}" if lines else ""
                elif os.path.isfile(self.ffmpeg):
                    detail = ": it took too long or could not start"
                return "", f"ffmpeg could not convert it{detail}"
            try:
                os.replace(partial, target)
            except OSError as error:
                _remove(partial)
                return "", f"the converted copy could not be saved ({error.strerror or error})"
        self.prune()
        return target, ""

    def prune(self, budget: int = CACHE_BUDGET) -> int:
        """Delete the least recently used copies until the cache fits ``budget``."""
        try:
            names = [name for name in os.listdir(self.cache_dir) if name.endswith(".mp4")]
        except OSError:
            return 0
        files = []
        for name in names:
            full = os.path.join(self.cache_dir, name)
            try:
                stat = os.stat(full)
            except OSError:
                continue
            files.append((stat.st_mtime, stat.st_size, full))
        total = sum(size for _, size, _ in files)
        removed = 0
        for _, size, full in sorted(files):
            if total <= budget:
                break
            if _remove(full):
                total -= size
                removed += 1
        return removed


def _touch(path: str) -> None:
    try:
        os.utime(path, None)
    except OSError:
        pass


def _remove(path: str) -> bool:
    try:
        os.remove(path)
        return True
    except OSError:
        return False
