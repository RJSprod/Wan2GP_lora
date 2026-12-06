"""Preview videos in formats a browser cannot play are converted to H.264.

The parsing and the rules run anywhere.  The conversions need an ffmpeg with
libx264 (and libx265 to make an HEVC clip to convert), and skip without one.
"""

import os
import shutil
import subprocess

import pytest

from lora_browser import catalogue as cat
from lora_browser import playable_video as pv

MEDIA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "media")
TINY_H264 = os.path.join(MEDIA, "tiny_h264.mp4")

FFMPEG = shutil.which("ffmpeg") or ""


def _encoders() -> str:
    if not FFMPEG:
        return ""
    try:
        return subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True,
                              text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


ENCODERS = _encoders()
needs_x264 = pytest.mark.skipif("libx264" not in ENCODERS, reason="needs ffmpeg with libx264")
needs_x265 = pytest.mark.skipif("libx265" not in ENCODERS or "libx264" not in ENCODERS,
                                reason="needs ffmpeg with libx264 and libx265")


def clip(path, codec="libx264", pixels="yuv420p", size="320x240", seconds=1, extra=()):
    """A short test-pattern clip, as a creator might have uploaded it."""
    command = [FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=8",
               "-t", str(seconds), "-c:v", codec, "-pix_fmt", pixels, *extra]
    if codec == "libx265":
        command += ["-x265-params", "log-level=error"]
    subprocess.run(command + [str(path)], check=True, timeout=120)
    return str(path)


# ---------------------------------------------------------------- parsing

HEVC_LINE = ("  Stream #0:0[0x1](und): Video: hevc (Main 10) (hvc1 / 0x31637668), "
             "yuv420p10le(tv, bt2020nc/bt2020/smpte2084), 3840x2160 [SAR 1:1 DAR 16:9], 24 fps")
H264_LINE = ("  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), "
             "yuv420p(progressive), 1280x720 [SAR 1:1 DAR 16:9], 2000 kb/s, 16 fps")


class TestParse:
    def test_reads_codec_profile_colour_and_size(self):
        info = pv.parse_probe("Input #0, mov,mp4\n" + HEVC_LINE)
        assert (info.codec, info.profile, info.pixels, info.width, info.height) == (
            "hevc", "Main 10", "yuv420p10le", 3840, 2160)

    def test_a_codec_without_a_profile(self):
        info = pv.parse_probe("Stream #0:0: Video: h264 (avc1 / 0x31637661), yuv420p, 640x480, 24 fps")
        assert (info.codec, info.profile, info.pixels, info.width) == ("h264", "", "yuv420p", 640)

    def test_matroska_streams_have_no_id_in_brackets(self):
        info = pv.parse_probe("  Stream #0:0: Video: vp9 (Profile 1), gbrp(pc, gbr/unknown/unknown), 320x240, SAR 1:1")
        assert (info.codec, info.pixels, info.width, info.height) == ("vp9", "gbrp", 320, 240)

    def test_the_first_video_stream_is_the_one_described(self):
        text = "  Stream #0:0: Audio: aac (LC), 44100 Hz\n" + H264_LINE + "\n" + HEVC_LINE
        assert pv.parse_probe(text).codec == "h264"

    @pytest.mark.parametrize("text", ["", "garbage: Invalid data found when processing input",
                                      "  Stream #0:0: Audio: aac (LC), 44100 Hz, stereo"])
    def test_nothing_to_describe_is_none(self, text):
        assert pv.parse_probe(text) is None


# ---------------------------------------------------------------- the rules

def info(codec, pixels="yuv420p", profile=""):
    return pv.VideoInfo(codec=codec, profile=profile, pixels=pixels, width=320, height=240)


class TestWhatABrowserPlays:
    @pytest.mark.parametrize("described, container", [
        (info("h264", profile="High"), ".mp4"),
        (info("h264", "yuvj420p", "Main"), ".mp4"),
        (info("h264", profile="Constrained Baseline"), ".mov"),
        (info("av1"), ".mp4"),
        (info("vp9", profile="Profile 0"), ".webm"),
        (info("vp8"), ".webm"),
    ])
    def test_these_are_sent_as_they_are(self, described, container):
        assert pv.unplayable_reason(described, container) == ""

    @pytest.mark.parametrize("described, container, words", [
        (info("hevc", profile="Main"), ".mp4", "HEVC (H.265)"),
        (info("h264", "yuv444p", "High 4:4:4 Predictive"), ".mp4", "4:4:4 colour"),
        (info("h264", "yuv420p10le", "High 10"), ".mp4", "10-bit 4:2:0 colour"),
        (info("h264", "yuv420p", "High 4:4:4 Predictive"), ".mp4", "High 4:4:4 Predictive profile"),
        (info("mpeg4", profile="Simple Profile"), ".mp4", "MPEG-4 Part 2"),
        (info("prores", "yuv422p10le", "HQ"), ".mov", "ProRes"),
        (info("vp9", "gbrp", "Profile 1"), ".webm", "RGB colour"),
        (info("h264", profile="High"), ".webm", "H.264"),
        (info("h264", profile="High"), ".mkv", "an MKV file"),
    ])
    def test_these_are_converted_and_say_why(self, described, container, words):
        assert words in pv.unplayable_reason(described, container)

    def test_what_cannot_be_read_is_left_alone(self):
        assert pv.unplayable_reason(None, ".mp4") == ""

    @pytest.mark.parametrize("pixels, words", [
        ("yuv420p10le", "10-bit 4:2:0 colour"), ("yuv422p10le", "10-bit 4:2:2 colour"),
        ("yuv444p12le", "12-bit 4:4:4 colour"), ("gbrp", "RGB colour"),
        ("yuva420p", "4:2:0 colour with transparency"), ("nv12", "nv12 colour"),
    ])
    def test_colour_layouts_in_words(self, pixels, words):
        assert pv._colour(pixels) == words


class TestFindingFfmpeg:
    def test_wangps_own_copy_comes_first(self, tmp_path, monkeypatch):
        own = tmp_path / "ffmpeg.exe"
        own.write_bytes(b"")
        monkeypatch.setattr(pv, "_FFMPEG", [])
        monkeypatch.setenv("FFMPEG_BINARY", str(own))
        assert pv.find_ffmpeg() == str(own)

    def test_with_no_ffmpeg_nothing_is_converted_and_it_says_so(self, tmp_path):
        videos = pv.PlayableVideos(str(tmp_path / "cache"), ffmpeg="")
        assert videos.info(TINY_H264) is None
        converted, why = videos.convert(TINY_H264)
        assert converted == "" and "ffmpeg was not found" in why
        assert not (tmp_path / "cache").exists()


class TestCache:
    def test_the_cache_keeps_to_its_budget_oldest_first(self, tmp_path):
        cache = tmp_path / "cache"
        cache.mkdir()
        for age, name in enumerate(("old.mp4", "mid.mp4", "new.mp4")):
            path = cache / name
            path.write_bytes(b"\x00" * 1000)
            os.utime(path, (1000 + age, 1000 + age))
        videos = pv.PlayableVideos(str(cache), ffmpeg="")
        assert videos.prune(budget=2000) == 1
        assert sorted(os.listdir(cache)) == ["mid.mp4", "new.mp4"]


# ---------------------------------------------------------------- converting

@needs_x265
class TestConverting:
    def test_hevc_becomes_h264_a_browser_plays(self, tmp_path):
        source = clip(tmp_path / "001.mp4", "libx265")
        videos = pv.PlayableVideos(str(tmp_path / "cache"), ffmpeg=FFMPEG)
        before = videos.info(source)
        assert "HEVC" in pv.unplayable_reason(before, ".mp4")

        converted, why = videos.convert(source)
        assert why == ""
        assert converted.startswith(str(tmp_path / "cache"))
        after = videos.info(converted)
        assert (after.codec, after.pixels, after.width, after.height) == ("h264", "yuv420p", 320, 240)
        assert pv.unplayable_reason(after, cat.sniff_media(open(converted, "rb").read(64))[1]) == ""
        # The original is untouched.
        assert videos.info(source).codec == "hevc"

    def test_a_converted_copy_is_made_once(self, tmp_path, monkeypatch):
        source = clip(tmp_path / "001.mp4", "libx265")
        videos = pv.PlayableVideos(str(tmp_path / "cache"), ffmpeg=FFMPEG)
        first, _ = videos.convert(source)
        runs = []
        monkeypatch.setattr(pv, "_run", lambda command, timeout: runs.append(command))
        second, why = videos.convert(source)
        assert (second, why, runs) == (first, "", [])

    def test_a_changed_source_is_converted_again(self, tmp_path):
        source = clip(tmp_path / "001.mp4", "libx265")
        videos = pv.PlayableVideos(str(tmp_path / "cache"), ffmpeg=FFMPEG)
        first, _ = videos.convert(source)
        clip(tmp_path / "001.mp4", "libx265", size="160x120")
        os.utime(source, ns=(os.stat(first).st_mtime_ns + 10**9,) * 2)
        second, _ = videos.convert(source)
        assert second != first and videos.info(second).width == 160

    @needs_x264
    def test_large_odd_and_non_square_pictures_come_out_even_and_square(self, tmp_path):
        videos = pv.PlayableVideos(str(tmp_path / "cache"), ffmpeg=FFMPEG)
        wide = clip(tmp_path / "wide.mp4", "libx264", "yuv444p", size="1920x1080")
        odd = clip(tmp_path / "odd.mp4", "libx264", "yuv444p", size="321x241")
        stretched = clip(tmp_path / "sar.mp4", "libx265", size="720x480", extra=("-vf", "setsar=32/27"))
        sizes = [(found.width, found.height) for found in
                 (videos.info(videos.convert(path)[0]) for path in (wide, odd, stretched))]
        assert sizes[0] == (1280, 720)
        assert sizes[1] == (320, 240)
        # 720 stored pixels 32/27 wide each: 853 shown, so 852 x 480-ish.
        assert sizes[2][0] == 852 and abs(sizes[2][1] - 480) <= 2

    def test_what_ffmpeg_cannot_read_reports_why(self, tmp_path):
        broken = tmp_path / "001.mp4"
        broken.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
        videos = pv.PlayableVideos(str(tmp_path / "cache"), ffmpeg=FFMPEG)
        assert videos.info(str(broken)) is None
        converted, why = videos.convert(str(broken))
        assert converted == "" and why.startswith("ffmpeg could not convert it")
        assert [name for name in os.listdir(tmp_path / "cache") if name.endswith(".part")] == []
