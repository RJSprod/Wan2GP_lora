"""Which LTX release a LoRA was made for, and the panel's filter by it."""

import json

import pytest

from lora_browser import lora_files as lf
from lora_browser import ltx_version as lv
from lora_browser.metadata_store import MetadataStore
from tests.lora_fixtures import write_lora
from tests.test_plugin_bridge import H3_MODEL_DEF, plugin_module

# ------------------------------------------------------------------ text


@pytest.mark.parametrize("text, release", [
    ("LTXV 2.3", "2.3"),
    ("LTXV 2.5", "2.5"),
    ("LTX-Video 2.3", "2.3"),
    ("v1.0 LTX-2.3", "2.3"),
    ("Petite.LD.LTX2.3.safetensors", "2.3"),
    ("ltx23_style.safetensors", "2.3"),
    ("ltx-2.5-camera", "2.5"),
    ("LTX_2_5", "2.5"),
    ("LTX 2.3 22B", "2.3"),
    ("ltx2.5dev", "2.5"),
])
def test_a_release_named_in_text(text, release):
    assert lv.from_text(text) == release


@pytest.mark.parametrize("text", [
    "", "LTXV2", "LTXV", "LTX-2", "Wan 2.2",
    # A look, not a release; a lens; a step count; part of a longer word.
    "ltx2-3d-look", "ltx 2.5D anime", "ltx2-35mm", "ltx2_5000steps", "saltx2.3",
    # Both: no answer to which.
    "for LTX 2.3 and LTX 2.5",
    # A version of the LoRA, not of LTX.
    "my_lora_v2.3",
])
def test_no_release_named(text):
    assert lv.from_text(text) == ""


def test_metadata_names_a_release_in_a_key_about_the_model():
    assert lv.from_metadata({"modelspec.architecture": "ltx-video-2.5/lora"}) == "2.5"
    assert lv.from_metadata({"ss_base_model_version": "ltx2.3", "format": "pt"}) == "2.3"
    # A key about something else is not read: a caption naming a release
    # says nothing about what the LoRA was trained on.
    assert lv.from_metadata({"ss_tag_frequency": "ltx2.5 ltx2.5"}) == ""
    # Two keys naming two releases, or one naming both: neither.
    assert lv.from_metadata({"base_model": "ltx2.3", "model_name": "ltx 2.5"}) == ""
    assert lv.from_metadata({"base_model": "LTX 2.3 or LTX 2.5"}) == ""
    assert lv.from_metadata({}) == "" and lv.from_metadata(None) == ""


def test_the_checkpoint_s_release():
    assert lv.checkpoint_version({"architecture": "ltx2_22B", "ltx2_22B_class": True}) == "2.3"
    assert lv.checkpoint_version({"architecture": "ltx2_25_22B", "ltx2_22B_class": True}) == "2.5"
    # Its name, where it has one, says first.
    assert lv.checkpoint_version({"name": "LTX-2.5 Distilled 22B", "architecture": "ltx2_22B"}) == "2.5"
    assert lv.checkpoint_version({"architecture": "joyai_echo"}) == ""
    assert lv.checkpoint_version(None) == ""


# ------------------------------------------------------------------ sources


def test_the_first_source_that_answers_wins():
    read = []

    def metadata():
        read.append(1)
        return {"base_model": "ltx2.5"}

    assert lv.detect("2.5", "LTXV 2.3", ["ltx2.3"], metadata) == ("2.5", "you")
    assert lv.detect("", "LTXV 2.3", ["ltx2.5"], metadata) == ("2.3", "civitai")
    # A base model naming no release (LTX-2 itself) leaves it to the names.
    assert lv.detect("", "LTXV2", ["", "Camera LTX 2.5", "cam.safetensors"], metadata) == ("2.5", "name")
    assert read == []
    assert lv.detect("", "", ["cam.safetensors", ""], metadata) == ("2.5", "file")
    assert read == [1]
    assert lv.detect("", "", ["cam.safetensors"], lambda: {}) == ("", "")
    # A mark that is no release is no mark.
    assert lv.detect("3.0", "", ["ltx2.3"]) == ("2.3", "name")


def test_header_metadata_is_read_once_per_file_version(tmp_path):
    path = tmp_path / "a.safetensors"
    write_lora(path, [("x.lora_A.weight", "F32", [[1.0]])], {"base_model": "ltx2.3"})
    calls = []

    def reader(where):
        calls.append(where)
        return lf.read_metadata(where)

    releases = lv.MetadataReleases(reader)
    assert releases.metadata(str(path)) == {"base_model": "ltx2.3"}
    assert releases.metadata(str(path)) == {"base_model": "ltx2.3"}
    assert len(calls) == 1
    write_lora(path, [("x.lora_A.weight", "F32", [[1.0, 2.0]])], {"base_model": "ltx2.5"})
    import os
    os.utime(path, (1, 1))
    assert releases.metadata(str(path)) == {"base_model": "ltx2.5"}
    assert releases.metadata(str(tmp_path / "gone.safetensors")) == {}


# ------------------------------------------------------------------ header metadata


def _tensors(count):
    return [(f"diffusion_model.transformer_blocks.{index}.attn1.to_q.lora_A.weight", "F32", [[0.0] * 4])
            for index in range(count)]


def test_metadata_is_read_from_the_front_of_a_header(tmp_path):
    path = tmp_path / "front.safetensors"
    write_lora(path, _tensors(3), {"modelspec.title": "Cam LTX-2.5", "ss_network_dim": "16"})
    assert lf.read_metadata(str(path)) == {"modelspec.title": "Cam LTX-2.5", "ss_network_dim": "16"}


def test_metadata_at_the_end_of_a_long_header_is_found(tmp_path):
    # The plugin's own writer puts it last; a header longer than one chunk
    # is read at both ends, never in full.
    path = tmp_path / "end.safetensors"
    writer = lf.StreamWriter(str(path), [(f"t{index}", "F32", (1,)) for index in range(400)],
                             {"base_model": "ltx2.3"})
    for index in range(400):
        writer.write(f"t{index}", b"\x00" * 4)
    writer.close()
    assert lf.read_metadata(str(path), chunk=2048) == {"base_model": "ltx2.3"}


@pytest.mark.parametrize("content", [b"", b"short", (5).to_bytes(8, "little") + b"{}",
                                     (40).to_bytes(8, "little") + b'{"__metadata__": {"a": ' + b" " * 30])
def test_a_file_with_no_readable_metadata_has_none(tmp_path, content):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(content)
    assert lf.read_metadata(str(path)) == {}
    assert lf.read_metadata(str(tmp_path / "missing.safetensors")) == {}


def test_a_file_without_metadata_has_none(tmp_path):
    path = tmp_path / "plain.safetensors"
    write_lora(path, _tensors(2))
    assert lf.read_metadata(str(path)) == {}


# ------------------------------------------------------------------ the store


def test_the_filter_and_the_marks_are_kept(tmp_path):
    path = str(tmp_path / "store.json")
    store = MetadataStore(path)
    assert store.ltx_filter == "all"
    assert store.set_ltx_filter("2.5") == "2.5"
    assert store.set_ltx_filter("nonsense") == "all"
    store.set_ltx_filter("unknown")
    assert store.set_ltx_version("sub/a.safetensors", "2.3") == "2.3"
    assert store.set_ltx_version("b.safetensors", "4.0") == ""
    assert store.ltx_versions() == {"sub/a.safetensors": "2.3"}

    again = MetadataStore(path)
    again.load()
    assert again.ltx_filter == "unknown"
    assert again.ltx_version("sub/a.safetensors") == "2.3"
    # Cleared, it is gone.
    again.set_ltx_version("sub/a.safetensors", "")
    assert again.ltx_versions() == {}
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle)["ltx_versions"] == {}


# ------------------------------------------------------------------ through the plugin

LTX23 = {"architecture": "ltx2_22B", "ltx2_pipeline": "distilled", "guidance_max_phases": 2,
         "visible_phases": 0, "lock_inference_steps": True, "ltx2_22B_class": True}
LTX25 = {"architecture": "ltx2_25_22B", "guidance_max_phases": 2, "visible_phases": 1,
         "ltx2_22B_class": True}
LORAS = ["camera.safetensors", "Petite.LD.LTX2.3.safetensors", "ltx25/zoom.safetensors",
         "meta.safetensors", "plain.safetensors"]


@pytest.fixture
def plugin(tmp_path):
    loras = tmp_path / "loras"
    (loras / "ltx25").mkdir(parents=True)
    (loras / "camera").mkdir()
    (loras / "camera" / "summary.txt").write_text(
        "Civitai model name: Camera Orbit\nBase model: LTXV 2.5\n", encoding="utf-8")
    for name in LORAS:
        write_lora(loras / name, _tensors(1),
                   {"modelspec.architecture": "ltx-2.3-22b"} if name == "meta.safetensors" else None)
    instance = plugin_module.LoraBrowserPlugin()
    instance.server_config_filename = str(tmp_path / "wgp_config.json")
    instance.get_state_model_type = lambda state: state.get("model_type", "")
    defs = {"ltx2_22B_distilled": LTX23, "ltx2_25_dev": LTX25, "minimax_h3": H3_MODEL_DEF}
    instance.get_model_def = lambda model_type: defs.get(model_type, {})
    instance.get_lora_dir = lambda model_type: str(loras)
    instance._init_stores()
    return instance


def payload(plugin, model_type="ltx2_22B_distilled"):
    state = {"model_type": model_type, "loras": list(LORAS)}
    return json.loads(plugin._build_payload(plugin._instance("t"), state, [], "", 2))


def act(plugin, action, model_type="ltx2_22B_distilled"):
    state = {"model_type": model_type, "loras": list(LORAS)}
    _, mults, text = plugin._apply_action(plugin._instance("t"), json.dumps(action), state, [], "", 2)
    assert "value" not in mults                     # nothing native changes
    return json.loads(text)


def releases(answer):
    return {item["id"]: (item["ltx_version"], item["ltx_source"]) for item in answer["items"]}


def test_each_tile_carries_its_release_and_what_says_so(plugin):
    answer = payload(plugin)
    assert releases(answer) == {
        "camera.safetensors": ("2.5", "civitai"),
        "Petite.LD.LTX2.3.safetensors": ("2.3", "name"),
        "ltx25/zoom.safetensors": ("2.5", "name"),
        "meta.safetensors": ("2.3", "file"),
        "plain.safetensors": ("", ""),
    }
    assert answer["ltx"] == {"checkpoint": "2.3", "filter": "all"}
    assert payload(plugin, "ltx2_25_dev")["ltx"]["checkpoint"] == "2.5"


def test_other_models_have_no_filter(plugin):
    answer = payload(plugin, "minimax_h3")
    assert answer["ltx"] is None
    assert all("ltx_version" not in item for item in answer["items"])


def test_a_lora_marked_by_hand_and_given_back(plugin):
    answer = act(plugin, {"type": "ltx_version", "id": "plain.safetensors", "value": "2.5"})
    assert releases(answer)["plain.safetensors"] == ("2.5", "you")
    # A mark wins over what Civitai says, and holds on the other checkpoint.
    act(plugin, {"type": "ltx_version", "id": "camera.safetensors", "value": "2.3"})
    assert releases(payload(plugin, "ltx2_25_dev"))["camera.safetensors"] == ("2.3", "you")
    answer = act(plugin, {"type": "ltx_version", "id": "camera.safetensors", "value": ""})
    assert releases(answer)["camera.safetensors"] == ("2.5", "civitai")
    # No path outside the folder is ever stored.
    act(plugin, {"type": "ltx_version", "id": "../../etc/passwd", "value": "2.3"})
    assert all(".." not in key for key in plugin._metadata.ltx_versions())


def test_the_filter_is_remembered(plugin):
    assert act(plugin, {"type": "ltx_filter", "value": "unknown"})["ltx"]["filter"] == "unknown"
    assert payload(plugin, "ltx2_25_dev")["ltx"]["filter"] == "unknown"
    assert act(plugin, {"type": "ltx_filter", "value": "3.0"})["ltx"]["filter"] == "all"
