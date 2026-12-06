"""End-to-end checks of the JSON bridge in plugin.py.

WanGP and Gradio are not importable in a test environment, so both are stubbed
with just enough surface for the payload/action functions.  The UI construction
in ``_build_panel`` is not exercised here -- that needs a real Gradio -- but
every function that moves state between the browser and WanGP is.
"""

import base64
import importlib.util
import json
import os
import shutil
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = "wan2gp_lora_browser_under_test"


def _install_stubs():
    """Minimal stand-ins for the two imports plugin.py makes at module level."""
    if "gradio" not in sys.modules:
        gradio = types.ModuleType("gradio")

        class _Update(dict):
            pass

        gradio.update = lambda **kwargs: _Update(kwargs)
        gradio.Info = lambda *args, **kwargs: None
        gradio.Warning = lambda *args, **kwargs: None
        sys.modules["gradio"] = gradio

    if "shared.utils.plugins" not in sys.modules:
        shared = sys.modules.setdefault("shared", types.ModuleType("shared"))
        utils = sys.modules.setdefault("shared.utils", types.ModuleType("shared.utils"))
        plugins = types.ModuleType("shared.utils.plugins")

        class WAN2GPPlugin:
            def __init__(self):
                self.name = ""
                self.version = "1.0.0"
                self.description = ""
                self.type = ["app"]
                self._component_requests = []
                self._global_requests = []
                self._insert_after_requests = []

            def request_component(self, component_id):
                self._component_requests.append(component_id)

            def request_global(self, global_name):
                self._global_requests.append(global_name)

            def insert_after(self, target_component_id, new_component_constructor):
                self._insert_after_requests.append((target_component_id, new_component_constructor))

        plugins.WAN2GPPlugin = WAN2GPPlugin
        shared.utils = utils
        utils.plugins = plugins
        sys.modules["shared.utils.plugins"] = plugins


def _load_plugin_module():
    _install_stubs()
    if PACKAGE + ".plugin" in sys.modules:
        return sys.modules[PACKAGE + ".plugin"]
    spec = importlib.util.spec_from_file_location(
        PACKAGE, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = package
    spec.loader.exec_module(package)
    return importlib.import_module(PACKAGE + ".plugin")


plugin_module = _load_plugin_module()
pv = plugin_module.pv

from . import test_playable_video as pv_tests  # noqa: E402

# MiniMax H3 as its handler defines it: two multiplier phases in every guidance
# mode, and a phase 2 that is a pass of its own, run for "Phase 2 Steps".
H3_MODEL_DEF = {
    "guidance_max_phases": 2,
    "lora_multiplier_phases": 2,
    "phase_2_spatial_tiling": True,
    "inference_steps2": True,
}
#: Phases cut from one run at a switch step (Wan 2.2, say).
SWITCHED_MODEL_DEF = {"guidance_max_phases": 3, "lora_multiplier_phases": 2}
LORAS = ["a.safetensors", "b.safetensors", "sub/c.safetensors"]


@pytest.fixture
def plugin(tmp_path):
    """A plugin wired to a fake WanGP with a MiniMax-H3-shaped model."""
    instance = plugin_module.LoraBrowserPlugin()
    instance.server_config_filename = str(tmp_path / "wgp_config.json")
    instance.get_state_model_type = lambda state: state.get("model_type", "")
    instance.get_model_def = lambda model_type: H3_MODEL_DEF
    instance.get_lora_dir = lambda model_type: str(tmp_path / "loras")
    instance._init_stores()
    return instance


@pytest.fixture
def state():
    return {"model_type": "minimax_h3", "loras": list(LORAS)}


def payload_of(plugin, state, selected, multipliers, guidance=2, steps=None, sampler=None, steps2=None):
    instance = plugin._instance("test")
    return json.loads(
        plugin._build_payload(instance, state, selected, multipliers, guidance, steps, sampler, steps2)
    )


def act(plugin, action, state, selected, multipliers, guidance=2, steps=None, sampler=None, steps2=None):
    instance = plugin._instance("test")
    choices, mults, payload = plugin._apply_action(
        instance, json.dumps(action), state, selected, multipliers, guidance, steps, sampler, steps2
    )
    return choices, mults, json.loads(payload)


def row_of(payload, lora_id):
    return next(row for row in payload["active"] if row["id"] == lora_id)


# Step schedules only exist in One Phase guidance, so the schedule suites drive
# the bridge there unless a test is specifically about another mode.
def sact(plugin, action, state, selected, multipliers, guidance=1, steps=None):
    return act(plugin, action, state, selected, multipliers, guidance, steps)


def spayload(plugin, state, selected, multipliers, guidance=1, steps=None):
    return payload_of(plugin, state, selected, multipliers, guidance, steps)


class _FakeCivitai:
    """Stands in for urlopen inside lora_browser.civitai."""

    VERSION = {
        "id": 9001, "modelId": 4242, "name": "v1", "baseModel": "LTXV 2.3",
        "trainedWords": ["trigger"],
        "images": [{
            "url": "https://image.civitai.com/x/1.jpeg", "type": "image",
            "meta": {"prompt": "a quiet street"},
        }],
    }
    MODEL = {"id": 4242, "name": "Live Wallpaper Style", "creator": {"username": "NRDX"}}

    class _Response:
        def __init__(self, body, content_type):
            self._body = body
            self.headers = {"Content-Type": content_type}

        def read(self, amount=None):
            body, self._body = self._body, b""
            return body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def __call__(self, request, timeout=None):
        url = request.full_url
        if "by-hash" in url:
            return self._Response(json.dumps(self.VERSION).encode(), "application/json")
        if "/models/" in url:
            return self._Response(json.dumps(self.MODEL).encode(), "application/json")
        return self._Response(b"\xff\xd8\xff", "image/jpeg")


def serve(plugin, request, state, state_value=None):
    instance = plugin._instance("test")
    return json.loads(plugin._serve_media(instance, json.dumps(request), state))


class TestSetup:
    def test_requests_the_components_it_bridges(self):
        instance = plugin_module.LoraBrowserPlugin()
        instance.setup_ui()
        for name in ("loras_choices", "loras_multipliers", "guidance_phases", "state", "main"):
            assert name in instance._component_requests
        # Optional, but what decides how long each stage's schedule is.
        for name in ("num_inference_steps", "sample_solver", "num_inference_steps2"):
            assert name in instance._component_requests

    def test_declares_itself_an_extension(self):
        assert plugin_module.LoraBrowserPlugin().type == ["extension"]

    def test_injects_after_the_native_multiplier_box(self, plugin):
        components = {
            "loras_choices": types.SimpleNamespace(elem_id=None),
            "loras_multipliers": types.SimpleNamespace(elem_id=None, _id=7),
            "state": object(),
            "main": object(),
        }
        plugin.post_ui_setup(components)
        assert plugin._insert_after_requests[0][0] == "loras_multipliers"

    def test_missing_components_leave_the_native_ui_alone(self, plugin):
        plugin.post_ui_setup({"loras_choices": object()})
        assert plugin._insert_after_requests == []


class TestPayload:
    def test_inventory_comes_from_wangp_not_from_a_disk_scan(self, plugin, state):
        payload = payload_of(plugin, state, [], "")
        assert [item["id"] for item in payload["items"]] == LORAS

    def test_selection_and_strengths_are_reflected(self, plugin, state):
        payload = payload_of(plugin, state, ["a.safetensors"], "0.8;0.4")
        item = next(item for item in payload["items"] if item["id"] == "a.safetensors")
        assert item["active"] is True
        assert payload["active"][0]["phase_values"] == [0.8, 0.4]

    def test_one_phase_mode_shows_a_single_control(self, plugin, state):
        payload = payload_of(plugin, state, ["a.safetensors"], "0.8;0.4", guidance=1)
        assert payload["phases"]["effective"] == 1
        assert payload["active"][0]["phase_values"] == [0.8]

    def test_tiling_shows_two_controls_not_three(self, plugin, state):
        payload = payload_of(plugin, state, ["a.safetensors"], "1;1", guidance="2~")
        assert payload["phases"]["effective"] == 2
        assert len(payload["active"][0]["phase_values"]) == 2

    def test_a_missing_lora_is_surfaced_as_a_warning(self, plugin, state):
        payload = payload_of(plugin, state, ["ghost.safetensors"], "1;1")
        assert payload["active"][0]["missing"] is True
        assert payload["status_warn"] is True

    def test_a_render_failure_asks_the_frontend_to_restore_native_controls(self, plugin, state, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("inventory exploded")

        monkeypatch.setattr(plugin, "_context", boom)
        payload = payload_of(plugin, state, [], "")
        assert "error" in payload

    def test_payload_contains_no_filesystem_paths(self, plugin, state, tmp_path):
        raw = plugin._build_payload(plugin._instance("test"), state, ["a.safetensors"], "1;1", 2)
        assert str(tmp_path) not in raw

    def test_revision_increases_so_stale_responses_can_be_ignored(self, plugin, state):
        first = payload_of(plugin, state, [], "")
        second = payload_of(plugin, state, [], "")
        assert second["revision"] > first["revision"]


class TestActions:
    def test_toggle_on_adds_at_one_per_phase(self, plugin, state):
        choices, mults, _ = act(plugin, {"type": "toggle", "id": "a.safetensors", "enabled": True}, state, [], "")
        assert choices["value"] == ["a.safetensors"]
        assert mults["value"] == "1;1"

    def test_toggle_off_removes(self, plugin, state):
        choices, mults, _ = act(
            plugin, {"type": "toggle", "id": "a.safetensors", "enabled": False},
            state, ["a.safetensors", "b.safetensors"], "0.5;0.5 0.9;0.9",
        )
        assert choices["value"] == ["b.safetensors"]
        assert mults["value"] == "0.9;0.9"

    def test_a_lora_wangp_does_not_offer_cannot_be_activated(self, plugin, state):
        choices, _, payload = act(
            plugin, {"type": "toggle", "id": "../../etc/passwd", "enabled": True}, state, [], ""
        )
        assert "value" not in choices
        assert payload["status_warn"] is True

    def test_removing_the_middle_lora_keeps_the_others_aligned(self, plugin, state):
        choices, mults, _ = act(
            plugin, {"type": "remove", "id": "b.safetensors"},
            state, LORAS, "0.1;0.1 0.2;0.2 0.3;0.3",
        )
        assert choices["value"] == ["a.safetensors", "sub/c.safetensors"]
        assert mults["value"] == "0.1;0.1 0.3;0.3"

    def test_a_batch_of_slider_moves_is_applied_in_one_write(self, plugin, state):
        action = {
            "type": "batch",
            "actions": [
                {"type": "set_strength", "id": "a.safetensors", "phase": 0, "value": 0.62},
                {"type": "set_strength", "id": "b.safetensors", "phase": 1, "value": 1.4},
            ],
        }
        _, mults, _ = act(plugin, action, state, ["a.safetensors", "b.safetensors"], "1;1 1;1")
        assert mults["value"] == "0.62;1 1;1.4"

    def test_the_accelerator_boundary_survives_a_round_trip(self, plugin, state):
        _, mults, _ = act(
            plugin, {"type": "set_strength", "id": "b.safetensors", "phase": 0, "value": 0.5},
            state, ["a.safetensors", "b.safetensors"], "1;1|0.9;0.9",
        )
        assert mults["value"] == "1;1|0.5;0.9"

    def test_an_untouched_advanced_schedule_is_not_rewritten(self, plugin, state):
        _, mults, _ = act(
            plugin, {"type": "set_strength", "id": "a.safetensors", "phase": 0, "value": 0.5},
            state, ["a.safetensors", "b.safetensors"], "1;1 0.5,0.9,1.2",
        )
        assert mults["value"] == "0.5;1 0.5,0.9,1.2"

    def test_metadata_actions_do_not_touch_native_state(self, plugin, state):
        choices, mults, payload = act(
            plugin, {"type": "favorite", "id": "a.safetensors", "value": True}, state, [], ""
        )
        assert "value" not in choices and "value" not in mults
        assert next(item for item in payload["items"] if item["id"] == "a.safetensors")["favorite"] is True

    def test_tags_are_stored_and_returned(self, plugin, state):
        _, _, payload = act(plugin, {"type": "tag", "id": "a.safetensors", "value": "portrait"}, state, [], "")
        assert next(item for item in payload["items"] if item["id"] == "a.safetensors")["tag"] == "portrait"

    def test_zoom_is_persisted_without_a_native_write(self, plugin, state):
        _, _, payload = act(plugin, {"type": "zoom", "value": 140}, state, [], "")
        assert payload["zoom_px"] == 140

    def test_malformed_action_json_is_ignored(self, plugin, state):
        instance = plugin._instance("test")
        choices, mults, _ = plugin._apply_action(instance, "{not json", state, [], "", 2)
        assert "value" not in choices and "value" not in mults


class TestSwitchingLorasOff:
    """Off keeps a LoRA -- multiplier, schedule and place -- in the multiplier
    text as a comment line WanGP never reads, and out of its selection."""

    def test_disable_all_then_enable_all(self, plugin, state):
        choices, mults, payload = act(plugin, {"type": "disable_all"}, state, LORAS, "0.1;0.1 0.2;0.2 0.3;0.3")
        assert choices["value"] == []
        assert mults["value"] == (
            "#lora_off 0 0.1;0.1 a.safetensors\n"
            "#lora_off 1 0.2;0.2 b.safetensors\n"
            "#lora_off 2 0.3;0.3 sub/c.safetensors"
        )
        assert [row["id"] for row in payload["active"]] == LORAS
        assert [row["enabled"] for row in payload["active"]] == [False, False, False]
        assert (payload["can_enable_all"], payload["can_disable_all"]) == (True, False)

        choices, mults, payload = act(plugin, {"type": "enable_all"}, state, [], mults["value"])
        assert choices["value"] == LORAS
        assert mults["value"] == "0.1;0.1 0.2;0.2 0.3;0.3"
        assert (payload["can_enable_all"], payload["can_disable_all"]) == (False, True)

    def test_wangp_managed_loras_are_not_part_of_a_bulk_disable(self, plugin, state):
        choices, mults, _ = act(
            plugin, {"type": "disable_all"}, state, ["a.safetensors", "b.safetensors"], "1;1|0.9;0.9"
        )
        assert choices["value"] == ["a.safetensors"]
        assert mults["value"] == "1;1|\n#lora_off 0 0.9;0.9 b.safetensors"
        _, mults, _ = act(plugin, {"type": "set_enabled", "id": "a.safetensors", "value": False},
                          state, ["a.safetensors", "b.safetensors"], "1;1|0.9;0.9")
        assert "value" not in mults

    def test_one_lora_goes_off_in_place_and_comes_back_there(self, plugin, state):
        choices, mults, payload = act(
            plugin, {"type": "set_enabled", "id": "b.safetensors", "value": False},
            state, LORAS, "0.1;0.1 0.2;0.4 0.3;0.3",
        )
        assert choices["value"] == ["a.safetensors", "sub/c.safetensors"]
        assert mults["value"] == "0.1;0.1 0.3;0.3\n#lora_off 1 0.2;0.4 b.safetensors"
        rows = payload["active"]
        assert [(row["id"], row["enabled"]) for row in rows] == [
            ("a.safetensors", True), ("b.safetensors", False), ("sub/c.safetensors", True),
        ]
        assert rows[1]["summary"] == "Phase 1 0.2 · Phase 2 0.4"
        # Nothing about it can be edited until it is back on.
        _, unchanged, _ = act(plugin, {"type": "set_strength", "id": "b.safetensors", "phase": 0, "value": 0.9},
                              state, choices["value"], mults["value"])
        assert "value" not in unchanged

        choices, mults, _ = act(plugin, {"type": "set_enabled", "id": "b.safetensors", "value": True},
                                state, choices["value"], mults["value"])
        assert choices["value"] == LORAS
        assert mults["value"] == "0.1;0.1 0.2;0.4 0.3;0.3"

    def test_its_tile_brings_a_switched_off_lora_back(self, plugin, state):
        off = "0.1;0.1\n#lora_off 1 0.5;0.2 b.safetensors"
        payload = payload_of(plugin, state, ["a.safetensors"], off)
        tile = next(item for item in payload["items"] if item["id"] == "b.safetensors")
        assert (tile["active"], tile["disabled"]) == (False, True)
        choices, mults, _ = act(plugin, {"type": "toggle", "id": "b.safetensors", "enabled": True},
                                state, ["a.safetensors"], off)
        assert (choices["value"], mults["value"]) == (["a.safetensors", "b.safetensors"], "0.1;0.1 0.5;0.2")

    def test_removing_a_switched_off_lora_forgets_it(self, plugin, state):
        choices, mults, _ = act(plugin, {"type": "remove", "id": "b.safetensors"},
                                state, ["a.safetensors"], "0.1;0.1\n#lora_off 0 0.5 b.safetensors")
        assert (choices["value"], mults["value"]) == (["a.safetensors"], "0.1;0.1")

    def test_a_selection_that_brings_it_back_wins(self, plugin, state):
        """A preset, or WanGP's own picker, selecting it again: it is on."""
        payload = payload_of(plugin, state, ["b.safetensors"], "0.7\n#lora_off 0 0.5 b.safetensors")
        assert [(row["id"], row["enabled"]) for row in payload["active"]] == [("b.safetensors", True)]
        assert payload["can_enable_all"] is False

    def test_other_edits_keep_a_switched_off_lora(self, plugin, state):
        choices, mults, _ = act(plugin, {"type": "set_strength", "id": "a.safetensors", "phase": 0, "value": 0.4},
                                state, ["a.safetensors"], "0.1;0.1\n#lora_off 1 0.5 b.safetensors")
        assert mults["value"] == "0.4;0.1\n#lora_off 1 0.5 b.safetensors"
        choices, mults, _ = act(plugin, {"type": "toggle", "id": "sub/c.safetensors", "enabled": True},
                                state, choices["value"], mults["value"])
        assert choices["value"] == ["a.safetensors", "sub/c.safetensors"]
        assert mults["value"] == "0.4;0.1 1;1\n#lora_off 1 0.5 b.safetensors"

    def test_a_profile_keeps_which_loras_were_off(self, plugin, state):
        stack = "0.1;0.1\n#lora_off 1 0.5 b.safetensors"
        act(plugin, {"type": "profile_save", "name": "mixed"}, state, ["a.safetensors"], stack)
        payload = payload_of(plugin, state, ["a.safetensors"], stack)
        assert payload["active_profile"] == "mixed"
        choices, mults, _ = act(plugin, {"type": "profile_recall", "name": "mixed"}, state, [], "")
        assert (choices["value"], mults["value"]) == (["a.safetensors"], stack)
        # The same LoRAs, all on, are a different stack.
        assert payload_of(plugin, state, ["a.safetensors", "b.safetensors"], "0.1;0.1 0.5")["active_profile"] == ""


class TestProfiles:
    def test_save_recall_round_trip(self, plugin, state):
        act(plugin, {"type": "profile_save", "name": "Mine"}, state, ["a.safetensors"], "0.8;0.4")
        choices, mults, payload = act(plugin, {"type": "profile_recall", "name": "Mine"}, state, [], "")
        assert choices["value"] == ["a.safetensors"]
        assert mults["value"] == "0.8;0.4"

    def test_the_dropdown_only_claims_an_exact_match(self, plugin, state):
        act(plugin, {"type": "profile_save", "name": "Mine"}, state, ["a.safetensors"], "0.8;0.4")
        assert payload_of(plugin, state, ["a.safetensors"], "0.8;0.4")["active_profile"] == "Mine"
        # External state diverged: the profile must no longer show as active.
        assert payload_of(plugin, state, ["a.safetensors"], "0.2;0.2")["active_profile"] == ""

    def test_a_profile_from_another_model_is_applied_when_its_loras_exist(self, plugin, state):
        """Sibling models (the LTX 2 family) share a LoRA folder -- never blocked."""
        act(plugin, {"type": "profile_save", "name": "Mine"}, state, ["a.safetensors"], "0.8;0.4")
        other = {"model_type": "wan22", "loras": list(LORAS)}
        choices, mults, payload = act(plugin, {"type": "profile_recall", "name": "Mine"}, other, [], "")
        assert choices["value"] == ["a.safetensors"]
        assert mults["value"] == "0.8;0.4"
        assert payload["status_warn"] is False

    def test_a_profile_whose_loras_are_all_absent_is_refused(self, plugin, state):
        act(plugin, {"type": "profile_save", "name": "Mine"}, state, ["a.safetensors"], "0.8;0.4")
        bare = {"model_type": "wan22", "loras": ["other.safetensors"]}
        choices, _, payload = act(plugin, {"type": "profile_recall", "name": "Mine"}, bare, [], "")
        assert "value" not in choices
        assert payload["status_warn"] is True
        assert "was not applied" in payload["status"]

    def test_a_partly_available_profile_applies_what_it_can(self, plugin, state):
        act(
            plugin, {"type": "profile_save", "name": "Mine"},
            state, ["a.safetensors", "b.safetensors"], "0.8;0.4 0.5;0.5",
        )
        partial = {"model_type": "wan22", "loras": ["a.safetensors"]}
        choices, mults, payload = act(plugin, {"type": "profile_recall", "name": "Mine"}, partial, [], "")
        assert choices["value"] == ["a.safetensors"]
        assert mults["value"] == "0.8;0.4"
        assert payload["status_warn"] is True

    def test_the_dropdown_flags_a_profile_this_model_cannot_fully_supply(self, plugin, state):
        act(
            plugin, {"type": "profile_save", "name": "Mine"},
            state, ["a.safetensors", "b.safetensors"], "0.8;0.4 0.5;0.5",
        )
        partial = {"model_type": "wan22", "loras": ["a.safetensors"]}
        payload = payload_of(plugin, partial, [], "")
        assert payload["profiles"] == ["Mine"]
        assert payload["profiles_incomplete"] == ["Mine"]
        assert payload_of(plugin, state, [], "")["profiles_incomplete"] == []

    def test_recall_preserves_wangp_managed_loras(self, plugin, state):
        act(plugin, {"type": "profile_save", "name": "Mine"}, state, ["b.safetensors"], "0.5;0.5")
        choices, mults, _ = act(
            plugin, {"type": "profile_recall", "name": "Mine"}, state, ["a.safetensors"], "1;1|"
        )
        assert choices["value"] == ["a.safetensors", "b.safetensors"]
        assert mults["value"] == "1;1|0.5;0.5"

    def test_saving_an_empty_stack_is_refused(self, plugin, state):
        _, _, payload = act(plugin, {"type": "profile_save", "name": "Empty"}, state, [], "")
        assert payload["status_warn"] is True
        assert payload["profiles"] == []


def paste(plugin, state, text, selected=(), multipliers="", guidance=2, steps=None, seq=1):
    return act(
        plugin, {"type": "stack_paste", "text": text, "seq": seq},
        state, list(selected), multipliers, guidance, steps,
    )


class TestPastingAStack:
    """A stack pasted as text replaces the user's LoRAs, the way a profile does."""

    #: The stack the feature was asked for with: two-phase LTX, some scheduled.
    EXAMPLE = (
        "Vocal_Enhance_1: x0,0,0,0,0.325,0.325,0,0;0\n"
        "Vocal_Percussion_1: x0.8;0.375,0.25,0.25\n"
        "Body_Structure_1: x1;0.25\n"
        "Camera_Movement_1: x1,1,0.875,0.875,0.875,0.875,0.25,0.25;0\n"
    )
    LTX_LORAS = [
        "Vocal_Enhance_1.safetensors", "Vocal_Percussion_1.safetensors",
        "ltx/Body_Structure_1.safetensors", "Camera_Movement_1.safetensors",
        "Petite.LD.LTX2.3.safetensors",
    ]

    @pytest.fixture
    def ltx(self, plugin):
        plugin.get_model_def = lambda model_type: LTX23_DISTILLED
        return plugin

    @pytest.fixture
    def ltx_state(self):
        return {"model_type": "ltx2_distilled", "loras": list(self.LTX_LORAS)}

    def test_the_example_loads_as_written_on_ltx_in_two_phases(self, ltx, ltx_state):
        choices, mults, payload = paste(
            ltx, ltx_state, self.EXAMPLE, ["Petite.LD.LTX2.3.safetensors"], "1;0", steps=8
        )
        # In the text's order, found by name -- one of them in a folder.
        assert choices["value"] == [
            "Vocal_Enhance_1.safetensors", "Vocal_Percussion_1.safetensors",
            "ltx/Body_Structure_1.safetensors", "Camera_Movement_1.safetensors",
        ]
        assert mults["value"] == (
            "0,0,0,0,0.325,0.325,0,0;0 0.8;0.375,0.25,0.25 1;0.25 "
            "1,1,0.875,0.875,0.875,0.875,0.25,0.25;0"
        )
        assert (payload["status"], payload["status_warn"]) == ("Loaded 4 LoRAs from text.", False)
        assert payload["paste_report"] == {
            "seq": 1, "ok": True, "loaded": 4, "lines": 4, "problems": [], "notes": [],
        }
        # Nothing is left for a resync to settle.
        assert payload["schedules_out_of_sync"] is False

        # Each stage's schedule is a timeline one slot per step of that stage.
        enhance = row_of(payload, "Vocal_Enhance_1.safetensors")["phase_schedules"][0]
        assert enhance["slots"] == 8
        assert [(r["start"], r["end"], r["strength"]) for r in enhance["regions"]] == [(5, 6, 0.325)]
        percussion = row_of(payload, "Vocal_Percussion_1.safetensors")["phase_schedules"]
        assert percussion[0] is None and percussion[1]["slots"] == 3

    def test_the_payload_carries_the_stack_as_text_that_pastes_back(self, ltx, ltx_state):
        _, _, payload = paste(ltx, ltx_state, self.EXAMPLE, steps=8)
        assert payload["stack_text"] == self.EXAMPLE.strip()
        # It is what runs: a LoRA switched off is not in it.
        payload = payload_of(
            ltx, ltx_state, ["Vocal_Enhance_1.safetensors", "Camera_Movement_1.safetensors"],
            "0.5;0.5 1;0\n#lora_off 1 1;0.25 ltx/Body_Structure_1.safetensors", 2, 8,
        )
        assert payload["stack_text"] == "Vocal_Enhance_1: x0.5;0.5\nCamera_Movement_1: x1;0"

    def test_it_replaces_the_users_side_and_keeps_what_wangp_manages(self, plugin, state):
        choices, mults, _ = paste(
            plugin, state, "c: x0.5", ["a.safetensors", "b.safetensors"],
            "1;1|0.7;0.7\n#lora_off 1 0.2;0.2 sub/c.safetensors",
        )
        assert choices["value"] == ["a.safetensors", "sub/c.safetensors"]
        assert mults["value"] == "1;1|0.5;0.5"

    def test_a_lora_wangp_manages_is_not_pasted_again(self, plugin, state):
        _, mults, payload = paste(plugin, state, "a: x0.3\nb: x0.4", ["a.safetensors"], "1;1|")
        assert mults["value"] == "1;1|0.4;0.4"
        assert payload["paste_report"]["problems"] == [
            {"line": 1, "text": "a: x0.3", "reason": "a.safetensors is managed by WanGP"},
        ]

    def test_lines_that_cannot_load_are_listed_and_the_rest_loads(self, plugin, state):
        choices, mults, payload = paste(plugin, state, "a: x0.5\nnope: x1\nb: x1,,2\na: x0.2\n")
        assert (choices["value"], mults["value"]) == (["a.safetensors"], "0.5;0.5")
        report = payload["paste_report"]
        assert (report["ok"], report["loaded"], report["lines"]) == (False, 1, 4)
        assert [(problem["line"], problem["text"]) for problem in report["problems"]] == [
            (2, "nope: x1"), (3, "b: x1,,2"), (4, "a: x0.2"),
        ]
        reasons = [problem["reason"] for problem in report["problems"]]
        assert "no LoRA named 'nope'" in reasons[0]
        assert "not a multiplier WanGP can read" in reasons[1]
        assert "already on line 1" in reasons[2]
        assert payload["status_warn"] is True
        assert payload["status"].startswith("Loaded 1 of 4 LoRAs from text. Skipped line 2")

    def test_nothing_changes_when_no_line_can_load(self, plugin, state):
        choices, mults, payload = paste(plugin, state, "nope: x1\nzilch", ["b.safetensors"], "0.7;0.7")
        assert "value" not in choices and "value" not in mults
        assert payload["status_warn"] is True
        assert payload["status"].startswith("Nothing loaded")
        assert payload["paste_report"]["loaded"] == 0

    def test_text_with_no_lora_lines_loads_nothing(self, plugin, state):
        choices, _, payload = paste(plugin, state, "  \n# only a note\n```", ["b.safetensors"], "0.7;0.7")
        assert "value" not in choices
        assert payload["status"].startswith("Nothing to load")
        assert payload["paste_report"]["lines"] == 0

    def test_a_stack_already_loaded_writes_nothing(self, plugin, state):
        choices, mults, payload = paste(plugin, state, "a: x0.8;0.4", ["a.safetensors"], "0.8;0.4")
        assert "value" not in choices and "value" not in mults
        assert payload["paste_report"]["ok"] is True

    def test_one_value_means_every_phase_whatever_was_remembered(self, plugin, state):
        # b was 0.3;0.6 a moment ago. WanGP reads "1" as 1 in every phase, and
        # a phase 2 remembered from before must not change that.
        _, mults, _ = paste(plugin, state, "b: x1\nsub/c", ["b.safetensors"], "0.3;0.6")
        assert mults["value"] == "1;1 1;1"

    def test_names_match_by_file_folder_and_civitai_name(self, plugin, state, tmp_path):
        side = tmp_path / "loras" / "a"
        side.mkdir(parents=True)
        (tmp_path / "loras" / "a.safetensors").write_bytes(b"")
        (side / "summary.txt").write_text("Civitai model name: Alpha Motion\n", encoding="utf-8")
        choices, _, payload = paste(
            plugin, state, "alpha motion: x0.5\nB.SAFETENSORS: x0.25\nsub/c: x0.75"
        )
        assert choices["value"] == ["a.safetensors", "b.safetensors", "sub/c.safetensors"]
        assert payload["paste_report"]["ok"] is True

    def test_a_name_two_loras_share_is_refused_not_guessed(self, plugin):
        state = {"model_type": "m", "loras": ["x/c.safetensors", "y/c.safetensors"]}
        choices, _, payload = paste(plugin, state, "c: x1")
        assert "value" not in choices
        reason = payload["paste_report"]["problems"][0]["reason"]
        assert "x/c.safetensors" in reason and "y/c.safetensors" in reason
        # Its folder decides it.
        choices, _, _ = paste(plugin, state, "y/c: x1")
        assert choices["value"] == ["y/c.safetensors"]

    def test_a_branch_token_naming_more_phases_than_the_model_takes_is_refused(self, plugin, state):
        # Branch syntax is never cut to fit, so WanGP would refuse it whole.
        choices, _, payload = paste(plugin, state, "a: x0.5:0.9;1;1")
        assert "value" not in choices
        assert "names 3 phases" in payload["paste_report"]["problems"][0]["reason"]
        _, mults, _ = paste(plugin, state, "a: x0.5:0.9;1")
        assert mults["value"] == "0.5:0.9;1"

    def test_one_phase_cuts_phase_2_at_once_and_says_so(self, ltx, ltx_state):
        _, mults, payload = paste(ltx, ltx_state, self.EXAMPLE, guidance=1, steps=8)
        # Never a token WanGP refuses in One Phase, not even for a round trip.
        assert mults["value"] == (
            "0,0,0,0,0.325,0.325,0,0 0.8 1 1,1,0.875,0.875,0.875,0.875,0.25,0.25"
        )
        assert payload["schedules_out_of_sync"] is False
        assert payload["status_warn"] is True
        assert "phase 2 from 4 lines is not applied" in payload["status"]
        assert payload["paste_report"]["ok"] is True
        assert "switch to Two Phases and paste again" in payload["paste_report"]["notes"][0]

    def test_a_plain_phase_2_one_phase_cut_comes_back_with_two(self, ltx, ltx_state):
        selected = ["ltx/Body_Structure_1.safetensors"]
        _, mults, _ = paste(ltx, ltx_state, "Body_Structure_1: x1;0.25", guidance=1, steps=8)
        assert mults["value"] == "1"
        # WanGP's mode goes back to Two Phases, and the panel resyncs.
        assert payload_of(ltx, ltx_state, selected, "1", 2, 8)["schedules_out_of_sync"] is True
        _, mults, _ = act(ltx, {"type": "schedule_resync"}, ltx_state, selected, "1", 2, 8)
        assert mults["value"] == "1;0.25"

    def test_a_stage_1_list_in_two_phases_carries_on_into_stage_2(self, ltx, ltx_state):
        # As a preset with no ';' would: stage 2 re-runs stage 1's steps 6-8.
        _, mults, payload = paste(
            ltx, ltx_state, "Camera_Movement_1: x1,1,0.875,0.875,0.875,0.875,0.25,0.25", steps=8
        )
        assert mults["value"] == "1,1,0.875,0.875,0.875,0.875,0.25,0.25;0.875,0.25,0.25"
        assert payload["paste_report"]["notes"] == [
            "1 line gave stage 1 only; stage 2 carries on from where stage 1 ends."
        ]
        assert payload["status_warn"] is False

    def test_the_report_rides_only_on_the_answer(self, plugin, state):
        _, mults, payload = paste(plugin, state, "a: x0.5", seq=42)
        assert payload["paste_report"]["seq"] == 42
        assert payload_of(plugin, state, ["a.safetensors"], mults["value"])["paste_report"] is None


class TestCivitaiFetch:
    """The Inspect view can build a catalogue for a LoRA that has none."""

    @pytest.fixture
    def on_disk(self, tmp_path):
        """Make a.safetensors a real file so it can be hashed and enriched."""
        root = tmp_path / "loras"
        root.mkdir(exist_ok=True)
        (root / "a.safetensors").write_bytes(b"pretend weights")
        return root

    def test_inspect_opens_for_a_lora_with_no_catalogue(self, plugin, state, on_disk):
        payload = serve(plugin, {"kind": "inspect", "id": "a.safetensors"}, state)
        assert payload["has_catalogue"] is False
        assert payload["note"]              # explains there is nothing yet
        assert "error" not in payload       # so the fetch button still renders

    def test_a_fetch_builds_the_catalogue_and_returns_the_fresh_view(
        self, plugin, state, on_disk, monkeypatch
    ):
        monkeypatch.setattr(plugin_module.civitai, "urlopen", _FakeCivitai())
        payload = serve(plugin, {"kind": "fetch", "id": "a.safetensors"}, state)

        assert payload["ok"] is True
        assert payload["has_catalogue"] is True
        assert payload["civitai_name"] == "Live Wallpaper Style"
        assert [item["prompt"] for item in payload["media"]] == ["a quiet street"]
        assert (on_disk / "a" / "summary.txt").exists()

    def test_the_index_cache_does_not_hide_a_fresh_fetch(
        self, plugin, state, on_disk, monkeypatch
    ):
        assert payload_of(plugin, state, [], "")["items"][0]["has_catalogue"] is False
        monkeypatch.setattr(plugin_module.civitai, "urlopen", _FakeCivitai())
        serve(plugin, {"kind": "fetch", "id": "a.safetensors"}, state)
        item = payload_of(plugin, state, [], "")["items"][0]
        assert item["has_catalogue"] is True
        assert item["civitai_name"] == "Live Wallpaper Style"

    def test_a_lora_wangp_does_not_offer_cannot_be_fetched(self, plugin, state, on_disk):
        payload = serve(plugin, {"kind": "fetch", "id": "../secrets.safetensors"}, state)
        assert payload["error"]

    def test_a_failed_fetch_reports_without_claiming_success(
        self, plugin, state, on_disk, monkeypatch
    ):
        def offline(*args, **kwargs):
            raise OSError("no route to host")

        monkeypatch.setattr(plugin_module.civitai, "urlopen", offline)
        payload = serve(plugin, {"kind": "fetch", "id": "a.safetensors"}, state)
        assert payload["ok"] is False
        assert payload["message"]


class TestFetchAll:
    """One menu item, over everything the model offers that has no catalogue."""

    @pytest.fixture
    def library(self, tmp_path):
        root = tmp_path / "loras"
        (root / "sub").mkdir(parents=True, exist_ok=True)
        for name in LORAS:
            (root / name).write_bytes(b"weights " + name.encode())
        return root

    def _drain(self, plugin, state):
        """Run the job to completion the way the frontend's polling would."""
        started = serve(plugin, {"kind": "fetch_all", "action": "start"}, state)
        if plugin._bulk is not None and plugin._bulk._thread is not None:
            plugin._bulk._thread.join(timeout=30)
        return started, serve(plugin, {"kind": "fetch_all", "action": "status"}, state)

    def test_it_enriches_every_lora_that_had_nothing(
        self, plugin, state, library, monkeypatch
    ):
        monkeypatch.setattr(plugin_module.civitai, "urlopen", _FakeCivitai())
        started, done = self._drain(plugin, state)

        assert started["total"] == len(LORAS)
        assert done["finished"] is True
        assert done["fetched"] == len(LORAS)
        for item in payload_of(plugin, state, [], "")["items"]:
            assert item["has_catalogue"] is True
            assert item["civitai_name"] == "Live Wallpaper Style"

    def test_a_lora_that_already_has_a_catalogue_is_left_alone(
        self, plugin, state, library, monkeypatch
    ):
        monkeypatch.setattr(plugin_module.civitai, "urlopen", _FakeCivitai())
        serve(plugin, {"kind": "fetch", "id": "a.safetensors"}, state)

        started, _ = self._drain(plugin, state)
        assert started["total"] == len(LORAS) - 1

    def test_a_catalogue_with_images_but_no_prompts_is_picked_up(
        self, plugin, state, library, monkeypatch
    ):
        """Having pictures is not the same as being complete."""
        monkeypatch.setattr(plugin_module.civitai, "urlopen", _FakeCivitai())
        self._drain(plugin, state)
        os.remove(library / "a" / "media" / "001.json")

        started, done = self._drain(plugin, state)
        assert started["total"] == 1
        assert done["fetched"] == 1
        assert (library / "a" / "media" / "001.json").exists()

        payload = serve(plugin, {"kind": "inspect", "id": "a.safetensors"}, state)
        assert payload["media"][0]["prompt"] == "a quiet street"
        assert payload["missing"] == []

    def test_nothing_to_do_reports_instead_of_starting_a_run(
        self, plugin, state, library, monkeypatch
    ):
        monkeypatch.setattr(plugin_module.civitai, "urlopen", _FakeCivitai())
        self._drain(plugin, state)

        again = serve(plugin, {"kind": "fetch_all", "action": "start"}, state)
        assert again["total"] == 0
        assert again["running"] is False
        assert "already has a catalogue" in payload_of(plugin, state, [], "")["status"]

    def test_the_outcome_lands_on_the_status_line(
        self, plugin, state, library, monkeypatch
    ):
        monkeypatch.setattr(plugin_module.civitai, "urlopen", _FakeCivitai())
        self._drain(plugin, state)
        status = payload_of(plugin, state, [], "")["status"]
        assert status.startswith("Fetched 3 of 3 LoRA(s)")

    def test_a_second_start_does_not_launch_a_competing_run(
        self, plugin, state, library, monkeypatch
    ):
        import threading

        release = threading.Event()

        def blocking(path, **kwargs):
            release.wait(timeout=10)
            return plugin_module.civitai.FetchReport(ok=True, message="held")

        monkeypatch.setattr(plugin_module.civitai, "fetch_sidecar", blocking)
        serve(plugin, {"kind": "fetch_all", "action": "start"}, state)
        first = plugin._bulk

        try:
            payload = serve(plugin, {"kind": "fetch_all", "action": "start"}, state)
            assert payload["running"] is True
            assert plugin._bulk is first
        finally:
            release.set()
            first._thread.join(timeout=10)

    def test_stop_is_accepted_even_with_no_run_in_flight(self, plugin, state, library):
        payload = serve(plugin, {"kind": "fetch_all", "action": "stop"}, state)
        assert payload["running"] is False


class TestCivitaiKey:
    def test_a_stored_key_is_reported_but_never_sent_to_the_browser(self, plugin, state):
        act(plugin, {"type": "civitai_key", "value": "secret-key"}, state, [], "")
        payload = payload_of(plugin, state, [], "")
        assert payload["civitai_key_set"] is True
        assert "secret-key" not in json.dumps(payload)

    def test_clearing_the_key(self, plugin, state):
        act(plugin, {"type": "civitai_key", "value": "secret-key"}, state, [], "")
        act(plugin, {"type": "civitai_key", "value": ""}, state, [], "")
        assert payload_of(plugin, state, [], "")["civitai_key_set"] is False

    def test_the_environment_wins_and_is_not_written_to_the_store(
        self, plugin, state, monkeypatch
    ):
        monkeypatch.setenv("CIVITAI_API_KEY", "from-env")
        _, _, payload = act(plugin, {"type": "civitai_key", "value": "ignored"}, state, [], "")
        assert payload["status_warn"] is True
        assert plugin._metadata.civitai_api_key == ""
        assert plugin._civitai_key() == "from-env"


class TestMediaBridge:
    """One bridge serves grid thumbnails, catalogue detail and media bytes."""

    def _library(self, tmp_path, with_sidecar=True):
        pillow = pytest.importorskip("PIL.Image")
        lora_dir = tmp_path / "loras"
        (lora_dir / "sub").mkdir(parents=True, exist_ok=True)
        for name in ("a.safetensors", "b.safetensors"):
            (lora_dir / name).write_bytes(b"")
        (lora_dir / "sub" / "c.safetensors").write_bytes(b"")
        pillow.new("RGB", (64, 64), (200, 30, 30)).save(str(lora_dir / "a.png"))

        if with_sidecar:
            side = lora_dir / "a"
            (side / "media").mkdir(parents=True, exist_ok=True)
            (side / "summary.txt").write_text(
                "Civitai model name: Alpha Motion\n\nTrained words:\n- alphaword\n",
                encoding="utf-8",
            )
            (side / "a.json").write_text(json.dumps({
                "sha256": "deadbeef",
                "modelVersion": {"id": 2, "modelId": 1, "name": "v1",
                                 "trainedWords": ["alphaword"]},
                "model": {"id": 1, "name": "Alpha Motion",
                          "description": "<p>Alpha <b>does</b> things</p>",
                          "creator": {"username": "maker"}},
            }), encoding="utf-8")
            pillow.new("RGB", (900, 600), (20, 90, 160)).save(str(side / "media" / "001.jpg"))
            (side / "media" / "001.json").write_text(json.dumps({
                "index": 1, "source_url": "https://cdn/1.jpg",
                "civitai": {"width": 900, "height": 600,
                            "meta": {"prompt": "alpha prompt", "negativePrompt": "bad"}},
            }), encoding="utf-8")
        return lora_dir

    def ask(self, plugin, state, request):
        return json.loads(
            plugin._serve_media(plugin._instance("test"), json.dumps(request), state)
        )

    def test_thumbnails_are_addressed_by_stable_id(self, plugin, state, tmp_path):
        self._library(tmp_path)
        result = self.ask(plugin, state, {"kind": "thumbs", "ids": ["a.safetensors"]})
        assert result["thumbs"]["a.safetensors"].startswith("data:image/webp;base64,")

    def test_an_arbitrary_path_resolves_to_nothing(self, plugin, state, tmp_path):
        self._library(tmp_path)
        assert self.ask(plugin, state, {"kind": "thumbs", "ids": ["../../secret"]})["thumbs"] == {}

    def test_a_lora_without_a_preview_is_simply_absent(self, plugin, state, tmp_path):
        self._library(tmp_path)
        assert self.ask(plugin, state, {"kind": "thumbs", "ids": ["b.safetensors"]})["thumbs"] == {}

    def test_malformed_requests_are_ignored(self, plugin, state):
        result = json.loads(plugin._serve_media(plugin._instance("test"), "not json", state))
        assert result["kind"] == "none"

    def test_inspect_returns_the_catalogue(self, plugin, state, tmp_path):
        self._library(tmp_path)
        result = self.ask(plugin, state, {"kind": "inspect", "id": "a.safetensors"})
        assert result["civitai_name"] == "Alpha Motion"
        assert result["creator"] == "maker"
        assert result["trained_words"] == ["alphaword"]
        assert "does" in result["description"] and "<b>" not in result["description"]
        assert result["media"][0]["prompt"] == "alpha prompt"

    def test_inspect_never_leaks_filesystem_paths(self, plugin, state, tmp_path):
        self._library(tmp_path)
        raw = plugin._serve_media(
            plugin._instance("test"),
            json.dumps({"kind": "inspect", "id": "a.safetensors"}),
            state,
        )
        assert str(tmp_path) not in raw

    def test_inspect_opens_for_a_lora_with_no_catalogue(self, plugin, state, tmp_path):
        """No sidecar is a state to render, not a refusal.

        Inspect is also where a catalogue is fetched from, so it has to open
        before there is anything to show. The payload says the catalogue is
        absent instead; only a LoRA that is not in the inventory is an error,
        which the next test covers.
        """
        self._library(tmp_path)
        result = self.ask(plugin, state, {"kind": "inspect", "id": "b.safetensors"})
        assert "error" not in result
        assert result["id"] == "b.safetensors"
        assert result["has_catalogue"] is False
        assert result["media"] == []

    def test_a_repeated_request_never_gets_identical_text(self, plugin, state, tmp_path):
        """The browser only hears a reply through a Textbox change event, which
        Gradio skips when the text is unchanged; the echoed seq keeps them apart."""
        self._library(tmp_path)
        instance = plugin._instance("test")
        replies = [
            plugin._serve_media(instance, json.dumps({"kind": kind, "id": "b.safetensors",
                                                      "ids": ["b.safetensors"], "seq": seq}), state)
            for kind in ("inspect", "thumbs", "media")
            for seq in (1, 2)
        ]
        assert len(set(replies)) == len(replies)
        assert [json.loads(reply)["seq"] for reply in replies] == [1, 2] * 3

    def test_inspect_refuses_an_unknown_lora(self, plugin, state, tmp_path):
        self._library(tmp_path)
        assert self.ask(plugin, state, {"kind": "inspect", "id": "../escape"})["error"]

    def test_catalogue_media_is_fetched_by_index(self, plugin, state, tmp_path):
        self._library(tmp_path)
        result = self.ask(plugin, state, {"kind": "media", "id": "a.safetensors", "index": 1})
        assert result["media_kind"] == "image"
        assert result["data"].startswith("data:image/webp;base64,")

    def test_a_missing_media_index_is_reported(self, plugin, state, tmp_path):
        self._library(tmp_path)
        assert self.ask(plugin, state, {"kind": "media", "id": "a.safetensors", "index": 99})["error"]

    def test_preview_video_is_served_only_when_one_exists(self, plugin, state, tmp_path):
        lora_dir = self._library(tmp_path)
        assert self.ask(plugin, state, {"kind": "video", "id": "a.safetensors"})["error"]

        (lora_dir / "a.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
        result = self.ask(plugin, state, {"kind": "video", "id": "a.safetensors"})
        assert result["data"].startswith("data:video/mp4;base64,")

    def test_a_video_is_typed_by_its_bytes_not_its_name(self, plugin, state, tmp_path):
        """Civitai names every video .mp4; a WebM saved that way must still play."""
        lora_dir = self._library(tmp_path)
        (lora_dir / "a.mp4").write_bytes(b"\x1a\x45\xdf\xa3\x9f\x42\x82\x84webm" + b"\x00" * 64)
        result = self.ask(plugin, state, {"kind": "video", "id": "a.safetensors"})
        assert result["data"].startswith("data:video/webm;base64,")

    def test_an_oversized_file_is_refused_rather_than_inlined(self, plugin, state, tmp_path, monkeypatch):
        lora_dir = self._library(tmp_path)
        (lora_dir / "a.mp4").write_bytes(b"\x00" * 4096)
        monkeypatch.setattr(plugin_module, "MEDIA_INLINE_LIMIT", 16)
        assert self.ask(plugin, state, {"kind": "video", "id": "a.safetensors"})["error"]

    # ---- videos a browser cannot play (see test_playable_video)

    def _video(self, result):
        head, _, body = result["data"].partition(",")
        return head, base64.b64decode(body)

    def test_a_video_browsers_play_is_sent_as_it_is(self, plugin, state, tmp_path):
        lora_dir = self._library(tmp_path)
        shutil.copy(pv_tests.TINY_H264, lora_dir / "a.mp4")
        result = self.ask(plugin, state, {"kind": "video", "id": "a.safetensors"})
        head, body = self._video(result)
        assert head == "data:video/mp4;base64"
        assert body == open(pv_tests.TINY_H264, "rb").read()
        assert "converted" not in result

    @pv_tests.needs_x265
    def test_an_hevc_example_is_converted_before_it_is_sent(self, plugin, state, tmp_path):
        lora_dir = self._library(tmp_path)
        pv_tests.clip(lora_dir / "a" / "media" / "002.mp4", "libx265")
        result = self.ask(plugin, state, {"kind": "media", "id": "a.safetensors", "index": 2})
        assert result["media_kind"] == "video" and result["converted"] is True
        assert "HEVC" in result["note"]
        head, body = self._video(result)
        assert head == "data:video/mp4;base64"
        copy = tmp_path / "sent.mp4"
        copy.write_bytes(body)
        assert pv.probe(str(copy), pv_tests.FFMPEG).codec == "h264"
        # Asked again, the copy is already made.
        again = self.ask(plugin, state, {"kind": "media", "id": "a.safetensors", "index": 2})
        assert again["data"] == result["data"]

    @pv_tests.needs_x264
    def test_a_video_the_browser_failed_to_play_comes_back_converted(self, plugin, state, tmp_path):
        lora_dir = self._library(tmp_path)
        shutil.copy(pv_tests.TINY_H264, lora_dir / "a.mp4")
        result = self.ask(plugin, state, {"kind": "video", "id": "a.safetensors", "convert": True})
        assert result["converted"] is True
        assert "your browser could not play" in result["note"]
        assert self._video(result)[1] != open(pv_tests.TINY_H264, "rb").read()

    def test_without_ffmpeg_a_failed_video_says_why(self, plugin, state, tmp_path):
        lora_dir = self._library(tmp_path)
        shutil.copy(pv_tests.TINY_H264, lora_dir / "a.mp4")
        plugin._playable = pv.PlayableVideos(str(tmp_path / "videos"), ffmpeg="")
        # Nothing to ask what it is: it goes as it is...
        assert "data" in self.ask(plugin, state, {"kind": "video", "id": "a.safetensors"})
        # ...and when the browser cannot play it, the reply says why.
        result = self.ask(plugin, state, {"kind": "video", "id": "a.safetensors", "convert": True})
        assert "data" not in result
        assert result["error"] == "This video can't play in your browser, and ffmpeg was not found to convert it."

    @pv_tests.needs_x264
    def test_a_video_too_large_to_send_goes_as_a_smaller_copy(self, plugin, state, tmp_path, monkeypatch):
        lora_dir = self._library(tmp_path)
        source = pv_tests.clip(lora_dir / "a.mp4", "libx264", size="640x480", seconds=2,
                               extra=("-crf", "4", "-profile:v", "high"))
        monkeypatch.setattr(plugin_module, "MEDIA_INLINE_LIMIT", os.path.getsize(source) - 1)
        result = self.ask(plugin, state, {"kind": "video", "id": "a.safetensors"})
        assert result["converted"] is True and "too large to send" in result["note"]
        assert len(self._video(result)[1]) < os.path.getsize(source)


class TestCatalogueInPayload:
    def test_civitai_name_and_words_reach_the_browser(self, plugin, state, tmp_path):
        TestMediaBridge()._library(tmp_path)
        payload = payload_of(plugin, state, [], "")
        item = next(i for i in payload["items"] if i["id"] == "a.safetensors")
        assert item["civitai_name"] == "Alpha Motion"
        assert item["words"] == ["alphaword"]
        assert item["has_catalogue"] is True

    def test_a_lora_without_a_sidecar_is_marked_as_such(self, plugin, state, tmp_path):
        TestMediaBridge()._library(tmp_path)
        payload = payload_of(plugin, state, [], "")
        item = next(i for i in payload["items"] if i["id"] == "b.safetensors")
        assert item["civitai_name"] == ""
        assert item["has_catalogue"] is False

    def test_video_preview_presence_is_flagged(self, plugin, state, tmp_path):
        lora_dir = TestMediaBridge()._library(tmp_path)
        (lora_dir / "b.mp4").write_bytes(b"\x00")
        payload = payload_of(plugin, state, [], "")
        flags = {i["id"]: i["has_video"] for i in payload["items"]}
        assert flags["b.safetensors"] is True
        assert flags["a.safetensors"] is False

    def test_sort_and_name_preferences_round_trip(self, plugin, state):
        act(plugin, {"type": "sort", "value": "recent"}, state, [], "")
        act(plugin, {"type": "name_mode", "value": "file"}, state, [], "")
        payload = payload_of(plugin, state, [], "")
        assert payload["sort_mode"] == "recent"
        assert payload["name_mode"] == "file"

    def test_an_unknown_sort_mode_falls_back(self, plugin, state):
        act(plugin, {"type": "sort", "value": "nonsense"}, state, [], "")
        assert payload_of(plugin, state, [], "")["sort_mode"] == "name"


class TestDefaultProfile:
    def test_set_and_clear(self, plugin, state):
        act(plugin, {"type": "profile_save", "name": "Mine"}, state, ["a.safetensors"], "0.8;0.4")
        act(plugin, {"type": "profile_default", "name": "Mine"}, state, [], "")
        assert payload_of(plugin, state, [], "")["default_profile"] == "Mine"

        # Choosing the same profile again toggles it off.
        act(plugin, {"type": "profile_default", "name": "Mine"}, state, [], "")
        assert payload_of(plugin, state, [], "")["default_profile"] == ""

    def test_deleting_the_default_clears_it(self, plugin, state):
        act(plugin, {"type": "profile_save", "name": "Mine"}, state, ["a.safetensors"], "1;1")
        act(plugin, {"type": "profile_default", "name": "Mine"}, state, [], "")
        act(plugin, {"type": "profile_delete", "name": "Mine"}, state, [], "")
        assert payload_of(plugin, state, [], "")["default_profile"] == ""

    def test_renaming_the_default_follows_it(self, plugin, state):
        act(plugin, {"type": "profile_save", "name": "Old"}, state, ["a.safetensors"], "1;1")
        act(plugin, {"type": "profile_default", "name": "Old"}, state, [], "")
        act(plugin, {"type": "profile_rename", "name": "Old", "new_name": "New"}, state, [], "")
        assert payload_of(plugin, state, [], "")["default_profile"] == "New"

    def test_an_unknown_profile_cannot_become_default(self, plugin, state):
        _, _, payload = act(plugin, {"type": "profile_default", "name": "Ghost"}, state, [], "")
        assert payload["status_warn"] is True
        assert payload["default_profile"] == ""


class TestModelChange:
    def test_switching_model_drops_per_model_caches(self, plugin, state):
        instance = plugin._instance("test")
        payload_of(plugin, state, LORAS, "0.8;0.4 1;1 1;1")
        assert instance.inventory_ids and instance.phase_memory

        plugin.on_model_change({"model_type": "wan22"}, "wan22")
        assert instance.inventory_ids == []
        assert instance.phase_memory == {}


class TestScheduleActions:
    """The timeline's action contract, end to end through the bridge."""

    LORAS = ["a.safetensors", "b.safetensors"]

    def _schedule(self, payload, lora_id, phase=0):
        return row_of(payload, lora_id)["phase_schedules"][phase]

    def test_an_imported_schedule_is_offered_as_regions(self, plugin, state):
        payload = spayload(plugin, state, self.LORAS, "1,0.8,0.4,0;0.7 1;1")
        row = row_of(payload, "a.safetensors")
        assert row["multiplier_kind"] == "scheduled"
        # One Phase guidance, so one editable phase however many the token holds.
        assert row["phase_values"] == [1.0]
        first = row["phase_schedules"][0]
        # Every non-zero run is a region; the trailing 0 is a gap.
        assert [(r["start"], r["end"], r["strength"]) for r in first["regions"]] == [
            (1, 1, 1.0), (2, 2, 0.8), (3, 3, 0.4)
        ]
        assert first["gap_strength"] == 0

    def test_a_drag_sets_several_steps_each_its_own_value_in_one_write(self, plugin, state):
        start = "0.5,0.5,0.5,0.5;1.23 1;1"
        _, mults, payload = sact(
            plugin,
            {"type": "schedule_set_values", "id": "a.safetensors", "phase": 0,
             "values": [[2, 0.75], [3, 0.62], [1, 0.56]]},
            state, self.LORAS, start, steps=4,
        )
        assert mults["value"].split()[0] == "0.56,0.75,0.62,0.5;1.23"
        assert self._schedule(payload, "a.safetensors")["values"] == [0.56, 0.75, 0.62, 0.5]

        # Pairs that are not a step and a strength are skipped, the rest apply;
        # a step past the run changes nothing.
        _, mults, _ = sact(
            plugin,
            {"type": "schedule_set_values", "id": "a.safetensors", "phase": 0,
             "values": [[4, 0.1], ["x", 1], [2, "nan"], [3], [9, 1], [1, 99]]},
            state, self.LORAS, mults["value"], steps=4,
        )
        assert mults["value"].split()[0] == "0.56,0.75,0.62,0.1;1.23"

        # Nothing usable: no write at all.
        _, mults, _ = sact(
            plugin,
            {"type": "schedule_set_values", "id": "a.safetensors", "phase": 0, "values": [["x", 1]]},
            state, self.LORAS, "0.5,0.5,0.5,0.5;1.23 1;1", steps=4,
        )
        assert "value" not in mults

    def test_values_on_a_phase_at_one_strength_are_refused(self, plugin, state):
        _, mults, payload = sact(
            plugin,
            {"type": "schedule_set_values", "id": "a.safetensors", "phase": 0, "values": [[1, 0.3]]},
            state, self.LORAS, "0.7;1.23 1;1", steps=4,
        )
        assert "value" not in mults
        assert payload["status_warn"] is True

    def test_rendering_an_imported_schedule_never_rewrites_it(self, plugin, state):
        raw = "1.0,0.80,0.400;0.7,0.5"
        for _ in range(3):
            payload = spayload(plugin, state, self.LORAS, raw + " 1;1")
            assert row_of(payload, "a.safetensors")["multiplier_raw"] == raw
        # No native write happened at all: the action returns no component update.
        choices, mults, _ = sact(plugin, {"type": "ready"}, state, self.LORAS, raw + " 1;1")
        assert "value" not in choices and "value" not in mults

    def test_one_strength_says_per_step_has_values_to_bring_back(self, plugin, state):
        start = "0.71;1.23 1;1"
        _, mults, payload = sact(
            plugin, {"type": "schedule_set_kind", "id": "a.safetensors", "phase": 0, "per_step": True},
            state, self.LORAS, start, steps=4,
        )
        stepped = mults["value"]
        assert stepped.split()[0] == "0.71,0.71,0.71,0.71;1.23"
        assert self._schedule(payload, "a.safetensors")["values"] == [0.71] * 4
        assert row_of(payload, "a.safetensors")["parked"][0] is False

        _, mults, payload = sact(
            plugin, {"type": "schedule_set_steps", "id": "a.safetensors", "phase": 0, "steps": [2], "value": -2},
            state, self.LORAS, stepped, steps=4,
        )
        stepped = mults["value"]
        assert stepped.split()[0] == "0.71,-2,0.71,0.71;1.23"

        _, mults, payload = sact(
            plugin, {"type": "schedule_set_kind", "id": "a.safetensors", "phase": 0, "per_step": False},
            state, self.LORAS, stepped, steps=4,
        )
        assert mults["value"] == start
        assert row_of(payload, "a.safetensors")["parked"][0] is True

        _, mults, payload = sact(
            plugin, {"type": "schedule_set_kind", "id": "a.safetensors", "phase": 0, "per_step": True},
            state, self.LORAS, start, steps=4,
        )
        assert mults["value"] == stepped
        assert row_of(payload, "a.safetensors")["parked"][0] is False

    def test_opening_a_schedule_does_not_change_the_native_token(self, plugin, state):
        choices, mults, payload = sact(
            plugin, {"type": "schedule_enable", "id": "a.safetensors", "phase": 0},
            state, self.LORAS, "0.71;1.23 1;1",
        )
        assert "value" not in mults
        schedule = self._schedule(payload, "a.safetensors", 0)
        assert schedule["base"] == 0.71
        assert schedule["regions"] == []
        # Not yet part of what WanGP is told.
        assert schedule["active"] is False

    def test_the_first_region_starts_at_the_strength_already_set(self, plugin, state):
        _, mults, _ = sact(
            plugin, {"type": "schedule_enable", "id": "a.safetensors", "phase": 0},
            state, self.LORAS, "0.71;1.23 1;1", steps=20,
        )
        # Opening the scheduler writes nothing at all.
        assert "value" not in mults

        _, mults, payload = sact(
            plugin, {"type": "schedule_add_region", "id": "a.safetensors", "phase": 0},
            state, self.LORAS, "0.71;1.23 1;1", steps=20,
        )
        schedule = self._schedule(payload, "a.safetensors", 0)
        region = schedule["regions"][0]
        assert region["strength"] == 0.71
        assert schedule["selected_region_id"] == region["id"]

        # Drawing it is already a schedule: covered slots carry the strength,
        # every other slot is zero.
        token = mults["value"].split()[0]
        assert token.startswith("0.71,0.71,0.71,0.71,0,0")
        assert token.endswith(";1.23")
        assert len(token.split(";")[0].split(",")) == 20

    def test_a_scheduled_phase_refuses_a_plain_strength_edit(self, plugin, state):
        _, mults, _ = sact(
            plugin, {"type": "set_strength", "id": "a.safetensors", "phase": 0, "value": 0.2},
            state, self.LORAS, "1,0.8,0.4,0;0.7,0.5,0.2,0 1;1",
        )
        assert "value" not in mults

        _, mults, payload = sact(
            plugin, {"type": "schedule_set_base", "id": "a.safetensors", "phase": 0, "value": 0.2},
            state, self.LORAS, "1,0.8,0.4,0;0.7,0.5,0.2,0 1;1",
        )
        assert "value" not in mults
        assert payload["status_warn"] is True
        assert "timeline" in payload["status"]

    def test_a_phase_the_mode_hides_keeps_its_value(self, plugin, state):
        """H3 carries two multiplier phases even in One Phase guidance, so the
        phase 2 someone tuned must survive editing phase 1's schedule."""
        payload = spayload(plugin, state, self.LORAS, "1,0.8;0.64 1;1")
        region = self._schedule(payload, "a.safetensors", 0)["regions"][0]
        _, mults, _ = sact(
            plugin,
            {"type": "schedule_set_region_strength", "id": "a.safetensors", "phase": 0,
             "region_id": region["id"], "value": 0.6},
            state, self.LORAS, "1,0.8;0.64 1;1",
        )
        assert mults["value"].split()[0] == "0.6,0.8;0.64"

    def test_clear_phase_returns_it_to_a_plain_strength(self, plugin, state):
        _, mults, payload = sact(
            plugin, {"type": "schedule_clear_phase", "id": "a.safetensors", "phase": 0},
            state, self.LORAS, "1,0.8,0.4;0.64 1;1",
        )
        # Back to a scalar, and the phase the mode hides is untouched.
        assert mults["value"].split()[0] == "1;0.64"
        assert self._schedule(payload, "a.safetensors", 0) is None

    def test_a_move_is_committed_with_collisions_resolved(self, plugin, state):
        payload = spayload(plugin, state, self.LORAS, "0,0,0.5,0.5,0.5,0,0.2,0.2 1;1")
        schedule = self._schedule(payload, "a.safetensors", 0)
        assert [(r["id"], r["start"], r["end"]) for r in schedule["regions"]] == [
            ("r1", 3, 5), ("r2", 7, 8)
        ]
        _, mults, payload = sact(
            plugin,
            {"type": "schedule_commit_region", "id": "a.safetensors", "phase": 0,
             "region_id": "r1", "start": 5, "end": 7, "keep_width": True},
            state, self.LORAS, "0,0,0.5,0.5,0.5,0,0.2,0.2 1;1",
        )
        assert mults["value"].split()[0] == "0,0,0,0,0.5,0.5,0.5,0.2"
        assert [(r["id"], r["start"], r["end"]) for r in
                self._schedule(payload, "a.safetensors", 0)["regions"]] == [("r1", 5, 7), ("r2", 8, 8)]

    def test_a_drag_beyond_the_end_is_clamped_not_rejected(self, plugin, state):
        _, mults, _ = sact(
            plugin,
            {"type": "schedule_commit_region", "id": "a.safetensors", "phase": 0,
             "region_id": "r1", "start": 7, "end": 12, "keep_width": True},
            state, self.LORAS, "0,0.4,0.4,0 1;1",
        )
        # Four slots, two-wide region: it can only reach 3-4.
        assert mults["value"].split()[0] == "0,0,0.4,0.4"

    def test_deleting_a_region_leaves_its_slots_at_zero(self, plugin, state):
        _, mults, payload = sact(
            plugin,
            {"type": "schedule_delete_region", "id": "a.safetensors", "phase": 0, "region_id": "r1"},
            state, self.LORAS, "0,0.5,0,0.2 1;1",
        )
        assert mults["value"].split()[0] == "0,0,0,0.2"
        regions = self._schedule(payload, "a.safetensors", 0)["regions"]
        assert [(r["start"], r["end"]) for r in regions] == [(4, 4)]

    def test_a_full_timeline_refuses_instead_of_overlapping(self, plugin, state):
        # One region across the whole timeline, then ask for another.
        _, mults, _ = sact(
            plugin,
            {"type": "schedule_commit_region", "id": "a.safetensors", "phase": 0,
             "region_id": "r1", "start": 1, "end": 3},
            state, self.LORAS, "0,0.4,0.4 1;1")
        assert mults["value"].split()[0] == "0.4,0.4,0.4"

        _, mults, payload = sact(
            plugin, {"type": "schedule_add_region", "id": "a.safetensors", "phase": 0},
            state, self.LORAS, "0.4,0.4,0.4 1;1",
        )
        assert "value" not in mults
        assert payload["status_warn"] is True
        assert "full" in payload["status"]
        schedule = self._schedule(payload, "a.safetensors", 0)
        assert [(r["start"], r["end"]) for r in schedule["regions"]] == [(1, 3)]

    def test_region_ids_survive_a_round_trip(self, plugin, state):
        multipliers = "1,0.5,1,0.2 1;1"
        first = spayload(plugin, state, self.LORAS, multipliers)
        ids = [r["id"] for r in self._schedule(first, "a.safetensors", 0)["regions"]]
        again = spayload(plugin, state, self.LORAS, multipliers)
        assert [r["id"] for r in self._schedule(again, "a.safetensors", 0)["regions"]] == ids

    def test_a_shared_schedule_may_claim_exact_global_steps(self, plugin, state):
        values = ",".join(["0.8"] * 29 + ["0.2"])
        payload = spayload(plugin, state, self.LORAS, values + " 1;1", steps=30)
        schedule = self._schedule(payload, "a.safetensors", 0)
        assert schedule["shared"] is True
        assert schedule["slots"] == 30
        assert schedule["coordinate_mode"] == "global_exact"
        assert payload["steps"] == 30

    def test_a_phase_specific_schedule_never_claims_global_steps(self, plugin, state):
        """Where phases are cut from one run, phase 1's steps are not the run's."""
        plugin.get_model_def = lambda model_type: SWITCHED_MODEL_DEF
        payload = spayload(plugin, state, self.LORAS, "1,0.8;0.7,0.5 1;1", steps=30)
        assert self._schedule(payload, "a.safetensors", 0)["coordinate_mode"] == "phase_relative"
        assert payload["phase_boundaries_known"] is False

    def test_a_shared_schedule_at_a_coarser_resolution_stays_relative(self, plugin, state):
        payload = spayload(plugin, state, self.LORAS, "1,0.8,0.4 1;1", steps=30)
        assert self._schedule(payload, "a.safetensors", 0)["coordinate_mode"] == "phase_relative"

    def test_a_new_shared_timeline_uses_the_step_count(self, plugin, state):
        # A one-phase model: a comma list can only mean the whole run, so the
        # timeline is one slot per inference step.
        plugin.get_model_def = lambda model_type: {"guidance_max_phases": 1}
        _, _, payload = sact(
            plugin, {"type": "schedule_enable", "id": "a.safetensors", "phase": 0},
            state, self.LORAS, "0.8 1", guidance=1, steps=24,
        )
        schedule = self._schedule(payload, "a.safetensors", 0)
        assert schedule["shared"] is True
        assert schedule["slots"] == 24 and schedule["coordinate_mode"] == "global_exact"

    def test_scheduling_is_refused_with_more_than_one_guidance_phase(self, plugin, state):
        """On a model whose phases are cut from one run, WanGP squeezes each
        phase's values into that phase, so a timeline there would not be
        showing what runs."""
        plugin.get_model_def = lambda model_type: SWITCHED_MODEL_DEF
        _, mults, payload = sact(
            plugin, {"type": "schedule_enable", "id": "a.safetensors", "phase": 0},
            state, self.LORAS, "0.8;0.5 1;1", guidance=2, steps=24,
        )
        assert "value" not in mults
        assert payload["scheduling_enabled"] is False
        assert payload["status_warn"] is True
        assert row_of(payload, "a.safetensors")["phase_schedules"] == []

    def test_h3_carries_phase_1_through_every_phase_mode(self, plugin, state):
        """The reported bug: entering Two Phases emptied a scheduled phase 1.
        On H3 phase 1 is the same full-length pass in every mode."""
        multipliers = "0,-2,0,0;1 0.7;0.5"
        for guidance in (1, 2, "2~", 1, 2):
            payload = payload_of(plugin, state, self.LORAS, multipliers, guidance, steps=4, steps2=3)
            assert payload["scheduling_enabled"] is True
            assert payload["schedules_out_of_sync"] is False
            row = row_of(payload, "a.safetensors")
            first = row["phase_schedules"][0]
            assert first["slots"] == 4
            assert [(r["start"], r["end"], r["strength"]) for r in first["regions"]] == [(2, 2, -2.0)]
            _, mults, _ = act(plugin, {"type": "schedule_resync"}, state, self.LORAS, multipliers,
                              guidance, steps=4, steps2=3)
            assert "value" not in mults            # nothing to rewrite

    def test_h3_stage_2_follows_phase_2_steps(self, plugin, state):
        _, _, payload = act(plugin, {"type": "schedule_enable", "id": "a.safetensors", "phase": 1},
                            state, self.LORAS, "0,-2,0,0;1 1;1", 2, steps=4, steps2=3)
        assert self._schedule(payload, "a.safetensors", 1)["slots"] == 3
        _, mults, payload = act(plugin, {"type": "schedule_add_region", "id": "a.safetensors",
                                         "phase": 1, "start": 3, "end": 3},
                                state, self.LORAS, "0,-2,0,0;1 1;1", 2, steps=4, steps2=3)
        assert mults["value"].split()[0] == "0,-2,0,0;0,0,1"

        token = mults["value"]
        payload = payload_of(plugin, state, self.LORAS, token, 2, steps=4, steps2=5)
        assert payload["schedules_out_of_sync"] is True
        _, mults, payload = act(plugin, {"type": "schedule_resync"}, state, self.LORAS, token,
                                2, steps=4, steps2=5)
        # Drawn step by step, so more steps arrive empty at the end.
        assert mults["value"].split()[0] == "0,-2,0,0;0,0,1,0,0"
        assert self._schedule(payload, "a.safetensors", 1)["slots"] == 5

    def test_an_empty_timeline_follows_the_step_counter(self, plugin, state):
        sact(plugin, {"type": "schedule_enable", "id": "a.safetensors", "phase": 0},
            state, self.LORAS, "0.8 1", guidance=1, steps=30)
        payload = spayload(plugin, state, self.LORAS, "0.8 1", guidance=1, steps=45)
        assert self._schedule(payload, "a.safetensors", 0)["slots"] == 45

    def test_a_drawn_timeline_keeps_its_own_length(self, plugin, state):
        """Its length is in the token; re-gridding it is an explicit choice."""
        payload = spayload(plugin, state, self.LORAS, "0,0,0.5,0.5;0.7 1;1", steps=30)
        schedule = self._schedule(payload, "a.safetensors", 0)
        assert schedule["slots"] == 4
        assert schedule["active"] is True

    def test_a_drawn_region_lands_where_it_was_drawn(self, plugin, state):
        sact(plugin, {"type": "schedule_enable", "id": "a.safetensors", "phase": 0},
            state, self.LORAS, "0.4;0.5 1;1", steps=10)
        _, _, payload = sact(
            plugin,
            {"type": "schedule_add_region", "id": "a.safetensors", "phase": 0,
             "start": 3, "end": 6},
            state, self.LORAS, "0.4;0.5 1;1", steps=10,
        )
        region = self._schedule(payload, "a.safetensors", 0)["regions"][0]
        assert (region["start"], region["end"]) == (3, 6)
        assert region["strength"] == 0.4          # the strength already set

    def test_a_tap_draws_a_region_of_the_default_width(self, plugin, state):
        sact(plugin, {"type": "schedule_enable", "id": "a.safetensors", "phase": 0},
            state, self.LORAS, "0.4;0.5 1;1", steps=20)
        _, _, payload = sact(
            plugin,
            {"type": "schedule_add_region", "id": "a.safetensors", "phase": 0, "start": 6},
            state, self.LORAS, "0.4;0.5 1;1", steps=20,
        )
        region = self._schedule(payload, "a.safetensors", 0)["regions"][0]
        assert region["start"] == 6
        assert 2 <= region["end"] - region["start"] + 1 <= 6

    def test_drawing_stops_at_the_neighbouring_region(self, plugin, state):
        # 0,0,0.5,0.5,0,0 -> one region at slots 3-4; drawing from slot 1 across
        # it must stop at slot 2 rather than swallowing it.
        _, mults, payload = sact(
            plugin,
            {"type": "schedule_add_region", "id": "a.safetensors", "phase": 0,
             "start": 1, "end": 5},
            state, self.LORAS, "0,0,0.5,0.5,0,0;0.7 1;1", steps=6,
        )
        regions = [(r["start"], r["end"]) for r in
                   self._schedule(payload, "a.safetensors", 0)["regions"]]
        assert (3, 4) in regions
        assert (1, 2) in regions

    def test_drawing_on_top_of_a_region_falls_back_to_free_space(self, plugin, state):
        _, _, payload = sact(
            plugin,
            {"type": "schedule_add_region", "id": "a.safetensors", "phase": 0,
             "start": 3, "end": 4},
            state, self.LORAS, "0,0,0.5,0.5,0,0;0.7 1;1", steps=6,
        )
        regions = [(r["start"], r["end"]) for r in
                   self._schedule(payload, "a.safetensors", 0)["regions"]]
        assert (3, 4) in regions                       # the existing one is intact
        assert len(regions) == 2
        assert all(left[1] < right[0] or right[1] < left[0]
                   for left in regions for right in regions if left != right)

    def test_an_ambiguous_multi_phase_schedule_is_read_only(self, plugin, state):
        three_phase = dict(H3_MODEL_DEF, guidance_max_phases=3, lora_multiplier_phases=3)
        plugin.get_model_def = lambda model_type: three_phase
        payload = spayload(plugin, state, self.LORAS, "0.9,0.8;1,1 1", guidance=3)
        row = row_of(payload, "a.safetensors")
        assert row["multiplier_kind"] == "advanced"
        assert row["advanced_preserved"] is True
        assert "3-phase" in row["schedule_reason"]

        # And an edit to it is refused with an explanation, not applied.
        _, mults, payload = sact(
            plugin, {"type": "schedule_add_region", "id": "a.safetensors", "phase": 0},
            state, self.LORAS, "0.9,0.8;1,1 1", guidance=3,
        )
        assert "value" not in mults
        assert payload["status_warn"] is True

    def test_normalising_is_explicit_and_rewrites_the_token(self, plugin, state):
        _, mults, payload = sact(
            plugin,
            {"type": "schedule_normalize", "id": "a.safetensors", "phase": 0, "slots": 8},
            state, self.LORAS, "1,0.5 1;1",
        )
        assert mults["value"].split()[0] == "1,1,1,1,0.5,0.5,0.5,0.5"
        assert self._schedule(payload, "a.safetensors", 0)["slots"] == 8

    def test_a_schedule_survives_a_model_switch_that_keeps_the_capacity(self, plugin, state):
        multipliers = "1,0.5,0.2 1;1"
        payload = spayload(plugin, state, self.LORAS, multipliers, guidance=1)
        row = row_of(payload, "a.safetensors")
        assert row["multiplier_kind"] == "scheduled"
        assert len(row["phase_schedules"]) == 1

    def test_schedules_are_dropped_when_the_lora_leaves_the_stack(self, plugin, state):
        instance = plugin._instance("test")
        spayload(plugin, state, self.LORAS, "1,0.5,0.2 1;1")
        assert instance.schedules
        spayload(plugin, state, ["b.safetensors"], "1;1")
        assert not [key for key in instance.schedules if key[0] == "a.safetensors"]

    def test_a_profile_round_trips_a_scheduled_token(self, plugin, state):
        sact(plugin, {"type": "profile_save", "name": "sched"}, state, self.LORAS,
            "1,0.8,0.4;0.7 1;1")
        _, mults, _ = sact(plugin, {"type": "profile_recall", "name": "sched"}, state, [], "")
        assert mults["value"].split()[0] == "1,0.8,0.4;0.7"

    def test_switching_off_and_on_keeps_a_schedule(self, plugin, state):
        _, off, _ = sact(plugin, {"type": "disable_all"}, state, self.LORAS, "1,0.8,0.4;0.7 1;1")
        _, mults, _ = sact(plugin, {"type": "enable_all"}, state, [], off["value"])
        assert mults["value"].split()[0] == "1,0.8,0.4;0.7"

    def test_the_slider_grid_and_precision_are_published(self, plugin, state):
        payload = spayload(plugin, state, [], "")
        assert payload["slider_step"] == 0.05
        assert payload["nudge_step"] == 0.01
        assert payload["value_decimals"] == 4
        assert payload["schedule_slot_limits"]["max"] >= 30


class TestImportSafety:
    """What an existing install's multipliers go through when this build reads them.

    Nothing here needs a converter: the panel derives regions from the token and
    those regions say the same thing back, so a schedule written by WanGP, a
    preset, an .lset file or a hand edit is rendered, never rewritten.
    """

    LORAS = ["a.safetensors", "b.safetensors"]

    #: Shapes a real install can hold, including ones the editor's own model
    #: would never produce.
    CORPUS = [
        "1;1",
        "0.71;1.23",
        "1,0.8,0.4,0;0.7,0.5,0.2,0",          # WanGP's documented form
        "0.9,0.8;1.2,1.1",
        "1;0.7,0.5,0.2",                       # scalar phase + scheduled phase
        "0,0,0.5,0.5,0",                       # off, then on, then off
        "0.5,0.5,0.5",                         # flat and non-zero
        "0,0,0",                               # flat and off
        "1.0,0.80,0.400;0.7",                  # trailing zeros the codec would trim
        "1.4,-0.5;0.125",                      # out of range and fine decimals
        "0.5:0.9;1",                           # branch syntax, never editable
        "1,0.5,0.25",                          # shared across phases
    ]

    @pytest.mark.parametrize("token", CORPUS)
    def test_rendering_never_touches_the_multiplier(self, plugin, state, token):
        multipliers = token + " 1;1"
        for _ in range(3):
            payload = payload_of(plugin, state, self.LORAS, multipliers, steps=30)
            assert row_of(payload, "a.safetensors")["multiplier_raw"] == token

        # And no action that only looks at it writes anything back.
        for action in (
            {"type": "ready"},
            {"type": "sort", "value": "recent"},
            {"type": "zoom", "value": 120},
        ):
            choices, mults, _ = act(plugin, action, state, self.LORAS, multipliers, steps=30)
            assert "value" not in choices and "value" not in mults

    @pytest.mark.parametrize("token", CORPUS)
    def test_what_the_editor_shows_is_what_the_token_says(self, plugin, state, token):
        """Regions compiled back must equal the values WanGP was given."""
        multipliers = token + " 1;1"
        payload = payload_of(plugin, state, self.LORAS, multipliers, steps=30)
        row = row_of(payload, "a.safetensors")
        if row["multiplier_kind"] != "scheduled":
            return

        declared = [part.split(",") for part in token.split(";")]
        for index, schedule in enumerate(row["phase_schedules"] or []):
            if schedule is None:
                continue
            source = declared[0] if row["schedule_shared"] else declared[index]
            if len(source) < 2:
                continue
            rebuilt = [schedule["gap_strength"]] * schedule["slots"]
            for region in schedule["regions"]:
                for slot in range(region["start"], region["end"] + 1):
                    rebuilt[slot - 1] = region["strength"]
            assert rebuilt == [float(value) for value in source]

    def test_opening_the_scheduler_on_an_imported_schedule_writes_nothing(self, plugin, state):
        multipliers = "1,0.8,0.4,0;0.7,0.5,0.2,0 1;1"
        for phase in (0, 1):
            choices, mults, payload = act(
                plugin, {"type": "schedule_enable", "id": "a.safetensors", "phase": phase},
                state, self.LORAS, multipliers, steps=30,
            )
            assert "value" not in choices and "value" not in mults
            assert row_of(payload, "a.safetensors")["multiplier_raw"] == "1,0.8,0.4,0;0.7,0.5,0.2,0"

    def test_an_accelerator_managed_stack_with_a_schedule_survives(self, plugin, state):
        multipliers = "1;1|1,0.8,0.4,0"
        payload = payload_of(plugin, state, self.LORAS, multipliers, steps=30)
        assert row_of(payload, "b.safetensors")["multiplier_kind"] == "scheduled"
        _, mults, _ = act(
            plugin, {"type": "set_strength", "id": "a.safetensors", "phase": 0, "value": 0.5},
            state, self.LORAS, multipliers, steps=30,
        )
        # The bar stayed put and the schedule to its right is untouched.
        assert mults["value"] == "0.5;1|1,0.8,0.4,0"

    def test_a_profile_and_a_disable_restore_cycle_preserve_zeros(self, plugin, state):
        multipliers = "0,0,0.5,0.5,0;0.7 1;1"
        act(plugin, {"type": "profile_save", "name": "zeros"}, state, self.LORAS, multipliers)
        _, mults, _ = act(plugin, {"type": "profile_recall", "name": "zeros"}, state, [], "")
        assert mults["value"].split()[0] == "0,0,0.5,0.5,0;0.7"

        _, off, _ = act(plugin, {"type": "disable_all"}, state, self.LORAS, multipliers)
        _, mults, _ = act(plugin, {"type": "enable_all"}, state, [], off["value"])
        assert mults["value"].split()[0] == "0,0,0.5,0.5,0;0.7"

    def test_editing_a_token_canonicalises_its_formatting_but_not_its_values(self, plugin, state):
        """The one rewrite there is, and only once an edit actually happens."""
        multipliers = "1.0,0.80,0.400;0.7 1;1"
        payload = payload_of(plugin, state, self.LORAS, multipliers, steps=30)
        assert row_of(payload, "a.safetensors")["multiplier_raw"] == "1.0,0.80,0.400;0.7"

        _, mults, _ = act(
            plugin, {"type": "set_strength", "id": "a.safetensors", "phase": 1, "value": 0.6},
            state, self.LORAS, multipliers, steps=30,
        )
        written = mults["value"].split()[0]
        assert written == "1,0.8,0.4;0.6"
        # Same numbers, spelled the way the serialiser spells them.
        assert [float(value) for value in written.split(";")[0].split(",")] == [1.0, 0.80, 0.400]


class TestStepCountSync:
    """Timelines follow num_inference_steps, live, without being asked.

    One Phase throughout: it is the only mode where a schedule is step-exact,
    and so the only mode the editor offers one in.
    """

    LORAS = ["a.safetensors", "b.safetensors"]

    def _drawn(self, plugin, state, multipliers, steps):
        """A schedule the panel authored, so it is step-aligned."""
        payload = payload_of(plugin, state, self.LORAS, multipliers, guidance=1, steps=steps)
        region = row_of(payload, "a.safetensors")["phase_schedules"][0]["regions"][0]
        _, mults, _ = act(
            plugin,
            {"type": "schedule_set_region_strength", "id": "a.safetensors", "phase": 0,
             "region_id": region["id"], "value": region["strength"]},
            state, self.LORAS, multipliers, guidance=1, steps=steps,
        )
        return mults.get("value", multipliers)

    def _resync(self, plugin, state, multipliers, steps):
        _, mults, payload = act(
            plugin, {"type": "schedule_resync"}, state, self.LORAS, multipliers,
            guidance=1, steps=steps,
        )
        return mults.get("value", multipliers), payload

    def test_a_longer_run_inherits_what_was_there(self, plugin, state):
        multipliers = self._drawn(plugin, state, "1,0.8,0.4,0.2 1;1", 4)
        written, _ = self._resync(plugin, state, multipliers, 5)
        assert written.split()[0] == "1,0.8,0.4,0.2,0"

    def test_a_shorter_run_drops_only_the_steps_that_are_gone(self, plugin, state):
        multipliers = self._drawn(plugin, state, "1,0.8,0.4,0.2 1;1", 4)
        written, _ = self._resync(plugin, state, multipliers, 3)
        assert written.split()[0] == "1,0.8,0.4"

    def test_a_region_straddling_the_new_end_is_clipped(self, plugin, state):
        multipliers = self._drawn(plugin, state, "0,0.5,0.5,0.5,0.5 1;1", 5)
        written, _ = self._resync(plugin, state, multipliers, 3)
        assert written.split()[0] == "0,0.5,0.5"

    def test_a_shorter_run_and_back_gives_the_schedule_back(self, plugin, state):
        """Lowering the count hides the end of a schedule; it does not delete it."""
        multipliers = self._drawn(plugin, state, "1,0.8,0.4,0.2 1;1", 4)
        shorter, _ = self._resync(plugin, state, multipliers, 2)
        assert shorter.split()[0] == "1,0.8"
        restored, _ = self._resync(plugin, state, shorter, 4)
        assert restored.split()[0] == "1,0.8,0.4,0.2"

    def test_the_timeline_shows_only_what_the_run_reaches(self, plugin, state):
        """The rest is kept, and the payload says how far it goes."""
        multipliers = self._drawn(plugin, state, "0,0.5,0.5,0.5,0.5 1;1", 5)
        written, payload = self._resync(plugin, state, multipliers, 3)
        schedule = row_of(payload, "a.safetensors")["phase_schedules"][0]
        assert schedule["slots"] == 3
        assert [(r["start"], r["end"]) for r in schedule["regions"]] == [(2, 3)]
        assert schedule["drawn_past_end"] == 5

        _, payload = self._resync(plugin, state, written, 5)
        assert row_of(payload, "a.safetensors")["phase_schedules"][0]["drawn_past_end"] == 0

    def test_the_panel_asks_for_a_resync_and_then_stops(self, plugin, state):
        """The flag drives one round trip, not a loop."""
        multipliers = self._drawn(plugin, state, "1,0.8,0.4,0.2 1;1", 4)
        assert payload_of(plugin, state, self.LORAS, multipliers,
                          guidance=1, steps=9)["schedules_out_of_sync"]

        written, payload = self._resync(plugin, state, multipliers, 9)
        assert payload["schedules_out_of_sync"] is False
        assert len(written.split()[0].split(",")) == 9

        # Asking again changes nothing.
        again, _ = self._resync(plugin, state, written, 9)
        assert again.split()[0] == written.split()[0]

    def test_every_lora_and_phase_follows_at_once(self, plugin, state):
        multipliers = "1,0.8 0.2,0.2,0.2 "
        # Author both so they are step-aligned, then move the counter.
        for lora in self.LORAS:
            payload = payload_of(plugin, state, self.LORAS, multipliers, guidance=1, steps=2)
            row = row_of(payload, lora)
            for phase, schedule in enumerate(row["phase_schedules"] or []):
                if not schedule or not schedule["regions"]:
                    continue
                _, mults, _ = act(
                    plugin,
                    {"type": "schedule_set_region_strength", "id": lora, "phase": phase,
                     "region_id": schedule["regions"][0]["id"],
                     "value": schedule["regions"][0]["strength"]},
                    state, self.LORAS, multipliers, guidance=1, steps=2,
                )
                multipliers = mults.get("value", multipliers)

        written, payload = self._resync(plugin, state, multipliers, 4)
        first, second = written.split()[0], written.split()[1]
        assert len(first.split(";")[0].split(",")) == 4
        assert len(second.split(";")[0].split(",")) == 4
        assert payload["schedules_out_of_sync"] is False

    def test_an_untouched_import_is_resampled_not_truncated(self, plugin, state):
        """WanGP spreads it across the run; truncating would change the render."""
        written, _ = self._resync(plugin, state, "1,0.8,0.4,0 1;1", 12)
        assert written.split()[0] == "1,1,1,0.8,0.8,0.8,0.4,0.4,0.4,0,0,0"

    def test_a_read_only_multiplier_is_never_refitted(self, plugin, state):
        for token in ("0.5:0.9", "1"):
            _, mults, _ = act(
                plugin, {"type": "schedule_resync"}, state, self.LORAS,
                token + " 1", guidance=1, steps=12,
            )
            assert "value" not in mults

    def test_an_over_long_schedule_is_left_preserved(self, plugin, state):
        long_token = ",".join(["0.5"] * 200)
        _, mults, payload = act(
            plugin, {"type": "schedule_resync"}, state, self.LORAS,
            long_token + " 1", guidance=1, steps=12,
        )
        assert "value" not in mults
        assert row_of(payload, "a.safetensors")["phase_schedules"][0]["editable"] is False

    def test_a_step_count_beyond_the_ceiling_settles(self, plugin, state):
        """It must stop asking rather than never matching."""
        multipliers = self._drawn(plugin, state, "1,0.8,0.4,0.2 1;1", 4)
        written, payload = self._resync(plugin, state, multipliers, 10_000)
        assert payload["schedules_out_of_sync"] is False
        assert len(written.split()[0].split(",")) == 120

    def test_nothing_happens_when_the_step_count_is_unknown(self, plugin, state):
        multipliers = "1,0.8,0.4,0.2 1"
        payload = payload_of(plugin, state, self.LORAS, multipliers, guidance=1)
        assert payload["schedules_out_of_sync"] is False
        _, mults, _ = act(plugin, {"type": "schedule_resync"}, state, self.LORAS,
                          multipliers, guidance=1)
        assert "value" not in mults

    def test_an_empty_timeline_needs_no_write_to_follow(self, plugin, state):
        act(plugin, {"type": "schedule_enable", "id": "a.safetensors", "phase": 0},
            state, self.LORAS, "0.8 1", guidance=1, steps=10)
        payload = payload_of(plugin, state, self.LORAS, "0.8 1", guidance=1, steps=25)
        schedule = row_of(payload, "a.safetensors")["phase_schedules"][0]
        assert schedule["slots"] == 25
        assert payload["schedules_out_of_sync"] is False


LTX23_DISTILLED = {
    "architecture": "ltx2_22B", "ltx2_pipeline": "distilled", "guidance_max_phases": 2,
    "visible_phases": 0, "lock_inference_steps": True, "ltx2_22B_class": True,
}
LTX25_DEV = {
    "architecture": "ltx2_25_22B", "guidance_max_phases": 2, "visible_phases": 1,
    "ltx2_22B_class": True,
}


class TestLtxScheduling:
    """LTX-2 through the bridge, in WanGP's own default of Two Phases."""

    LORAS = ["a.safetensors", "b.safetensors"]

    @pytest.fixture
    def ltx(self, plugin):
        plugin.get_model_def = lambda model_type: LTX23_DISTILLED
        return plugin

    def _settle(self, plugin, state, multipliers, guidance, steps, sampler=None):
        """A payload, and the resync the browser answers it with."""
        payload = payload_of(plugin, state, self.LORAS, multipliers, guidance, steps, sampler)
        if payload["schedules_out_of_sync"]:
            _, mults, payload = act(
                plugin, {"type": "schedule_resync"}, state, self.LORAS, multipliers,
                guidance, steps, sampler,
            )
            multipliers = mults.get("value", multipliers)
        return multipliers, payload

    def _draw(self, plugin, state, multipliers, phase, start, end, guidance=2, steps=8, sampler=None):
        act(plugin, {"type": "schedule_enable", "id": "a.safetensors", "phase": phase},
            state, self.LORAS, multipliers, guidance, steps, sampler)
        _, mults, payload = act(
            plugin,
            {"type": "schedule_add_region", "id": "a.safetensors", "phase": phase,
             "start": start, "end": end},
            state, self.LORAS, multipliers, guidance, steps, sampler,
        )
        return mults.get("value", multipliers), payload

    def test_two_phases_offer_a_timeline_per_stage(self, ltx, state):
        payload = payload_of(ltx, state, self.LORAS, "1;1 1;1", guidance=2, steps=8)
        assert payload["scheduling_enabled"] is True
        assert payload["phase_steps"] == [8, 3]
        assert payload["phase_boundaries_known"] is True

        multipliers, _ = self._draw(ltx, state, "1;1 1;1", 0, 1, 4)
        multipliers, payload = self._draw(ltx, state, multipliers, 1, 2, 3)
        assert multipliers.split()[0] == "1,1,1,1,0,0,0,0;0,1,1"

        first, second = row_of(payload, "a.safetensors")["phase_schedules"]
        assert (first["slots"], first["stage"], first["stage_count"]) == (8, 1, 2)
        assert (second["slots"], second["stage"], second["stage_steps"]) == (3, 2, 3)
        assert first["coordinate_mode"] == second["coordinate_mode"] == "stage_exact"

    def test_a_schedule_is_never_reset_by_two_phases(self, ltx, state):
        multipliers, payload = self._settle(ltx, state, "1,1,1,1,0,0,0,0;1,1,0 1;1", 2, 8)
        assert multipliers.split()[0] == "1,1,1,1,0,0,0,0;1,1,0"
        assert row_of(payload, "a.safetensors")["multiplier_kind"] == "scheduled"

    def test_one_phase_and_back_keeps_every_token_valid_and_starts_stage_2_empty(self, ltx, state):
        start = "1,1,1,1,0,0,0,0;1,1,0 0.7;0.3"
        one, payload = self._settle(ltx, state, start, guidance=1, steps=8)
        # WanGP refuses a ';' token in One Phase; these it accepts.
        assert one == "1,1,1,1,0,0,0,0 0.7"
        schedule = row_of(payload, "a.safetensors")["phase_schedules"][0]
        assert (schedule["slots"], schedule["coordinate_mode"]) == (8, "global_exact")
        assert payload["schedules_out_of_sync"] is False

        two, _ = self._settle(ltx, state, one, guidance=2, steps=8)
        # The plain strength comes back; the refinement schedule starts empty.
        assert two == "1,1,1,1,0,0,0,0;0 0.7;0.3"

    def test_a_schedule_off_at_the_end_of_stage_1_enters_two_phases_with_stage_2_empty(self, ltx, state):
        multipliers, _ = self._settle(ltx, state, "1 1", guidance=1, steps=8)
        multipliers, _ = self._draw(ltx, state, multipliers, 0, 1, 4, guidance=1)
        assert multipliers.split()[0] == "1,1,1,1,0,0,0,0"

        multipliers, payload = self._settle(ltx, state, multipliers, guidance=2, steps=8)
        # Not the same list run in both stages -- WanGP would squeeze the
        # eight steps into the refinement's three -- and stage 1 is off at
        # steps 6-8, the noise levels stage 2 runs, so there is nothing to carry.
        assert multipliers == "1,1,1,1,0,0,0,0;0 1;1"
        assert payload["schedules_out_of_sync"] is False
        assert payload["status"] == (
            "Two Phases: stage 2 of each scheduled LoRA copies its stage 1 steps 6-8, "
            "matched by noise level."
        )
        row = row_of(payload, "a.safetensors")
        assert row["schedule_shared"] is False
        assert row["phase_values"] == [1.0, 0.0]
        first, second = row["phase_schedules"]
        assert (first["slots"], first["stage"], first["coordinate_mode"]) == (8, 1, "stage_exact")
        assert [(r["start"], r["end"]) for r in first["regions"]] == [(1, 4)]
        assert second is None

        # Stage 2 is a timeline of its own, three steps, drawn at full strength.
        multipliers, payload = self._draw(ltx, state, multipliers, 1, 3, 3)
        assert multipliers == "1,1,1,1,0,0,0,0;0,0,1 1;1"
        second = row_of(payload, "a.safetensors")["phase_schedules"][1]
        assert (second["slots"], second["stage"], second["regions"][0]["strength"]) == (3, 2, 1.0)

    @pytest.mark.parametrize("one_phase, stage_2", [
        ("0,0,0,0,0,0,0,1", "0,0,1"),            # the last step on: refine step 3
        ("0,0,0,0,1,1,1,1", "1,1,1"),
        ("1,1,1,1,0.8,0.6,0.4,0.2", "0.6,0.4,0.2"),
    ])
    def test_entering_two_phases_carries_the_end_of_stage_1_into_stage_2(
        self, ltx, state, one_phase, stage_2
    ):
        multipliers, _ = self._settle(ltx, state, one_phase + " 1", guidance=1, steps=8)
        assert multipliers == one_phase + " 1"
        multipliers, payload = self._settle(ltx, state, multipliers, guidance=2, steps=8)
        assert multipliers == f"{one_phase};{stage_2} 1;1"
        assert payload["schedules_out_of_sync"] is False
        row = row_of(payload, "a.safetensors")
        second = row["phase_schedules"][1]
        assert (second["slots"], second["stage"], second["base"]) == (3, 2, 0.0)
        assert second["active"] is True
        assert row["stage_2_fill"] is None              # already drawn

        # Clear phase empties it again, as it was before the fill.
        _, mults, payload = act(
            ltx, {"type": "schedule_clear_phase", "id": "a.safetensors", "phase": 1},
            state, self.LORAS, multipliers, 2, 8,
        )
        assert mults["value"] == f"{one_phase};0 1;1"

    def test_entering_two_phases_on_dev_holds_the_strength_stage_1_ends_at(self, plugin, state):
        plugin.get_model_def = lambda model_type: LTX25_DEV
        stage_1 = ",".join(["0"] * 20 + ["1"] * 10)
        multipliers, payload = self._settle(plugin, state, stage_1 + " 1", 2, 30, "euler")
        assert multipliers == stage_1 + ";1,1,1 1;1"
        assert payload["status"] == (
            "Two Phases: stage 2 of each scheduled LoRA holds the strength its stage 1 ends at."
        )

    def test_a_late_one_phase_token_refills_stage_2_the_same(self, ltx, state):
        """The switch's events arrive in any order; each fit gives one answer."""
        first, _ = self._settle(ltx, state, "0,0,0,0,0,0,0,1 1", guidance=2, steps=8)
        again, _ = self._settle(ltx, state, "0,0,0,0,0,0,0,1 1", guidance=2, steps=8)
        assert first == again == "0,0,0,0,0,0,0,1;0,0,1 1;1"

    def test_a_fit_that_fills_nothing_says_nothing_about_stage_2(self, ltx, state):
        """A plain strength coming back next to a LoRA that already has both
        stages: no stage 2 was filled, so the note does not say one was."""
        one, _ = self._settle(ltx, state, "1;1 0.8;0.4", guidance=1, steps=8)
        assert one == "1 0.8"
        two, payload = self._settle(ltx, state, "0,0,0,0,0,0,0,1;0,0,1 0.8", guidance=2, steps=8)
        assert two == "0,0,0,0,0,0,0,1;0,0,1 0.8;0.4"
        assert payload["status"] == (
            "Multipliers now match the phase mode; anything it hides comes back with it."
        )

    def test_one_phase_says_a_scheduled_stage_2_will_not_come_back(self, ltx, state):
        """Only stage 2 was scheduled: nothing scheduled is left after the cut,
        and the note still has to say so."""
        one, payload = self._settle(ltx, state, "0.5;0,0,1 1;1", guidance=1, steps=8)
        assert one == "0.5 1"
        assert "scheduled LoRAs fill stage 2 from stage 1 again" in payload["status"]
        two, _ = self._settle(ltx, state, one, guidance=2, steps=8)
        assert two.split()[0] == "0.5;0.5"      # plain: one strength, both stages

    def test_plain_loras_alone_get_the_generic_note(self, ltx, state):
        one, _ = self._settle(ltx, state, "0.8;0.4 1", guidance=1, steps=8)
        assert one == "0.8 1"
        two, payload = self._settle(ltx, state, one, guidance=2, steps=8)
        assert two == "0.8;0.4 1;1"
        assert payload["status"] == (
            "Multipliers now match the phase mode; anything it hides comes back with it."
        )

    def test_fill_from_stage_1_draws_stage_2_from_steps_6_to_8(self, ltx, state):
        multipliers = "1,1,1,1,0.8,0.6,0.4,0.2;0 1;1"
        payload = payload_of(ltx, state, self.LORAS, multipliers, guidance=2, steps=8)
        offer = row_of(payload, "a.safetensors")["stage_2_fill"]
        assert (offer["values"], offer["steps"], offer["empty"]) == ([0.6, 0.4, 0.2], [6, 7, 8], False)
        assert row_of(payload, "b.safetensors")["stage_2_fill"] is None

        _, mults, payload = act(
            ltx, {"type": "schedule_fill_stage_2", "id": "a.safetensors"},
            state, self.LORAS, multipliers, 2, 8,
        )
        assert mults["value"] == "1,1,1,1,0.8,0.6,0.4,0.2;0.6,0.4,0.2 1;1"
        assert payload["status"] == "Stage 2 filled from stage 1's steps 6-8, matched by noise level."
        row = row_of(payload, "a.safetensors")
        assert row["stage_2_fill"] is None
        second = row["phase_schedules"][1]
        assert [(r["start"], r["strength"]) for r in second["regions"]] == [(1, 0.6), (2, 0.4), (3, 0.2)]

    def test_nothing_to_carry_is_reported_and_writes_nothing(self, ltx, state):
        multipliers = "1,1,1,1,0,0,0,0;0 1;1"
        payload = payload_of(ltx, state, self.LORAS, multipliers, guidance=2, steps=8)
        assert row_of(payload, "a.safetensors")["stage_2_fill"]["empty"] is True
        _, mults, payload = act(
            ltx, {"type": "schedule_fill_stage_2", "id": "a.safetensors"},
            state, self.LORAS, multipliers, 2, 8,
        )
        assert "value" not in mults
        assert payload["status_warn"] is True
        assert "nothing to carry" in payload["status"]

    def test_a_dev_stage_1_on_euler_hands_over_its_final_strength(self, plugin, state):
        plugin.get_model_def = lambda model_type: LTX25_DEV
        stage_1 = ",".join(["1"] * 20 + ["0.3"] * 10)
        _, mults, payload = act(
            plugin, {"type": "schedule_fill_stage_2", "id": "a.safetensors"},
            state, self.LORAS, stage_1 + ";0 1;1", 2, 30, "euler",
        )
        assert mults["value"] == stage_1 + ";0.3,0.3,0.3 1;1"
        assert payload["status"] == (
            "Stage 2 holds stage 1's final strength, 0.3: this sampler's steps do not line up "
            "with stage 2's."
        )

    def test_the_distilled_counter_is_ignored_and_the_dev_one_followed(self, plugin, state):
        plugin.get_model_def = lambda model_type: LTX23_DISTILLED
        multipliers, _ = self._draw(plugin, state, "1;1 1;1", 0, 1, 2, steps=30)
        assert len(multipliers.split()[0].split(";")[0].split(",")) == 8

        plugin.get_model_def = lambda model_type: LTX25_DEV
        plugin.on_model_change(state, "ltx2_25_22B")
        multipliers, _ = self._draw(plugin, state, "1;1 1;1", 0, 1, 2, steps=30, sampler="euler")
        assert len(multipliers.split()[0].split(";")[0].split(",")) == 30

        # A distilled sampler runs eight first-stage steps whatever the counter.
        multipliers, payload = self._settle(plugin, state, multipliers, 2, 30, "distilled_8_steps")
        assert multipliers.split()[0].split(";")[0] == "1,1,0,0,0,0,0,0"
        assert payload["phase_steps"] == [8, 3]
        assert payload["status"] == "Schedules follow the stages: 8 steps, then 3 to refine."


class TestCompare:
    """The compare view: two recipes from WanGP's gallery, side by side, and
    the right one written back as the LoRAs WanGP applies."""

    def _state(self, state, tmp_path, selected=0, last=False):
        gallery = dict(state)
        gallery["gen"] = {
            "file_list": [str(tmp_path / "out" / "one.mp4"), str(tmp_path / "out" / "two.mp4")],
            "file_settings_list": [
                {"activated_loras": ["a.safetensors", "b.safetensors"], "loras_multipliers": "0.7 1,1,0.8,0.8",
                 "num_inference_steps": 4, "guidance_phases": 1, "model_type": "minimax_h3",
                 "prompt": "a red fox in the snow"},
                {"activated_loras": ["a.safetensors", "https://hf.co/x/c.safetensors|sub"],
                 "loras_multipliers": "0.85 0.5", "num_inference_steps": 4, "guidance_phases": 1,
                 "model_type": "minimax_h3", "prompt": "a grey fox in the snow, at dusk"},
            ],
            "selected": selected,
            "last_selected": last,
        }
        return gallery

    def _open(self, plugin, state):
        return act(plugin, {"type": "compare_open"}, state, ["a.safetensors"], "1", guidance=1, steps=4)

    def test_opening_shows_the_selected_video_and_the_newest(self, plugin, state, tmp_path):
        state = self._state(state, tmp_path)
        choices, mults, payload = self._open(plugin, state)
        # Looking writes nothing.
        assert "value" not in choices and "value" not in mults
        view = payload["compare"]
        assert (view["count"], view["selected"]) == (2, 0)
        assert (view["left"]["index"], view["right"]["index"]) == (0, 1)
        assert view["left"]["url"] == "/gradio_api/file=" + str(tmp_path / "out" / "one.mp4").replace("\\", "/")
        assert view["left"]["kind"] == "video"
        left = [(e["key"], e["phases"]) for e in view["left"]["recipe"]["entries"]]
        right = [(e["key"], e["phases"]) for e in view["right"]["recipe"]["entries"]]
        assert left == [("a.safetensors", [[0.7]]), ("b.safetensors", [[1, 1, 0.8, 0.8]])]
        assert right == [("a.safetensors", [[0.85]]), ("sub/c.safetensors", [[0.5]])]

    def test_the_newest_follows_wangp_s_selection_of_it(self, plugin, state, tmp_path):
        view = self._open(plugin, self._state(state, tmp_path, selected=0, last=True))[2]["compare"]
        assert view["left"]["index"] == 1

    def _act(self, plugin, action, state):
        return act(plugin, action, state, ["a.safetensors"], "1", guidance=1, steps=4)

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_either_side_steps_through_the_gallery_and_takes_a_file(self, plugin, state, tmp_path, side):
        state = self._state(state, tmp_path)
        self._open(plugin, state)
        other = "right" if side == "left" else "left"
        before = self._open(plugin, state)[2]["compare"][other]
        view = self._act(plugin, {"type": "compare_pick", "side": side, "index": 7}, state)[2]["compare"]
        assert view[side]["index"] == 1
        view = self._act(plugin, {"type": "compare_pick", "side": side, "index": -3}, state)[2]["compare"]
        assert view[side]["index"] == 0
        view = self._act(plugin, {"type": "compare_clear", "side": side}, state)[2]["compare"]
        assert view[side]["source"] == "none" and view[side]["recipe"] is None
        dropped = {"activated_loras": ["b.safetensors"], "loras_multipliers": "0.3", "num_inference_steps": 4,
                   "guidance_phases": 1, "model_type": "minimax_h3", "prompt": "from a file"}
        view = self._act(plugin, {"type": "compare_file", "side": side, "name": "C:\\clips\\mine.mp4",
                                  "settings": dropped}, state)[2]["compare"]
        assert (view[side]["source"], view[side]["name"], view[side]["url"]) == ("file", "mine.mp4", "")
        assert [e["key"] for e in view[side]["recipe"]["entries"]] == ["b.safetensors"]
        assert view[side]["recipe"]["prompt"] == "from a file"
        payload = self._act(plugin, {"type": "compare_file", "side": side, "settings": "not a recipe"}, state)[2]
        assert payload["status_warn"] and payload["compare"][side]["source"] == "file"
        # The other side stayed where it was all along.
        assert payload["compare"][other] == before

    def test_a_side_must_be_named(self, plugin, state, tmp_path):
        state = self._state(state, tmp_path)
        before = self._open(plugin, state)[2]["compare"]
        for action in ({"type": "compare_pick", "index": 0}, {"type": "compare_clear", "side": "middle"},
                       {"type": "compare_file", "side": None, "settings": {}}):
            assert self._act(plugin, action, state)[2]["compare"] == before

    def test_the_sides_keep_the_settings_they_were_picked_with(self, plugin, state, tmp_path):
        state = self._state(state, tmp_path)
        self._open(plugin, state)
        state["gen"]["file_list"].append(str(tmp_path / "out" / "three.mp4"))
        state["gen"]["file_settings_list"].append({"activated_loras": [], "loras_multipliers": ""})
        view = self._act(plugin, {"type": "compare_pick", "side": "left", "index": 2}, state)[2]["compare"]
        assert view["right"]["index"] == 1 and len(view["right"]["recipe"]["entries"]) == 2
        assert view["count"] == 3 and view["left"]["recipe"]["entries"] == []

    def test_the_view_carries_both_prompts(self, plugin, state, tmp_path):
        view = self._open(plugin, self._state(state, tmp_path))[2]["compare"]
        assert view["left"]["recipe"]["prompt"] == "a red fox in the snow"
        assert view["right"]["recipe"]["prompt"] == "a grey fox in the snow, at dusk"
        # The test plugin was never given WanGP's prompt box.
        assert view["prompt_writable"] is False and view["result"] is None

    def test_apply_makes_the_right_the_settings(self, plugin, state, tmp_path):
        state = self._state(state, tmp_path)
        self._open(plugin, state)
        choices, mults, payload = self._act(plugin, {
            "type": "compare_apply",
            "changes": {"a.safetensors": {"phases": [[0.6]]}, "sub/c.safetensors": {"on": False}},
            "added": [{"id": "b.safetensors", "phases": [[1, 1, 0.5, 0.5]]}],
            "ticket": 3,
        }, state)
        assert choices["value"] == ["a.safetensors", "b.safetensors"]
        # H3 keeps its phase 2 through One Phase.
        assert mults["value"] == "0.6;0.85 1,1,0.5,0.5;1\n#lora_off 1 0.5 sub/c.safetensors"
        assert payload["status"] == "Applied the right side's LoRA values to your settings."
        # Still open: Apply is not Done. It says what it did, to the Apply that asked.
        assert payload["compare"]["result"] == {
            "ticket": 3, "text": "Applied the right side's LoRA values to your settings.", "warn": False,
        }
        # LoRA values only: the prompt is left alone.
        assert plugin._instance("test").pending_prompt is None

    def test_a_second_apply_keeps_nothing_of_the_first(self, plugin, state, tmp_path):
        """What one recipe set in a phase the mode does not run is not padded
        into the next: each Apply is the right side's values, every phase."""
        plugin.get_model_def = lambda model_type: {"guidance_max_phases": 2, "lora_multiplier_phases": 2}
        state = self._state(state, tmp_path)
        self._open(plugin, state)
        choices, mults, _ = act(plugin, {"type": "compare_apply"}, state, ["a.safetensors"], "1", guidance=1, steps=4)
        assert mults["value"] == "0.85;0.85 0.5;0.5"
        dropped = {"activated_loras": ["a.safetensors"], "loras_multipliers": "0.3", "num_inference_steps": 4,
                   "guidance_phases": 1, "model_type": "minimax_h3"}
        live = (choices["value"], mults["value"])
        act(plugin, {"type": "compare_file", "side": "right", "name": "f.mp4", "settings": dropped}, state, *live,
            guidance=1, steps=4)
        choices, mults, _ = act(plugin, {"type": "compare_apply"}, state, *live, guidance=1, steps=4)
        assert (choices["value"], mults["value"]) == (["a.safetensors"], "0.3;0.3")

    def test_apply_takes_a_file_dropped_on_the_right(self, plugin, state, tmp_path):
        state = self._state(state, tmp_path)
        self._open(plugin, state)
        dropped = {"activated_loras": ["b.safetensors"], "loras_multipliers": "0.3", "num_inference_steps": 4,
                   "guidance_phases": 1, "model_type": "minimax_h3"}
        self._act(plugin, {"type": "compare_file", "side": "right", "name": "mine.mp4", "settings": dropped}, state)
        choices, mults, payload = self._act(plugin, {"type": "compare_apply", "what": "loras"}, state)
        assert choices["value"] == ["b.safetensors"]
        # Its one value runs H3's phase 2 as well.
        assert mults["value"] == "0.3;0.3"

    def test_apply_the_prompt_alone(self, plugin, state, tmp_path):
        state = self._state(state, tmp_path)
        instance = plugin._instance("test")
        instance.prompt_writable = True
        self._open(plugin, state)
        choices, mults, payload = self._act(plugin, {"type": "compare_apply", "what": "prompt", "ticket": 1}, state)
        # The LoRAs are left as they are.
        assert "value" not in choices and "value" not in mults
        assert payload["status"] == "Applied the right side's prompt to your settings."
        assert not payload["status_warn"]
        # The prompt goes out the way WanGP's presets set one: the prompt box,
        # and a new value on the trigger its prompt wizard re-reads it on.
        updates = plugin._prompt_updates(instance, state, 2)
        assert updates[0] == {"value": "a grey fox in the snow, at dusk"}
        assert updates[1]["value"].startswith("lora-browser-")
        assert state["apply_success"] == 1
        # Once.
        assert plugin._prompt_updates(instance, state, 2) == ({}, {})

    def test_apply_both(self, plugin, state, tmp_path):
        state = self._state(state, tmp_path)
        instance = plugin._instance("test")
        instance.prompt_writable = True
        self._open(plugin, state)
        choices, mults, payload = self._act(plugin, {
            "type": "compare_apply", "what": "both", "changes": {"a.safetensors": {"phases": [[0.4]]}},
        }, state)
        assert choices["value"] == ["a.safetensors", "sub/c.safetensors"]
        assert mults["value"] == "0.4;0.85 0.5;0.5"
        assert payload["status"] == "Applied the right side's prompt and LoRA values to your settings."
        # Without WanGP's wizard trigger, the prompt box alone.
        assert plugin._prompt_updates(instance, state, 1) == ({"value": "a grey fox in the snow, at dusk"},)

    def test_a_prompt_is_not_applied_where_it_cannot_be(self, plugin, state, tmp_path):
        state = self._state(state, tmp_path)
        instance = plugin._instance("test")
        self._open(plugin, state)
        # This WanGP gave the panel no prompt box.
        choices, mults, payload = self._act(plugin, {"type": "compare_apply", "what": "both", "ticket": 2}, state)
        assert "value" not in choices and "value" not in mults
        assert payload["status_warn"] and "does not let the panel set the prompt" in payload["status"]
        assert payload["compare"]["result"]["ticket"] == 2 and payload["compare"]["result"]["warn"]
        assert instance.pending_prompt is None
        # The right side has no prompt.
        instance.prompt_writable = True
        state["gen"]["file_settings_list"][1]["prompt"] = "  "
        self._act(plugin, {"type": "compare_open"}, state)
        choices, mults, payload = self._act(plugin, {"type": "compare_apply", "what": "prompt"}, state)
        assert payload["status"] == "The right side has no prompt to apply." and payload["status_warn"]
        assert instance.pending_prompt is None
        assert plugin._prompt_updates(instance, state, 2) == ({}, {})
        assert "apply_success" not in state

    def test_apply_needs_something_to_apply(self, plugin, state, tmp_path):
        state = self._state(state, tmp_path)
        self._open(plugin, state)
        payload = self._act(plugin, {"type": "compare_apply", "what": "everything"}, state)[2]
        assert payload["status_warn"]
        self._act(plugin, {"type": "compare_clear", "side": "right"}, state)
        choices, mults, payload = self._act(plugin, {"type": "compare_apply"}, state)
        assert "value" not in mults
        assert payload["status"] == "The right side has no settings to apply."

    def test_with_no_video_the_right_is_the_settings_now(self, plugin, state):
        view = act(plugin, {"type": "compare_open"}, state, ["a.safetensors"], "0.7", guidance=1, steps=4)[2]["compare"]
        assert (view["count"], view["left"]["source"], view["right"]["source"]) == (0, "none", "current")
        assert [(e["key"], e["phases"]) for e in view["right"]["recipe"]["entries"]] == [("a.safetensors", [[0.7]])]

    def test_closing_forgets_it(self, plugin, state, tmp_path):
        state = self._state(state, tmp_path)
        self._open(plugin, state)
        payload = act(plugin, {"type": "compare_close"}, state, ["a.safetensors"], "1", guidance=1)[2]
        assert payload["compare"] is None
        # Steering a closed view does nothing.
        choices, mults, payload = act(plugin, {"type": "compare_apply", "changes": {}}, state,
                                      ["a.safetensors"], "1", guidance=1)
        assert "value" not in mults and payload["compare"] is None


class TestPasteSchedule:
    """One LoRA's strength and schedule, every phase and step, pasted onto
    others -- checked and settled the way a pasted stack is."""

    @pytest.fixture(autouse=True)
    def one_phase(self, plugin):
        plugin.get_model_def = lambda model_type: {}

    def _paste(self, plugin, state, ids, token, selected, text, steps=4):
        return act(plugin, {"type": "paste_schedule", "ids": ids, "token": token, "from": "a"},
                   state, selected, text, guidance=1, steps=steps)

    def test_onto_one_lora(self, plugin, state):
        choices, mults, payload = self._paste(plugin, state, ["b.safetensors"], "1,1,0.5,0.5",
                                              ["a.safetensors", "b.safetensors"], "1,1,0.5,0.5 0.7")
        assert mults["value"] == "1,1,0.5,0.5 1,1,0.5,0.5"
        assert payload["status"] == "Pasted x1,1,0.5,0.5 from a onto 1 LoRA."
        row = row_of(payload, "b.safetensors")
        assert row["multiplier_raw"] == "1,1,0.5,0.5"

    def test_onto_several_a_lora_switched_off_included(self, plugin, state):
        text = "1 0.7 0.3\n#lora_off 2 0.4 sub/c.safetensors"
        choices, mults, payload = self._paste(plugin, state, ["a.safetensors", "b.safetensors", "sub/c.safetensors"],
                                              "0.2,0.4,0.6,0.8", ["a.safetensors", "b.safetensors"], text)
        assert mults["value"] == ("0.2,0.4,0.6,0.8 0.2,0.4,0.6,0.8\n"
                                  "#lora_off 2 0.2,0.4,0.6,0.8 sub/c.safetensors")
        assert payload["status"].endswith("onto 3 LoRAs.")

    def test_a_group_follows_its_lead(self, plugin, state):
        text = "0.5 0.5\n#lora_group A a.safetensors\n#lora_group A b.safetensors"
        _, mults, _ = self._paste(plugin, state, ["a.safetensors"], "1,0,1,0", ["a.safetensors", "b.safetensors"], text)
        assert mults["value"].splitlines()[0] == "1,0,1,0 1,0,1,0"

    def test_what_cannot_be_pasted_changes_nothing(self, plugin, state):
        selected, text = ["a.safetensors", "b.safetensors"], "1 0.7"
        for token, reason in (("x,1", "is not a multiplier WanGP can read"), ("", "there is nothing copied")):
            choices, mults, payload = self._paste(plugin, state, ["b.safetensors"], token, selected, text)
            assert "value" not in mults and payload["status_warn"] and reason in payload["status"]
        # Already the same.
        _, mults, payload = self._paste(plugin, state, ["b.safetensors"], "0.7", selected, text)
        assert "value" not in mults and payload["status"] == "Nothing to paste: it already has x0.7."
        # Not one of the stack's, or one WanGP manages.
        _, mults, payload = self._paste(plugin, state, ["nothere.safetensors"], "0.3", selected, text)
        assert "value" not in mults and payload["status_warn"]
        _, mults, payload = self._paste(plugin, state, ["a.safetensors"], "0.3", selected, "1|0.7")
        assert "value" not in mults and payload["status_warn"]

    def test_spaces_in_what_was_copied_are_ignored(self, plugin, state):
        _, mults, _ = self._paste(plugin, state, ["b.safetensors"], " 1, 0.5 ", ["a.safetensors", "b.safetensors"], "1 0.7")
        # Two values over a four-step run: spread over the steps the way
        # WanGP spreads them, so the editor shows each step.
        assert mults["value"] == "1 1,1,0.5,0.5"


class TestReordering:
    """The panel's rows dragged into another order: WanGP's selection and
    multipliers follow."""

    def test_the_stack_takes_the_new_order(self, plugin, state):
        text = "0.1;0.2 0.3;0.4 0.5;0.6"
        choices, mults, payload = act(plugin, {"type": "reorder", "order": [
            "sub/c.safetensors", "a.safetensors", "b.safetensors"]}, state, LORAS, text)
        assert choices["value"] == ["sub/c.safetensors", "a.safetensors", "b.safetensors"]
        assert mults["value"] == "0.5;0.6 0.1;0.2 0.3;0.4"
        assert [row["id"] for row in payload["active"]] == choices["value"]

    def test_a_group_moves_as_one_row(self, plugin, state):
        text = "1;1 0.5;0.4 0.5;0.4\n#lora_group A b.safetensors\n#lora_group A sub/c.safetensors"
        payload = payload_of(plugin, state, LORAS, text)
        group = next(row for row in payload["active"] if row.get("kind") == "group")
        choices, mults, _ = act(plugin, {"type": "reorder", "order": ["g:" + group["group"], "a.safetensors"]},
                                state, LORAS, text)
        assert choices["value"] == ["b.safetensors", "sub/c.safetensors", "a.safetensors"]
        assert mults["value"].split("\n")[0] == "0.5;0.4 0.5;0.4 1;1"

    @pytest.mark.parametrize("order", [None, "a.safetensors", ["a.safetensors", "b.safetensors"]])
    def test_nothing_to_move_writes_nothing(self, plugin, state, order):
        _, mults, _ = act(plugin, {"type": "reorder", "order": order}, state, LORAS, "1;1 1;1 1;1")
        assert "value" not in mults
