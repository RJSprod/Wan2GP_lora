"""The Triggers bar's words, and the Queue History accordion's class.

The bar itself -- which words WanGP's prompt has, and a press putting one at
the start of the prompt -- is the browser's, and is driven for real in
``test_panel_browser.py``.  What Python decides is which words travel: those
of the LoRAs that run, each LoRA once, in the panel's order.
"""

import json
import types

import pytest

from lora_browser import ui_payloads as up

from . import test_plugin_bridge as bridge
from .test_plugin_bridge import act, payload_of, plugin, state  # noqa: F401  (fixtures)


def _index(*words):
    return types.SimpleNamespace(trained_words=list(words), civitai_name="", has_sidecar=True)


class TestStackTriggers:
    def test_each_running_lora_brings_its_words_in_the_panels_order(self):
        rows = [
            {"id": "b.safetensors", "name": "b", "enabled": True},
            {"id": "a.safetensors", "name": "a", "enabled": True},
        ]
        catalogue = {"a.safetensors": _index("alpha"), "b.safetensors": _index("beta", "b two")}
        found = up.stack_triggers(rows, catalogue)
        assert [entry["id"] for entry in found] == ["b.safetensors", "a.safetensors"]
        assert found[0]["words"] == ["beta", "b two"]
        assert found[1]["words"] == ["alpha"]

    def test_a_switched_off_lora_brings_none(self):
        rows = [{"id": "a.safetensors", "enabled": False}, {"id": "b.safetensors", "enabled": True}]
        catalogue = {"a.safetensors": _index("alpha"), "b.safetensors": _index("beta")}
        assert [entry["id"] for entry in up.stack_triggers(rows, catalogue)] == ["b.safetensors"]

    def test_a_lora_with_no_words_is_not_listed(self):
        rows = [{"id": "a.safetensors", "enabled": True}, {"id": "b.safetensors", "enabled": True}]
        catalogue = {"a.safetensors": _index(), "b.safetensors": _index("  ", "beta", "beta")}
        found = up.stack_triggers(rows, catalogue)
        # Blank words dropped, a repeated one listed once.
        assert found == [{"id": "b.safetensors", "name": "b.safetensors", "label": "", "civitai_name": "",
                          "words": ["beta"]}]

    def test_a_built_copy_is_its_loras(self):
        rows = [{"id": "_lora_browser/a.visual.safetensors", "source_id": "a.safetensors", "enabled": True,
                 "name": "a"}]
        found = up.stack_triggers(rows, {"a.safetensors": _index("alpha")})
        assert [entry["id"] for entry in found] == ["a.safetensors"]

    def test_a_group_brings_each_lora_in_it_that_runs(self):
        rows = [{
            "id": "a.safetensors", "kind": "group", "enabled": True, "source_id": "",
            "members": [
                {"id": "a.safetensors", "source_id": "a.safetensors", "enabled": True},
                {"id": "b.safetensors", "source_id": "b.safetensors", "enabled": True, "skipped": True},
                {"id": "c.safetensors", "source_id": "c.safetensors", "enabled": False},
                {"id": "d.safetensors", "source_id": "d.safetensors", "enabled": True},
            ],
        }]
        catalogue = {key: _index(key[0] + "word") for key in ("a.safetensors", "b.safetensors",
                                                              "c.safetensors", "d.safetensors")}
        found = up.stack_triggers(rows, catalogue)
        assert [entry["id"] for entry in found] == ["a.safetensors", "d.safetensors"]

    def test_a_switched_off_group_brings_none(self):
        rows = [{"id": "a.safetensors", "kind": "group", "enabled": False,
                 "members": [{"id": "a.safetensors", "enabled": True}]}]
        assert up.stack_triggers(rows, {"a.safetensors": _index("alpha")}) == []

    def test_a_lora_reached_twice_is_listed_once(self):
        rows = [{"id": "a.safetensors", "enabled": True},
                {"id": "_lora_browser/a.audio.safetensors", "source_id": "a.safetensors", "enabled": True}]
        assert len(up.stack_triggers(rows, {"a.safetensors": _index("alpha")})) == 1


def _sidecar(tmp_path, name, words):
    root = tmp_path / "loras"
    side = root / name
    side.mkdir(parents=True, exist_ok=True)
    (root / f"{name}.safetensors").write_bytes(b"")
    listed = "".join(f"- {word}\n" for word in words)
    (side / "summary.txt").write_text(f"Civitai model name: {name.upper()} LoRA\n\nTrained words:\n{listed}\n",
                                      encoding="utf-8")


class TestThePayloadCarriesTheWords:
    def test_the_running_loras_words_travel_with_the_payload(self, plugin, state, tmp_path):
        _sidecar(tmp_path, "a", ["alphaword", "alpha two"])
        _sidecar(tmp_path, "b", ["betaword"])
        payload = payload_of(plugin, state, ["b.safetensors", "a.safetensors"], "1 0.5")
        assert [(entry["id"], entry["words"]) for entry in payload["triggers"]] == [
            ("b.safetensors", ["betaword"]), ("a.safetensors", ["alphaword", "alpha two"]),
        ]
        assert payload["triggers"][0]["civitai_name"] == "B LoRA"

    def test_switching_a_lora_off_takes_its_words_away(self, plugin, state, tmp_path):
        _sidecar(tmp_path, "a", ["alphaword"])
        _sidecar(tmp_path, "b", ["betaword"])
        selected, multipliers = ["a.safetensors", "b.safetensors"], "1 1"
        choices, mults, payload = act(plugin, {"type": "set_enabled", "id": "a.safetensors", "enabled": False},
                                      state, selected, multipliers)
        payload = payload_of(plugin, state, choices["value"], mults["value"])
        assert [entry["id"] for entry in payload["triggers"]] == ["b.safetensors"]

    def test_a_grouped_loras_words_still_travel(self, plugin, state, tmp_path):
        _sidecar(tmp_path, "a", ["alphaword"])
        _sidecar(tmp_path, "b", ["betaword"])
        selected, multipliers = ["a.safetensors", "b.safetensors"], "1 1"
        choices, mults, payload = act(plugin, {"type": "group_create", "ids": selected, "lead": "a.safetensors"},
                                      state, selected, multipliers)
        assert any(row.get("kind") == "group" for row in payload["active"])
        assert [entry["id"] for entry in payload["triggers"]] == ["a.safetensors", "b.safetensors"]

    def test_no_words_means_an_empty_list(self, plugin, state):
        payload = payload_of(plugin, state, ["a.safetensors"], "1")
        assert payload["triggers"] == []


class _Component:
    """A Gradio component as the builder uses it: built, kept, wired."""

    made = []

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        _Component.made.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _event(self, *args, **kwargs):
        return types.SimpleNamespace(then=lambda *a, **k: None)

    click = change = expand = load = _event


def _recording_gradio():
    return types.SimpleNamespace(
        Accordion=type("Accordion", (_Component,), {}), Row=type("Row", (_Component,), {}),
        HTML=type("HTML", (_Component,), {}), Text=type("Text", (_Component,), {}),
        Button=type("Button", (_Component,), {}),
        update=lambda **kwargs: dict(kwargs), Info=lambda *a, **k: None, Warning=lambda *a, **k: None,
    )


class TestQueueHistoryAccordion:
    def test_it_folds_shut_and_carries_a_class_a_page_can_find(self, plugin, monkeypatch):
        monkeypatch.setattr(bridge.plugin_module, "gr", _recording_gradio())
        _Component.made = []
        components = {"state": _Component(), "main": _Component(), "queue_html": _Component()}
        box = plugin._build_history(components)
        accordions = [made for made in _Component.made if type(made).__name__ == "Accordion"]
        assert accordions == [box]
        assert box.args == ("Queue History",)
        assert box.kwargs["open"] is False
        assert box.kwargs["elem_classes"] == ["wgp-queue-history"]
