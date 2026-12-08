"""WanGP LoRA Browser -- thumbnail LoRA browser and real-time multiplier editor.

This file owns only the WanGP/Gradio integration: requesting native components
and globals, injecting the panel after ``loras_multipliers``, and bridging JSON
between the browser and the helper modules in ``lora_browser/``.

Design rule for the whole plugin: WanGP stays the source of truth.  The panel
is a presentation and editing layer over ``loras_choices`` /
``loras_multipliers``; those components keep working underneath it, which is
what lets presets, ``.lset`` files, accelerator profiles, settings recovered
from generated media, queue edits and model switches continue to behave
normally.
"""

from __future__ import annotations

import base64
import copy
import json
import mimetypes
import os
import threading
import time
import traceback
from collections import OrderedDict
from typing import Any
from urllib.parse import quote

import gradio as gr

from shared.utils.plugins import WAN2GPPlugin

from .lora_browser import bake as bk
from .lora_browser import builder as bd
from .lora_browser import catalogue as cat
from .lora_browser import civitai
from .lora_browser import compare as cmp
from .lora_browser import derived as dv
from .lora_browser import lora_files as lf
from .lora_browser import ltx_version as lv
from .lora_browser import multiplier_codec as mc
from .lora_browser import playable_video as pv
from .lora_browser import queue_history as qh
from .lora_browser import schedule as sch
from .lora_browser import shrink as sk
from .lora_browser import stack_modes as sm
from .lora_browser import stack_text
from .lora_browser import ui_payloads as up
from .lora_browser.stack_files import StackFiles
from .lora_browser.inventory import build_inventory, diff_ids
from .lora_browser.metadata_store import MetadataStore, resolve_store_path
from .lora_browser.profile_store import ProfileEntry, ProfileError, ProfileStore
from .lora_browser.thumbnails import (
    VIDEO_EXTENSIONS,
    Preview,
    ThumbnailCache,
    find_preview,
)
from .lora_browser.utils import display_name, is_within, normalize_id

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(PLUGIN_DIR, "assets")

#: Prefixes for the elem_ids stamped on the components the panel replaces.
#: WanGP builds the media-generator tab more than once (the generation form and
#: the queue-edit form), so these must be per-instance -- a shared id would put
#: duplicate ids in the DOM and getElementById would resolve the second tab's
#: lookups to the first tab's controls.
#: Catalogue images are re-encoded to this size for the Inspect view: large
#: enough to judge a preview, small enough to inline.
MODAL_IMAGE_MAX_DIM = 1400

#: Hard ceiling on any single inlined file. Videos are fetched one at a time on
#: an explicit click, so this bounds the cost without exposing a static route.
MEDIA_INLINE_LIMIT = 32 * 1024 * 1024

#: Data-URI types for formats ``catalogue.sniff_media`` recognises.
_SNIFFED_MIME = {
    ".jpg": "image/jpeg", ".png": "image/png", ".gif": "image/gif", ".webp": "image/webp",
    ".avif": "image/avif", ".mp4": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm",
    ".mkv": "video/webm",
}

NATIVE_CHOICES_ELEM_ID = "wgp_lora_browser_native_choices"
NATIVE_MULTIPLIERS_ELEM_ID = "wgp_lora_browser_native_multipliers"


def _read_asset(name: str) -> str:
    try:
        with open(os.path.join(ASSETS_DIR, name), "r", encoding="utf-8") as handle:
            return handle.read()
    except OSError as error:
        print(f"[LoRA Browser] Could not read asset '{name}': {error}")
        return ""


def _follow_note(context: up.ScheduleContext) -> str:
    """What a resync that moved some timeline says it did."""
    if len(context.phase_steps) >= 2:
        first, second = context.phase_steps[0], context.phase_steps[1]
        return f"Schedules follow the stages: {first} steps, then {second} to refine."
    return f"Schedules follow {context.phase_length(0)} steps."


def _fit_note(
    phases: up.PhaseConfig,
    scheduled: bool,
    context: up.ScheduleContext | None = None,
    entering: bool = False,
) -> str:
    """What fitting the multipliers to a new phase mode says it did.

    ``scheduled`` is whether some token scheduled a phase before the fit: on
    LTX-2 those are the ones whose stage 2 does not come back, but is filled
    from stage 1 again (``up.fill_stages_from_stage_1``).  ``entering`` is
    whether some stage-1 schedule just entered Two Phases to be filled.
    """
    generic = "Multipliers now match the phase mode; anything it hides comes back with it."
    if not phases.staged or not (entering if phases.effective > 1 else scheduled):
        return generic
    if phases.effective > 1:
        if context is not None and context.stage_2_match:
            return (
                "Two Phases: stage 2 of each scheduled LoRA copies its stage 1 steps "
                f"{up.step_span(context.stage_2_match)}, matched by noise level."
            )
        if context is not None and len(context.phase_steps) > 1:
            return "Two Phases: stage 2 of each scheduled LoRA holds the strength its stage 1 ends at."
        return "Two Phases: scheduled LoRAs keep their stage 1 schedule; stage 2 starts empty."
    return (
        "One Phase runs no refinement stage. Back in Two Phases, plain LoRAs get their "
        "stage 2 strength back and scheduled LoRAs fill stage 2 from stage 1 again."
    )


class InstanceState:
    """Per media-generator tab state. WanGP can build the tab more than once."""

    def __init__(self) -> None:
        self.revision = 0
        self.model_key = ""
        self.lora_dir = ""
        self.inventory_ids: list[str] = []
        #: Phase values the current mode cannot show, kept so switching modes
        #: does not erase a carefully chosen phase 2.
        self.phase_memory: dict[str, list[float]] = {}
        #: lora id -> the ";" parts a narrower phase mode cut from its token,
        #: verbatim, so the mode coming back restores them -- never an LTX-2
        #: stage 2 that was scheduled, which starts empty instead. See
        #: ui_payloads.fit_phase_structure.
        self.hidden_phases: up.HiddenPhases = {}
        self.pending_status = ""
        self.pending_warn = False
        self.ready = False
        #: lora id -> (sidecar mtime, CatalogueIndex). Reading summary.txt for
        #: every LoRA on every payload would be wasteful; the sidecar only
        #: changes when the enrichment script runs again.
        self.catalogue_cache: dict[str, tuple[float, Any]] = {}
        #: (lora id, phase) -> PhaseSchedule. The editor's region decomposition
        #: of a scheduled multiplier; re-derived from the native token whenever
        #: the two disagree, so WanGP stays the truth.
        self.schedules: dict[tuple[str, int], Any] = {}
        #: (lora id, phase) -> the per-step values a phase had before it went
        #: back to one strength, so Per step brings them back.  Memory only.
        self.parked_schedules: dict[tuple[str, int], Any] = {}
        #: What the last pasted stack did, line by line, for the paste box --
        #: carried by the next payload only, the one answering the paste.
        self.paste_report: dict | None = None
        #: LTX-2: the model's LoRAs have a picture side and a sound side.
        self.sided = False
        #: The compare view, while it is open: which video each side shows,
        #: each with the settings it had when it was picked, so a video
        #: finishing meanwhile does not swap the recipe being compared.
        self.compare: dict | None = None
        #: A prompt the compare view applied, for the action's prompt output;
        #: and whether this WanGP gave the panel that output at all.
        self.pending_prompt: str | None = None
        self.prompt_writable = False
        #: What a shrink would make of the stack, for the Shrink dialog --
        #: carried by the next payload only, the one answering the question.
        self.shrink_report: dict | None = None
        #: The same for the bake dialog of one group.
        self.bake_report: dict | None = None

    def take_prompt(self) -> str | None:
        prompt, self.pending_prompt = self.pending_prompt, None
        return prompt

    def next_revision(self) -> int:
        self.revision += 1
        return self.revision

    def take_status(self) -> tuple[str, bool]:
        status, warn = self.pending_status, self.pending_warn
        self.pending_status, self.pending_warn = "", False
        return status, warn

    def take_paste_report(self) -> dict | None:
        report, self.paste_report = self.paste_report, None
        return report

    def take_shrink_report(self) -> dict | None:
        report, self.shrink_report = self.shrink_report, None
        return report

    def take_bake_report(self) -> dict | None:
        report, self.bake_report = self.bake_report, None
        return report

    def note(self, message: str, warn: bool = False) -> None:
        self.pending_status = message
        self.pending_warn = warn


class LoraBrowserPlugin(WAN2GPPlugin):
    def __init__(self) -> None:
        super().__init__()
        self.name = "LoRA Browser"
        self.version = "1.0.0"
        self.description = "Thumbnail LoRA browser and real-time multiplier editor for WanGP."
        self.type = ["extension"]

        self._instances: dict[Any, InstanceState] = {}
        #: At most one "Fetch all" run, shared by every media-generator tab.
        self._bulk: civitai.BulkFetch | None = None
        self._metadata: MetadataStore | None = None
        self._profiles: ProfileStore | None = None
        self._thumbnails: ThumbnailCache | None = None
        self._playable: pv.PlayableVideos | None = None
        #: One queue builds visual-only/audio-only copies and bakes for every
        #: tab, one file at a time.
        self._builder = bd.Builder()
        #: A second queue measures what each compression level would keep,
        #: for the dialogs, so a measurement never waits behind a build.
        self._measurer = bd.Builder()
        #: What each level keeps and weighs, per set of measured files: the
        #: dialogs ask again while anything is still being measured.
        self._predicted: dict[tuple[str, ...], dict] = {}
        #: LoRA folder -> its store of built files.
        self._stores: dict[str, dv.Store] = {}
        self._summaries = lf.SummaryCache()
        self._ltx_metadata = lv.MetadataReleases(lf.read_metadata)
        #: Where the plugin keeps its files in WanGP's settings folder.
        self._data_dir = ""
        #: Every task that entered the queue, kept on disk.
        self._history: qh.QueueHistory | None = None
        #: The sessions' queues the history follows, most recent last.
        self._history_gens: OrderedDict[int, dict] = OrderedDict()
        self._history_guard = threading.Lock()
        self._history_thread: threading.Thread | None = None
        self._history_errors: set[str] = set()

    # ------------------------------------------------------------- setup

    def setup_ui(self) -> None:
        # Component names are the local variable names in wgp.py's
        # generate_media_tab; the plugin manager resolves them from that scope.
        # num_inference_steps is optional: it only decides whether a shared
        # schedule may label its slots with real step numbers, so a WanGP build
        # that does not expose it still gets a working timeline. sample_solver
        # is optional for the same reason: on LTX-2 Dev a distilled sampler
        # runs eight first-stage steps whatever the counter says. And
        # num_inference_steps2 ("Phase 2 Steps") is how long MiniMax H3's
        # second stage runs.
        for component in (
            "loras_choices", "loras_multipliers", "guidance_phases", "state",
            "lset_name", "main", "num_inference_steps", "sample_solver",
            "num_inference_steps2", "prompt", "fill_wizard_prompt_trigger",
            # Queue History: placed under the queue, and fed back to WanGP
            # through the triggers its own "Load Settings" and "Load Queue" use.
            "queue_accordion", "queue_html", "load_queue_trigger", "refresh_form_trigger",
            "model_choice_target", "tab_id",
            # "Queue with current setup": WanGP's own step that saves its form
            # into the session, as "Add to queue" runs it first.
            "set_save_form_event",
        ):
            self.request_component(component)

        # Optional globals: names have moved between WanGP builds, so every
        # read below goes through getattr with a fallback.
        for name in ("get_lora_dir", "get_model_def", "get_state_model_type", "refresh_lora_list", "server_config_filename",
                     "load_settings_from_file", "_save_queue_to_zip", "get_gen_info", "ATTACHMENT_KEYS", "lock",
                     "get_model_name", "server_config", "get_model_settings"):
            self.request_global(name)

    def post_ui_setup(self, components: dict) -> dict:
        self._setup_panel(components)
        self._setup_history(components)
        return {}

    def _setup_panel(self, components: dict) -> None:
        try:
            required = ("loras_choices", "loras_multipliers", "state", "main")
            missing = [name for name in required if components.get(name) is None]
            if missing:
                print(f"[LoRA Browser] Missing WanGP components {missing}; leaving the native LoRA UI in place.")
                return

            self._init_stores()
            self.insert_after(
                target_component_id="loras_multipliers",
                new_component_constructor=lambda: self._build_panel(components),
            )
            resolved = [name for name in self._global_requests if callable(getattr(self, name, None))
                        or isinstance(getattr(self, name, None), str)]
            print(f"[LoRA Browser] panel queued for injection after loras_multipliers; "
                  f"WanGP globals resolved: {resolved or 'none'}")
        except Exception:
            # Fail open: any setup error leaves the native controls usable.
            print("[LoRA Browser] Setup failed; the native LoRA controls remain visible.")
            traceback.print_exc()

    def _setup_history(self, components: dict) -> None:
        """Queue History, under WanGP's queue.  WanGP builds the generator
        form twice; only the main one ("generate") runs the queue."""
        try:
            if str(components.get("tab_id") or "generate") != "generate":
                return
            missing = [name for name in ("queue_accordion", "state", "main") if components.get(name) is None]
            if missing:
                print(f"[LoRA Browser] Missing WanGP components {missing}; Queue History is off.")
                return
            self._init_history()
            self.insert_after(
                target_component_id="queue_accordion",
                new_component_constructor=lambda: self._build_history(components),
            )
        except Exception:
            print("[LoRA Browser] Queue History could not be set up; WanGP's queue is unchanged.")
            traceback.print_exc()

    def on_model_change(self, state: dict, model_type: str) -> None:
        """Drop per-model caches so the browser cannot render stale inventory."""
        for instance in self._instances.values():
            instance.model_key = ""
            instance.inventory_ids = []
            instance.phase_memory.clear()
            instance.hidden_phases.clear()
            instance.catalogue_cache.clear()
            instance.schedules.clear()
            instance.next_revision()

    # ------------------------------------------------------------ stores

    def _init_stores(self) -> None:
        if self._metadata is not None:
            return
        config_filename = getattr(self, "server_config_filename", "") or ""
        store_path = resolve_store_path(config_filename, os.path.join(PLUGIN_DIR, "data"))
        self._data_dir = os.path.dirname(store_path)
        self._metadata = MetadataStore(store_path)
        self._profiles = ProfileStore(self._metadata)
        self._thumbnails = ThumbnailCache(
            os.path.join(self._data_dir, "lora_browser_thumbs")
        )
        self._playable = pv.PlayableVideos(os.path.join(self._data_dir, "lora_browser_videos"))

    def _instance(self, key: Any) -> InstanceState:
        if key not in self._instances:
            self._instances[key] = InstanceState()
        return self._instances[key]

    def _store(self, lora_dir: str) -> dv.Store | None:
        if not lora_dir:
            return None
        if lora_dir not in self._stores:
            self._stores[lora_dir] = dv.Store(PLUGIN_DIR, lora_dir)
        return self._stores[lora_dir]

    def _stack_files(self, instance: InstanceState, inventory) -> StackFiles:
        return StackFiles(self._store(instance.lora_dir), self._builder, self._summaries, inventory, instance.sided)

    # -------------------------------------------------- WanGP accessors

    def _model_type(self, state: dict) -> str:
        getter = getattr(self, "get_state_model_type", None)
        if callable(getter):
            try:
                return str(getter(state) or "")
            except Exception:
                pass
        if isinstance(state, dict):
            return str(state.get("model_type", "") or "")
        return ""

    def _model_def(self, model_type: str) -> dict:
        getter = getattr(self, "get_model_def", None)
        if callable(getter) and model_type:
            try:
                return getter(model_type) or {}
            except Exception:
                pass
        return {}

    def _lora_dir(self, model_type: str) -> str:
        getter = getattr(self, "get_lora_dir", None)
        if callable(getter) and model_type:
            try:
                return str(getter(model_type) or "")
            except Exception:
                # A model without a LoRA directory is not an error worth
                # breaking the panel over; previews simply stay unresolved.
                pass
        return ""

    def _native_loras(self, state: dict, selected) -> list[str]:
        """WanGP's own selectable list -- never an independent filesystem scan."""
        loras = []
        if isinstance(state, dict):
            loras = list(state.get("loras", []) or [])
        if not loras:
            # Before setup_loras has populated state, at least show what is
            # already selected rather than an empty grid.
            loras = list(selected or [])
        return loras

    # ------------------------------------------------------------ panel

    def _build_panel(self, components: dict):
        loras_choices = components["loras_choices"]
        loras_multipliers = components["loras_multipliers"]
        state = components["state"]
        main = components["main"]
        guidance_phases = components.get("guidance_phases")
        lset_name = components.get("lset_name")
        num_inference_steps = components.get("num_inference_steps")
        sample_solver = components.get("sample_solver")
        num_inference_steps2 = components.get("num_inference_steps2")
        # The prompt box, for the compare view's Apply; and the trigger WanGP's
        # presets fire so its prompt wizard re-reads a prompt they set.
        prompt_box = components.get("prompt")
        wizard_trigger = components.get("fill_wizard_prompt_trigger")
        prompt_outputs = [prompt_box] + ([wizard_trigger] if wizard_trigger is not None else []) \
            if prompt_box is not None else []

        instance_id = getattr(loras_multipliers, "_id", id(loras_multipliers))
        instance = self._instance(instance_id)
        instance.prompt_writable = prompt_box is not None

        namespace = f"wgp-lora-browser-{instance_id}"
        ids = {
            "__INST__": str(instance_id),
            "__NS__": namespace,
            "__ROOT__": f"lb_root_{instance_id}",
            "__PAYLOAD_ID__": f"lb_payload_{instance_id}",
            "__ACTION_ID__": f"lb_action_{instance_id}",
            "__ACTION_BTN__": f"lb_action_btn_{instance_id}",
            "__THUMB_REQ_ID__": f"lb_thumb_req_{instance_id}",
            "__THUMB_BTN__": f"lb_thumb_btn_{instance_id}",
            "__THUMB_RES_ID__": f"lb_thumb_res_{instance_id}",
            "__REFRESH_BTN__": f"lb_refresh_btn_{instance_id}",
            "__NATIVE_CHOICES__": f"{NATIVE_CHOICES_ELEM_ID}_{instance_id}",
            "__NATIVE_MULTIPLIERS__": f"{NATIVE_MULTIPLIERS_ELEM_ID}_{instance_id}",
        }

        # Give the native components stable DOM ids so the frontend can hide
        # their wrappers by id instead of guessing at Gradio's hashed classes.
        if not getattr(loras_choices, "elem_id", None):
            loras_choices.elem_id = ids["__NATIVE_CHOICES__"]
        if not getattr(loras_multipliers, "elem_id", None):
            loras_multipliers.elem_id = ids["__NATIVE_MULTIPLIERS__"]
        ids["__NATIVE_CHOICES__"] = loras_choices.elem_id
        ids["__NATIVE_MULTIPLIERS__"] = loras_multipliers.elem_id

        css = _read_asset("lora_browser.css").replace("__NS__", namespace)
        script = _read_asset("lora_browser.js")
        for placeholder, value in ids.items():
            script = script.replace(placeholder, value)

        # Gradio passes inputs positionally, and any optional component may be
        # absent in a given WanGP build, so the tail is unpacked by name.
        sync_inputs = [state, loras_choices, loras_multipliers]
        optional: list[str] = []
        if guidance_phases is not None:
            sync_inputs.append(guidance_phases)
            optional.append("guidance")
        if num_inference_steps is not None:
            sync_inputs.append(num_inference_steps)
            optional.append("steps")
        if sample_solver is not None:
            sync_inputs.append(sample_solver)
            optional.append("sampler")
        if num_inference_steps2 is not None:
            sync_inputs.append(num_inference_steps2)
            optional.append("steps2")

        def unpack(extra):
            values = {"guidance": None, "steps": None, "sampler": None, "steps2": None}
            for name, value in zip(optional, extra):
                values[name] = value
            return values["guidance"], values["steps"], values["sampler"], values["steps2"]

        def sync(state_value, selected, multipliers, *extra):
            return self._build_payload(instance, state_value, selected, multipliers, *unpack(extra))

        def act(action_json, state_value, selected, multipliers, *extra):
            return self._apply_action(
                instance, action_json, state_value, selected, multipliers, *unpack(extra)
            ) + self._prompt_updates(instance, state_value, len(prompt_outputs))

        def serve_media(request_json, state_value):
            return self._serve_media(instance, request_json, state_value)

        with gr.Column(elem_classes=["wgp-lora-browser-host"]) as panel:
            gr.HTML(f"<style>{css}</style>", visible=True)
            gr.HTML(f"<div id='{ids['__ROOT__']}'></div>")

            with gr.Row(visible=False):
                payload_box = gr.Text(elem_id=ids["__PAYLOAD_ID__"], value="")
                action_box = gr.Text(elem_id=ids["__ACTION_ID__"], value="")
                action_btn = gr.Button(elem_id=ids["__ACTION_BTN__"])
                thumb_req = gr.Text(elem_id=ids["__THUMB_REQ_ID__"], value="")
                thumb_btn = gr.Button(elem_id=ids["__THUMB_BTN__"])
                thumb_res = gr.Text(elem_id=ids["__THUMB_RES_ID__"], value="")
                refresh_btn = gr.Button(elem_id=ids["__REFRESH_BTN__"])

        # Install the frontend, then push the first payload into it.
        main.load(fn=None, js=f"() => {{ {script} }}")
        main.load(fn=sync, inputs=sync_inputs, outputs=[payload_box], show_progress="hidden")

        def bridge_js(method: str, element_id: str) -> str:
            return (
                "() => { const api = window.wgpLoraBrowser && window.wgpLoraBrowser['%s'];"
                " if (!api) { return; }"
                " const host = document.getElementById('%s');"
                " const field = host && host.querySelector('textarea, input');"
                " if (field) { api.%s(field.value); } }" % (instance_id, element_id, method)
            )

        payload_box.change(
            fn=None, js=bridge_js("apply", ids["__PAYLOAD_ID__"]), show_progress="hidden"
        )
        thumb_res.change(
            fn=None, js=bridge_js("applyMedia", ids["__THUMB_RES_ID__"]), show_progress="hidden"
        )

        # Native -> plugin. Component change events are the common trigger, so
        # presets, .lset files, imported media settings, accelerator profiles
        # and queue edits all resynchronise without being special-cased.
        watched = [loras_choices, loras_multipliers]
        watched += [
            component
            for component in (guidance_phases, num_inference_steps, sample_solver, num_inference_steps2)
            if component is not None
        ]
        for component in watched:
            if hasattr(component, "change"):
                component.change(fn=sync, inputs=sync_inputs, outputs=[payload_box], show_progress="hidden")

        # Plugin -> native, as one transaction so selection and multipliers can
        # never be written out of step with each other.
        action_btn.click(
            fn=act,
            inputs=[action_box] + sync_inputs,
            outputs=[loras_choices, loras_multipliers, payload_box] + prompt_outputs,
            show_progress="hidden",
        )

        thumb_btn.click(fn=serve_media, inputs=[thumb_req, state], outputs=[thumb_res], show_progress="hidden")

        self._wire_refresh(instance, refresh_btn, state, lset_name, loras_choices, sync, sync_inputs, payload_box)
        print(f"[LoRA Browser] panel built (instance {instance_id}); "
              f"native ids: {ids['__NATIVE_CHOICES__']}, {ids['__NATIVE_MULTIPLIERS__']}")
        return panel

    def _wire_refresh(self, instance, refresh_btn, state, lset_name, loras_choices, sync, sync_inputs, payload_box):
        """Reuse WanGP's own refresh so both lists rebuild the way it expects."""
        native_refresh = getattr(self, "refresh_lora_list", None)
        if not callable(native_refresh) or lset_name is None:
            refresh_btn.click(
                fn=lambda: instance.note("Refresh is unavailable in this WanGP build.", True),
                show_progress="hidden",
            ).then(fn=sync, inputs=sync_inputs, outputs=[payload_box], show_progress="hidden")
            return

        def refresh(state_value, lset_value, selected):
            before = list(self._native_loras(state_value, selected))
            try:
                updates = native_refresh(state_value, lset_value, selected)
            except Exception as error:
                traceback.print_exc()
                instance.note(f"Refresh failed: {error}", True)
                return gr.update(), gr.update()

            after = list(self._native_loras(state_value, selected))
            added, removed = diff_ids(before, after)
            instance.note(
                f"Refreshed - {len(added)} added - {len(removed)} removed - {len(after)} available"
            )
            return updates

        refresh_btn.click(
            fn=refresh,
            inputs=[state, lset_name, loras_choices],
            outputs=[lset_name, loras_choices],
            show_progress="hidden",
        ).then(fn=sync, inputs=sync_inputs, outputs=[payload_box], show_progress="hidden")

    # ----------------------------------------------------- queue history

    #: Sessions' queues followed at once; the least recent beyond it is let go.
    HISTORY_SESSIONS = 16
    #: Seconds between two looks at the queues.
    HISTORY_POLL = 1.0

    def _init_history(self) -> None:
        if self._history is not None:
            return
        self._init_stores()
        save = getattr(self, "_save_queue_to_zip", None)
        namer = getattr(self, "get_model_name", None)
        keys = getattr(self, "ATTACHMENT_KEYS", None)
        self._history = qh.QueueHistory(
            os.path.join(self._data_dir or os.path.join(PLUGIN_DIR, "data"), qh.FOLDER),
            save_zip=save if callable(save) else None,
            describe=namer if callable(namer) else None,
            attachment_keys=keys if isinstance(keys, (list, tuple)) and keys else qh.ATTACHMENT_KEYS,
        )

    def _wgp_lock(self):
        lock = getattr(self, "lock", None)
        return lock if hasattr(lock, "acquire") and hasattr(lock, "release") else None

    def _gen_of(self, state_value) -> dict | None:
        """WanGP's per-session generation dict, which holds its queue."""
        if not isinstance(state_value, dict):
            return None
        getter = getattr(self, "get_gen_info", None)
        gen = None
        if callable(getter):
            try:
                gen = getter(state_value)
            except Exception:
                gen = None
        if gen is None:
            gen = state_value.get("gen")
        return gen if isinstance(gen, dict) else None

    def _watch_gen(self, state_value) -> dict | None:
        """Follow this session's queue from now on: a task is written down
        within a second of entering it, whatever the page does."""
        gen = self._gen_of(state_value)
        if gen is None or self._history is None:
            return gen
        with self._history_guard:
            self._history_gens[id(gen)] = gen
            self._history_gens.move_to_end(id(gen))
            while len(self._history_gens) > self.HISTORY_SESSIONS:
                _, old = self._history_gens.popitem(last=False)
                self._history.release(old)
            if self._history_thread is None or not self._history_thread.is_alive():
                self._history_thread = threading.Thread(
                    target=self._history_loop, name="lora-browser-queue-history", daemon=True)
                self._history_thread.start()
        return gen

    def _history_loop(self) -> None:
        while True:
            self._observe_all()
            time.sleep(self.HISTORY_POLL)

    def _observe_all(self) -> None:
        with self._history_guard:
            gens = list(self._history_gens.values())
        for gen in gens:
            self._observe(gen)

    def _observe(self, gen) -> None:
        history = self._history
        if history is None or gen is None:
            return
        try:
            history.observe(gen, self._wgp_lock())
        except Exception as error:
            # Said once per kind of failure: the loop runs every second.
            text = f"{type(error).__name__}: {error}"
            if text not in self._history_errors:
                self._history_errors.add(text)
                print(f"[LoRA Browser] Queue history: {text}")
                traceback.print_exc()

    def _next_task_id(self, gen: dict) -> int:
        """An id no task in the queue has: WanGP renumbers tasks it merges
        into a queue, and keeps its own counter past the ones it takes."""
        getter = getattr(self, "get_gen_info", None)
        counter = getattr(getter, "__globals__", {}).get("task_id", 0) if callable(getter) else 0
        ids = [task.get("id") for task in list(gen.get("queue") or []) if isinstance(task, dict)]
        numbers = [value for value in [counter, *ids] if isinstance(value, int) and not isinstance(value, bool)]
        return max(numbers + [0]) + 1

    def _wangp_root(self) -> str:
        """WanGP's folder: where wgp.py, which defines the globals, lives."""
        for name in ("get_gen_info", "load_settings_from_file", "get_lora_dir"):
            function = getattr(self, name, None)
            path = getattr(function, "__globals__", {}).get("__file__") if callable(function) else None
            if isinstance(path, str) and path:
                return os.path.dirname(os.path.abspath(path))
        return os.getcwd()

    def _history_css(self, list_id: str) -> str:
        """WanGP's own rules for its queue table, aimed at the history, so the
        two look the same; the copy shipped with the plugin when WanGP's
        stylesheet cannot be read."""
        asset = _read_asset("queue_history.css")
        extras, _, fallback = asset.partition(qh.CSS_FALLBACK_MARK)
        rules = ""
        try:
            path = os.path.join(self._wangp_root(), "shared", "gradio", "ui_styles.css")
            with open(path, "r", encoding="utf-8") as handle:
                rules = qh.queue_css(handle.read(), f"#{list_id}")
        except OSError:
            rules = ""
        if not rules:
            rules = fallback
        return (extras + "\n" + rules).replace("#__LIST__", f"#{list_id}")

    def _queue_scheme(self) -> str:
        config = getattr(self, "server_config", None)
        scheme = config.get("queue_color_scheme", "pastel") if isinstance(config, dict) else "pastel"
        return str(scheme or "pastel")

    def _build_history(self, components: dict):
        """Queue History, built the way WanGP builds Queue Management: an
        accordion holding an HTML table and a row of small buttons."""
        state = components["state"]
        main = components["main"]
        queue_html = components.get("queue_html")
        load_trigger = components.get("load_queue_trigger")
        refresh_trigger = components.get("refresh_form_trigger")
        model_target = components.get("model_choice_target")
        loader = getattr(self, "load_settings_from_file", None)
        can_load = callable(loader) and refresh_trigger is not None and model_target is not None
        can_queue = load_trigger is not None
        save_form = components.get("set_save_form_event")
        # A list, so the wiring below can switch it off for the view.
        setup = [can_queue and callable(save_form)]

        key = getattr(state, "_id", id(state))
        ns = f"wgp-queue-history-{key}"
        ids = {
            "__NS__": ns,
            "__LIST_ID__": f"lbh_list_{key}",
            "__ACTION_ID__": f"lbh_action_{key}",
            "__ACTION_BTN__": f"lbh_action_btn_{key}",
            "__SETUP_BTN__": f"lbh_setup_btn_{key}",
        }
        style = f"<style>{self._history_css(ids['__LIST_ID__'])}</style>"
        script = _read_asset("queue_history.js")
        for placeholder, value in ids.items():
            script = script.replace(placeholder, value)

        def view(state_value, live=False, drawn=None):
            history = self._history
            if history is None:
                return ""
            gen = self._watch_gen(state_value)
            if gen is not None:
                self._observe(gen)
            if drawn is not None and drawn == str(history.revision):
                # The page's refresh, with nothing new since it last drew.
                return gr.update()
            entries = history.entries()
            thumbs = {entry["uid"]: history.thumb_uri(entry) for entry in entries}
            # The style travels with the table: a block of its own would
            # leave a gap in the accordion.
            return style + qh.render(entries, ns, thumbs, can_load, can_queue, live, self._queue_scheme(),
                                     can_setup=setup[0], revision=history.revision)

        def show(state_value):
            return view(state_value)

        def act(action_json, state_value):
            (note, warn, live), form, model, queued = self._history_act(
                action_json, state_value, loader if can_load else None, can_queue)
            if note:
                (gr.Warning if warn else gr.Info)(note)
            try:
                asked = json.loads(action_json or "{}")
            except ValueError:
                asked = {}
            drawn = None
            if isinstance(asked, dict) and asked.get("action") == "refresh" and asked.get("rev") not in (None, ""):
                drawn = str(asked.get("rev"))
            outputs = [view(state_value, live, drawn)]
            if can_load:
                outputs += [form, model]
            if can_queue:
                outputs.append(queued)
            return outputs

        # Collapsed until opened, like Queue Management; a click on its title
        # opens and closes it.
        # A class of its own, so a page laid out around WanGP's queue (Mini
        # Paint NEO's super focused studio) can find the history and keep it
        # beside the queue; the accordion folds shut as WanGP's own does.
        with gr.Accordion("Queue History", open=False, elem_classes=["wgp-queue-history"]) as box:
            with gr.Row():
                listing = gr.HTML(value="", elem_id=ids["__LIST_ID__"])
            with gr.Row(visible=False):
                action_box = gr.Text(elem_id=ids["__ACTION_ID__"], value="")
                action_btn = gr.Button(elem_id=ids["__ACTION_BTN__"])
                setup_btn = gr.Button(elem_id=ids["__SETUP_BTN__"])
            with gr.Row():
                clear_btn = gr.Button("Clear History", size="sm", variant="stop")

        main.load(fn=None, js=f"() => {{ {script} }}")
        main.load(fn=show, inputs=[state], outputs=[listing], show_progress="hidden")
        if queue_html is not None and hasattr(queue_html, "change"):
            # WanGP redraws its queue whenever a task enters or leaves it.
            queue_html.change(fn=show, inputs=[state], outputs=[listing], show_progress="hidden")
        if hasattr(box, "expand"):
            box.expand(fn=show, inputs=[state], outputs=[listing], show_progress="hidden")
        clear_btn.click(fn=None, js="() => { window.wgpQueueHistory && window.wgpQueueHistory('%s', 'clear', ''); }" % ns)
        outputs = [listing]
        if can_load:
            outputs += [refresh_trigger, model_target]
        if can_queue:
            outputs.append(load_trigger)
        action_btn.click(fn=act, inputs=[action_box, state], outputs=outputs, show_progress="hidden")
        if setup[0]:
            try:
                # WanGP saves its form into the session first, exactly as
                # "Add to queue" does; then the task is built from it.
                save_form(setup_btn.click).then(
                    fn=act, inputs=[action_box, state], outputs=outputs, show_progress="hidden")
            except Exception:
                setup[0] = False
                print("[LoRA Browser] Queue History: 'Queue with current setup' could not be wired; it is off.")
                traceback.print_exc()
        print(f"[LoRA Browser] Queue History placed under the queue "
              f"(load: {'on' if can_load else 'off'}, queue again: {'on' if can_queue else 'off'}, "
              f"with current setup: {'on' if setup[0] else 'off'}).")
        return box

    def _form_settings(self, state_value) -> tuple[str, dict]:
        """The model and settings in WanGP's form, as WanGP's save-form step
        has just put them in the session: what "Add to queue" would take."""
        state = state_value if isinstance(state_value, dict) else {}
        model_type = state.get("model_type")
        getter = getattr(self, "get_state_model_type", None)
        if callable(getter):
            try:
                model_type = getter(state)
            except Exception:
                pass
        settings = None
        reader = getattr(self, "get_model_settings", None)
        if model_type and callable(reader):
            try:
                settings = reader(state, model_type)
            except Exception:
                settings = None
        if settings is None and model_type:
            settings = (state.get("all_settings") or {}).get(model_type)
        if not model_type or not isinstance(settings, dict):
            raise LookupError("WanGP's form could not be read. Refresh the page, then try again.")
        return str(model_type), dict(settings)

    def _history_act(self, action_json, state_value, loader, can_queue) -> tuple:
        """One button in the list.  Returns ((message, is a warning, keep
        refreshing), the form's refresh trigger, the model target, the queue
        trigger).  The message goes to WanGP's own notices."""
        history = self._history
        keep = gr.update()
        form, model, queued = keep, keep, keep
        try:
            request = json.loads(action_json or "{}")
        except ValueError:
            request = {}
        if not isinstance(request, dict) or history is None:
            return ("", False, False), form, model, queued
        action = str(request.get("action") or "")
        uid = str(request.get("uid") or "")
        note, warn, live = "", False, False
        try:
            if action == "forget":
                history.forget([uid])
            elif action == "clear":
                count = history.clear()
                note = (f"Removed {count} task{'s' if count != 1 else ''} from the history." if count
                        else "Tasks still in the queue stay in the history.")
            elif action == "load":
                if loader is None:
                    raise LookupError("This WanGP cannot load settings from the history.")
                path = history.settings_file(uid)
                try:
                    # WanGP says what it loaded, as for a settings file.
                    result = loader(state_value, path)
                finally:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                if isinstance(result, (tuple, list)) and len(result) >= 2:
                    form, model = result[0], result[1]
            elif action in ("requeue", "requeue_setup"):
                gen = self._gen_of(state_value)
                if not can_queue or gen is None:
                    raise LookupError("This WanGP cannot take a task back into its queue from here.")
                if action == "requeue":
                    tasks = history.queue_again(uid, self._next_task_id(gen))
                else:
                    model_type, settings = self._form_settings(state_value)
                    tasks = history.queue_with_setup(uid, self._next_task_id(gen), settings, model_type)
                lock = self._wgp_lock()
                if lock is not None:
                    lock.acquire()
                try:
                    waiting = gen.get("inline_queue")
                    if isinstance(waiting, dict):
                        waiting = [{"id": 0, "params": waiting}]
                    gen["inline_queue"] = (list(waiting) if isinstance(waiting, list) else []) + tasks
                finally:
                    if lock is not None:
                        lock.release()
                # A new value makes WanGP's "Load Queue" read gen["inline_queue"].
                queued = f"lora-browser-history-{time.time():.6f}"
                prompt = str(tasks[0]["params"].get("prompt") or "")
                said = "Added to the queue again" if action == "requeue" else \
                    "Added to the queue with your current setup"
                note = f"{said}: '{prompt[:100]}'" if prompt else f"{said}."
                live = True
        except LookupError as error:
            note, warn = str(error), True
        except Exception as error:
            note, warn = f"That did not work: {error}", True
            traceback.print_exc()
        return (note, warn, live), form, model, queued

    # ---------------------------------------------------------- payload

    def _catalogue_index(self, instance: InstanceState, inventory) -> dict:
        """Civitai name and trigger words per LoRA, cached on sidecar mtime."""
        index: dict[str, Any] = {}
        for entry in inventory.entries:
            if not entry.path:
                continue
            directory = cat.sidecar_dir(entry.path)
            if directory is None:
                continue
            try:
                stamp = os.path.getmtime(directory)
            except OSError:
                stamp = 0.0

            cached = instance.catalogue_cache.get(entry.id)
            if cached is not None and cached[0] == stamp:
                index[entry.id] = cached[1]
                continue

            record = cat.read_index(entry.path)
            instance.catalogue_cache[entry.id] = (stamp, record)
            index[entry.id] = record
        return index

    def _ltx_releases(self, inventory, catalogue: dict) -> dict[str, tuple[str, str]]:
        """Each LoRA's LTX release and what says so (``ltx_version.detect``)."""
        marks = self._metadata.ltx_versions() if self._metadata else {}
        releases = {}
        for entry in inventory.entries:
            if entry.id.startswith("_lora_browser/"):
                continue
            index = catalogue.get(entry.id)
            names = (
                getattr(index, "version_name", "") if index else "",
                getattr(index, "civitai_name", "") if index else "",
                entry.name,
                entry.parent,
            )
            releases[entry.id] = lv.detect(
                marks.get(entry.id, ""),
                getattr(index, "base_model", "") if index else "",
                names,
                (lambda path=entry.path: self._ltx_metadata.metadata(path)) if entry.path else None,
            )
        return releases

    def _ltx_panel(self, instance: InstanceState, model_type: str) -> dict | None:
        """The LTX release filter's state, on an LTX checkpoint only."""
        if not instance.sided:
            return None
        return {
            "checkpoint": lv.checkpoint_version(self._model_def(model_type)),
            "filter": self._metadata.ltx_filter if self._metadata else "all",
        }

    def _context(
        self, instance: InstanceState, state_value, selected, multipliers, guidance, steps=None,
        sampler=None, steps2=None,
    ):
        model_type = self._model_type(state_value)
        model_def = self._model_def(model_type)
        phases = up.resolve_phases(model_def, guidance)
        lora_dir = self._lora_dir(model_type)
        inventory = build_inventory(self._native_loras(state_value, selected), lora_dir)
        stack = up.Stack.from_native(selected, multipliers)
        context = up.ScheduleContext.from_native(steps, model_def, phases, sampler, steps2)

        instance.model_key = model_type
        instance.lora_dir = lora_dir
        instance.inventory_ids = inventory.ids
        instance.sided = up.is_ltx2(model_def)
        # A baked file named without the lines saying what it holds gets them
        # back from its recipe, so it is a group again -- and can be rebuilt.
        try:
            self._stack_files(instance, inventory).restore_groups(stack)
        except OSError:
            pass
        up.remember_hidden_phases(stack, phases, instance.phase_memory)
        up.forget_superseded_phases(stack, instance.hidden_phases)
        # Bring the region editor back in line with the native tokens before
        # anything reads or writes them.
        up.sync_schedules(stack, phases, instance.schedules, context)
        return model_type, inventory, stack, phases, context

    def _build_payload(
        self, instance: InstanceState, state_value, selected, multipliers, guidance, steps=None,
        sampler=None, steps2=None,
    ) -> str:
        try:
            model_type, inventory, stack, phases, context = self._context(
                instance, state_value, selected, multipliers, guidance, steps, sampler, steps2
            )
            status, warn = instance.take_status()

            # Build whatever the stack selects and does not have yet: a copy
            # starts the moment a setting needs it, however the setting came.
            files = self._stack_files(instance, inventory)
            files.ensure(stack)

            entries, bakes = self._profile_entries(stack, files)
            # Halves off for having nothing to apply: not "off" for Enable all.
            needless = self._needless(stack, files)
            signature = up.stack_signature(selected, multipliers)

            catalogue = self._catalogue_index(instance, inventory)
            name_index = stack_text.NameIndex(inventory, self._civitai_names(catalogue))
            rows = up.build_active_rows(
                inventory, stack, phases, instance.phase_memory, catalogue,
                instance.schedules, context,
            )
            rows = sm.fold_rows(rows, stack, lambda lora_id: files.describe(lora_id, catalogue), files.known)
            rows = files.decorate(rows, stack, catalogue)
            for row in rows:
                # Each entry with strengths of its own: the row, its sound
                # side, or a shrunk group's file per phase.
                tracks = [row] + ([row["sound_track"]] if row.get("sound_track") else []) \
                    + list(row.get("phase_tracks") or [])
                for track in tracks:
                    track["phase_summary"] = up.phase_summary(track.get("multiplier_raw", "1"), phases)
                    parked = instance.parked_schedules
                    track["parked"] = [
                        (track["id"], index) in parked
                        or (index == 0 and (track["id"], up.SHARED_PHASE) in parked)
                        for index in range(phases.capacity)
                    ]
            rows = self._with_doubles(rows, stack, files, phases, catalogue)
            missing = [row for row in rows if row["missing"]]
            if missing and not status:
                names = ", ".join(row["name"] for row in missing[:3])
                status = f"{len(missing)} selected LoRA(s) missing locally: {names}"
                warn = True

            complete, incomplete = (
                self._profiles.partition(inventory.ids) if self._profiles else ([], [])
            )
            payload = {
                "revision": instance.next_revision(),
                "model_key": model_type,
                "phases": {"capacity": phases.capacity, "effective": phases.effective},
                "phase_labels": up.phase_labels(phases.effective),
                "items": up.build_items(
                    inventory, stack, phases, self._metadata, model_type,
                    instance.phase_memory, catalogue, files.aliases(stack), files.inside_of(stack),
                    self._ltx_releases(inventory, catalogue) if instance.sided else None,
                ),
                # LTX checkpoints list every LTX release's LoRAs: which one
                # this checkpoint is, and which the grid shows.
                "ltx": self._ltx_panel(instance, model_type),
                # Shrinking again waits for the shrunk stack to be taken apart.
                "can_shrink": not any(group.weighted for group in sm.groups(stack).values()),
                "active": rows,
                # The trigger words of the LoRAs that run, for the Triggers
                # bar: the panel marks which WanGP's prompt already has and
                # puts a missing one at the start of the prompt.
                "triggers": up.stack_triggers(rows, catalogue),
                "profiles": complete + incomplete,
                # Named so the dropdown can flag a profile this model can only
                # apply in part -- it is still selectable.
                "profiles_incomplete": incomplete,
                "active_profile": self._profiles.match(entries, bakes) if self._profiles else "",
                "default_profile": self._metadata.default_profile(model_type) if self._metadata else "",
                "civitai_key_set": bool(self._civitai_key()),
                "zoom_px": self._metadata.zoom_px if self._metadata else 104,
                "sort_mode": self._metadata.sort_mode if self._metadata else "name",
                "name_mode": self._metadata.name_mode if self._metadata else "civitai",
                "stack_view": self._metadata.stack_view if self._metadata else "list",
                # Visual only / audio only: LTX-2 LoRAs have a picture side
                # and a sound side, and a copy of one can be built.
                "av_supported": files.sided and files.store is not None,
                # What is building for this stack right now, if anything.
                "builds": self._build_summary(files, stack),
                "built": self._built_summary(files),
                "slider_min": up.SLIDER_MIN,
                "slider_max": up.SLIDER_MAX,
                "slider_step": up.SLIDER_STEP,
                "nudge_step": up.NUDGE_STEP,
                "value_min": up.VALUE_MIN,
                "value_max": up.VALUE_MAX,
                "value_decimals": up.VALUE_DECIMALS,
                # Schedule coordinates: how long the run is, and whether the
                # plugin may claim exact step numbers for a phase-specific
                # schedule -- only where each phase is a stage of known length
                # (LTX-2, MiniMax H3), and then how long each one is.
                "steps": context.steps,
                "phase_boundaries_known": context.boundaries_known,
                "phase_steps": list(context.phase_steps),
                # The frontend commits a resync when it sees this, so the
                # timelines follow the step counter, and the tokens the phase
                # mode, without the user asking.
                "schedules_out_of_sync": up.schedules_need_resync(
                    stack, phases, instance.schedules, context
                ) or up.phase_structure_needs_fit(stack, phases, instance.hidden_phases),
                # Step schedules only mean what they show in One Phase guidance,
                # or on a model whose phases are stages of known length.
                "scheduling_enabled": up.scheduling_allowed(phases),
                "scheduling_disabled_reason": up.SCHEDULING_DISABLED_REASON,
                "schedule_slot_limits": {
                    "min": sch.MIN_SLOTS, "max": sch.MAX_SLOTS, "default": sch.DEFAULT_SLOTS,
                },
                # What the two bulk switches would change right now.
                "can_disable_all": any(on for _, on, _ in stack.user_entries()),
                "can_enable_all": any(entry.id not in needless for entry in stack.disabled),
                # The LoRAs that run, as text the paste box reads back.
                "stack_text": stack_text.format_stack(
                    [
                        (entry.id, entry.multiplier, self._text_mode(entry, entries), entry.group,
                         bakes.get(entry.group, ""), entry.weight)
                        for entry in entries if entry.enabled
                    ],
                    name_index,
                ),
                # Set only on the payload answering a pasted stack.
                "paste_report": instance.take_paste_report(),
                "shrink_plan": instance.take_shrink_report(),
                "bake_plan": instance.take_bake_report(),
                # The compression levels, and the one Shrink and Bake use.
                "levels": [{"key": key, "label": label, "quality": quality} for key, label, quality in bk.LEVELS],
                "compression": self._compression(),
                # Two recipes side by side, while the compare view is open.
                "compare": self._compare_view(instance, state_value, inventory, model_type),
                "signature": signature,
                "status": status,
                "status_warn": warn,
            }
            return json.dumps(payload)
        except Exception as error:
            traceback.print_exc()
            # The frontend shows the native controls again when it sees this.
            return json.dumps({"error": f"LoRA Browser could not render: {error}"})

    # ------------------------------------------------------------ compare

    @staticmethod
    def _gallery(state_value) -> tuple[list, list, int]:
        """WanGP's image and video gallery: its files, the settings each was
        made with, and the one selected."""
        gen = state_value.get("gen") if isinstance(state_value, dict) else None
        if not isinstance(gen, dict):
            return [], [], -1
        files = list(gen.get("file_list") or [])
        settings = list(gen.get("file_settings_list") or [])
        if not files:
            return files, settings, -1
        # WanGP follows its newest file for as long as that one is selected.
        if gen.get("last_selected", True):
            return files, settings, len(files) - 1
        try:
            chosen = int(gen.get("selected", 0))
        except (TypeError, ValueError):
            chosen = 0
        return files, settings, max(0, min(chosen, len(files) - 1))

    @staticmethod
    def _file_url(path: Any) -> str:
        """Where the browser fetches a gallery file: Gradio serves WanGP's
        output folders, the gallery's own files with them."""
        if not isinstance(path, str) or not path:
            return ""
        return "/gradio_api/file=" + quote(os.path.abspath(path).replace("\\", "/"), safe="/:")

    @staticmethod
    def _media_kind(path: Any) -> str:
        extension = os.path.splitext(str(path or ""))[1].lower()
        return "image" if extension in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif") else "video"

    @staticmethod
    def _compare_pick(files, settings, index) -> dict:
        """One of the gallery's files for a side, with the settings it was made
        with as they are now: a side does not change under the person
        comparing it."""
        index = max(0, min(int(index), len(files) - 1))
        found = settings[index] if index < len(settings) else None
        return {"source": "gallery", "index": index, "path": files[index],
                "settings": copy.deepcopy(found) if isinstance(found, dict) else None}

    def _compare_action(self, instance, action, state_value, stack, inventory, phases, model_type, live) -> bool:
        """Open, steer and apply the compare view. Only Apply moves native state.

        Either side shows any of the gallery's videos, or a file dropped on it;
        the right one is the one edited and applied.
        """
        kind = str(action.get("type", ""))
        files, settings, chosen = self._gallery(state_value)
        if kind == "compare_close":
            instance.compare = None
            return False
        if kind == "compare_open":
            if files:
                left = self._compare_pick(files, settings, chosen)
                right = self._compare_pick(files, settings, len(files) - 1)
            else:
                # No video yet: the right side is what WanGP has now.
                selected, multipliers, guidance, steps, sampler, steps2 = live
                right = {"source": "current", "settings": {
                    "activated_loras": list(selected or []), "loras_multipliers": multipliers or "",
                    "guidance_phases": guidance, "num_inference_steps": steps, "sample_solver": sampler or "",
                    "num_inference_steps2": steps2, "model_type": model_type,
                }}
                left = {"source": "none"}
            instance.compare = {"left": left, "right": right}
            return False
        if instance.compare is None:
            return False
        if kind == "compare_apply":
            return self._compare_apply(instance, action, stack, inventory, phases)
        side = str(action.get("side", ""))
        if side not in ("left", "right"):
            return False
        if kind == "compare_pick":
            if not files:
                return False
            try:
                index = int(action.get("index", 0))
            except (TypeError, ValueError):
                return False
            instance.compare[side] = self._compare_pick(files, settings, index)
        elif kind == "compare_clear":
            instance.compare[side] = {"source": "none"}
        elif kind == "compare_file":
            found = action.get("settings")
            if not isinstance(found, dict) or len(json.dumps(found)) > cmp.MAX_SETTINGS_BYTES:
                instance.note("That file has no settings the panel can read.", True)
                return False
            instance.compare[side] = {"source": "file", "name": display_name(action.get("name") or "")[:200],
                                      "settings": found}
        return False

    def _compare_apply(self, instance, action, stack, inventory, phases) -> bool:
        """The right side's LoRA values, edits and all, its prompt, or both, as
        WanGP's settings. Returns whether the LoRAs moved; a prompt goes out
        through its own component (``take_prompt``).

        What it did is the status, and the view's ``result`` too -- with the
        ticket the browser sent, so the pop-up shows the answer to its own
        Apply and not an older one.
        """
        ticket = action.get("ticket")
        ticket = ticket if isinstance(ticket, int) and not isinstance(ticket, bool) else None

        def answer(text: str, warn: bool) -> None:
            instance.note(text, warn)
            instance.compare["result"] = {"ticket": ticket, "text": text, "warn": warn}

        right = instance.compare.get("right") or {}
        found = right.get("settings")
        what = str(action.get("what") or "loras")
        if what not in ("loras", "prompt", "both"):
            answer("Nothing was applied.", True)
            return False
        if not isinstance(found, dict):
            answer("The right side has no settings to apply.", True)
            return False
        parts = []
        warn = ""
        if what in ("prompt", "both"):
            prompt = found.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                answer("The right side has no prompt to apply.", True)
                return False
            if not instance.prompt_writable:
                answer("This WanGP build does not let the panel set the prompt.", True)
                return False
            instance.pending_prompt = prompt
            parts.append("prompt")
        changed = False
        if what in ("loras", "both"):
            model_type = str(found.get("model_type") or "")
            model_def = self._model_def(model_type) if model_type else {}
            recipe = cmp.from_settings(found, model_def, inventory.ids)
            own_phases = up.resolve_phases(model_def, found.get("guidance_phases", 1))
            result = cmp.apply_edits(
                recipe["selected"], recipe["multipliers"], own_phases,
                action.get("changes"), action.get("added"), recipe["steps"], inventory.ids,
            )
            # The right side is the truth for these now, as a paste is: nothing
            # remembered about how they were set before -- a phase 2 of the
            # last recipe, a timeline -- may fill in what this one says.
            for lora_id in set(result.ids) | {lora_id for lora_id, _, _ in result.user_entries()}:
                instance.phase_memory.pop(lora_id, None)
                instance.hidden_phases.pop(lora_id, None)
                for key in [key for key in instance.schedules if key[0] == lora_id]:
                    del instance.schedules[key]
            # Into the guidance mode WanGP is in now, keeping what a narrower
            # mode cuts for when it widens again.
            up.fit_phase_structure(result, phases, instance.hidden_phases)
            stack.ids, stack.tokens = result.ids, result.tokens
            stack.separator_index, stack.disabled, stack.groups = result.separator_index, result.disabled, result.groups
            stack.weights = result.weights
            missing = [
                lora_id for lora_id, _, _ in stack.user_entries()
                if inventory.get(lora_id) is None and not dv.is_derived(lora_id)
            ]
            if missing:
                names = ", ".join(display_name(lora_id) for lora_id in missing[:3])
                warn = f" {len(missing)} of its LoRAs are not in this model's list: {names}"
            parts.append("LoRA values")
            changed = True
        answer(f"Applied the right side's {' and '.join(parts)} to your settings.{warn}", bool(warn))
        return changed

    def _prompt_updates(self, instance, state_value, outputs: int) -> tuple:
        """What the prompt components are given after an action: nothing, or
        the prompt Apply chose -- set the way WanGP's own presets set it, so
        its prompt wizard reads the new prompt rather than keep its own."""
        prompt = instance.take_prompt()
        if prompt is None or outputs <= 0:
            return tuple(gr.update() for _ in range(max(0, outputs)))
        if isinstance(state_value, dict):
            state_value["apply_success"] = 1
        updates = [gr.update(value=prompt)]
        if outputs > 1:
            updates.append(gr.update(value=f"lora-browser-{instance.next_revision()}"))
        return tuple(updates)

    def _compare_view(self, instance, state_value, inventory, model_type) -> dict | None:
        """Both sides of the compare view, as the browser draws them."""
        if instance.compare is None:
            return None
        files, settings, chosen = self._gallery(state_value)

        def side(spec: dict) -> dict:
            source = spec.get("source", "none")
            path, found, name = "", None, ""
            if source == "gallery":
                index = int(spec.get("index", 0))
                path = spec.get("path") or (files[index] if 0 <= index < len(files) else "")
                if "settings" in spec:
                    found = spec.get("settings")
                elif 0 <= index < len(settings):
                    found = settings[index]
                name = display_name(path)
            elif source in ("file", "current"):
                found, name = spec.get("settings"), spec.get("name", "")
            own_type = str(found.get("model_type") or "") if isinstance(found, dict) else ""
            recipe = cmp.from_settings(found, self._model_def(own_type or model_type), inventory.ids)
            if recipe is not None:
                recipe.pop("multipliers", None)
            return {
                "source": source,
                "index": spec.get("index", -1),
                "name": name,
                "url": self._file_url(path) if source == "gallery" else "",
                "kind": self._media_kind(path or name),
                "recipe": recipe,
                "model_type": own_type,
            }

        return {
            "count": len(files),
            "selected": chosen,
            "model_type": model_type,
            "left": side(instance.compare.get("left") or {}),
            "right": side(instance.compare.get("right") or {}),
            # What the last Apply did, and whether Apply can set the prompt.
            "result": instance.compare.get("result"),
            "prompt_writable": instance.prompt_writable,
        }

    def _profile_entries(self, stack: up.Stack, files: StackFiles) -> tuple[list[ProfileEntry], dict[str, str]]:
        """User-editable part of the stack, switched-off LoRAs included where
        they sit -- accelerator LoRAs are excluded -- each by its original's id
        with its mode and group, and the size each baked group is baked at.
        A baked group is listed as its members, where the group sits."""
        found = sm.groups(stack)
        member_of = {member: group.letter for group in found.values() for member in group.members
                     if not group.inside(member)}
        baked = {value: (group, track) for group in found.values() for track, value in group.bakes.items()}
        skipped = stack.skipped()
        entries: list[ProfileEntry] = []
        bakes: dict[str, str] = {}
        listed: set[str] = set()
        for lora_id, on, token in stack.user_entries():
            group, track = baked.get(lora_id, (None, ""))
            members = group.track_members(track) if group else [lora_id]
            if group:
                bakes[group.letter] = dv.bake_spec(dv.parse(group.bake).size, sm.file_modes(group))
                if group.phased:
                    # A file per phase: its LoRAs once, at the group's
                    # multiplier, each with what it brings to each phase.
                    if group.letter in listed:
                        continue
                    listed.add(group.letter)
                    token = sm.group_token(stack, group)
            for member in members:
                source, mode = files.source(member)
                weight = None
                if group is not None and group.weighted:
                    values = group.weights.get(member, [1.0])
                    weight = list(values) if group.phased else values[0]
                entries.append(ProfileEntry(
                    id=source, multiplier=token, enabled=on, mode=mode,
                    group=group.letter if group else member_of.get(member, ""),
                    skipped=(not on) and lora_id in skipped,
                    weight=weight,
                ))
        return entries, bakes

    def _apply_entries(self, stack: up.Stack, files: StackFiles, entries: list[ProfileEntry],
                       bakes: dict[str, int]) -> None:
        """Rebuild the user side of the stack from profile-style entries:
        modes as built copies, groups as group lines, bakes as baked files.
        Anything not on disk yet is built by the next payload."""
        native, skipped, groups, seen, weights = [], set(), {}, set(), {}
        # A LoRA both inside a baked group's file and beside it: the copy
        # beside it waits for the file to take the group's place.
        baked_letters = {letter for letter in bakes}
        inside = {(dv.split_id(entry.id, entry.mode) if files.sided else entry.id)
                  for entry in entries if entry.group in baked_letters}
        beside: dict[str, tuple[str, bool, str]] = {}
        for index, entry in enumerate(entries):
            lora_id = dv.split_id(entry.id, entry.mode) if files.sided else entry.id
            if entry.group not in baked_letters and lora_id in inside:
                mark = f"\x00beside:{index}"
                beside[mark] = (lora_id, entry.enabled, entry.multiplier)
                native.append((mark, entry.enabled, entry.multiplier))
                continue
            if lora_id in seen:
                continue            # a sound half, on a model without a sound side
            seen.add(lora_id)
            native.append((lora_id, entry.enabled, entry.multiplier))
            if entry.skipped and not entry.enabled:
                skipped.add(lora_id)
            if entry.group:
                groups.setdefault(entry.group, []).append(lora_id)
                if entry.weight is not None:
                    weights.setdefault(entry.group, {})[lora_id] = (
                        [float(value) for value in entry.weight] if isinstance(entry.weight, (list, tuple))
                        else [float(entry.weight)])
        stack.set_user_entries(native, skipped)
        stack.groups = {letter: members for letter, members in groups.items() if len(members) >= 2}
        # A shrunk group's members bring their weights to its baked file.
        stack.weights = {letter: found for letter, found in weights.items() if letter in stack.groups}
        for letter, spec in bakes.items():
            size, modes = dv.parse_bake_spec(spec)
            group = sm.groups(stack).get(letter)
            if group is not None and not group.baked and size:
                sm.set_bakes(stack, letter, files.bake_ids(group, size))
                for track, mode in modes.items():
                    sm.set_file_mode(stack, letter, track, mode)
        self._place_beside(stack, beside)
        sm.repair(stack, files.known)
        sm.sync_tokens(stack)
        sm.settle(stack, files.empty)

    @staticmethod
    def _place_beside(stack: up.Stack, beside: dict[str, tuple[str, bool, str]]) -> None:
        """Put each LoRA held for a place beside a baked file where it stood."""
        if not beside:
            return
        entries, skipped = stack.user_entries(), stack.skipped()
        stack.set_user_entries([beside.get(value, (value, on, token)) for value, on, token in entries], skipped)

    def _with_doubles(self, rows: list[dict], stack: up.Stack, files: StackFiles, phases, catalogue) -> list[dict]:
        """The doubles, each a row where it stood: off, its switch locked."""
        if not stack.doubles:
            return rows
        system = sum(1 for row in rows if row.get("system_managed"))
        found = list(rows)
        for double in sorted(stack.doubles, key=lambda item: item.at):
            source, mode = files.source(double.id)
            # Right after its twin, where there is one; else where it stood.
            twin = next((index for index, row in enumerate(found)
                         if row.get("kind") != "double" and (row.get("source_id") or row.get("id")) == source), -1)
            row = dict(files.describe(double.id, catalogue), id=double.id)
            row.update(up.multiplier_fields(double.token, phases, double.id, {}, with_schedules=False))
            row.update(
                kind="double", double=True, enabled=False, system_managed=False, skipped=False,
                source_id=source, mode=mode, summary=up.describe_token(double.token, phases),
                phase_summary=up.phase_summary(double.token, phases), empty=False,
                build={"state": "original"},
            )
            found.insert(twin + 1 if twin >= 0 else min(system + max(0, int(double.at)), len(found)), row)
        return found

    def _build_summary(self, files: StackFiles, stack: up.Stack) -> dict:
        status = self._builder.status()
        waiting = files.waiting(stack)
        failed = {key: message for key, message in status["failed"].items() if key in waiting}
        try:
            lost = files.lost(stack)
        except OSError:
            lost = {}
        return {
            "running": status["running"],
            "current": status["current"],
            "queued": len(status["queued"]),
            "finished": status["finished"],
            "waiting": len(waiting),
            "failed": failed,
            # Built file -> the LoRAs it is made from that are nowhere in
            # WanGP's LoRA folder, so it cannot be built.
            "lost": lost,
            # Every failure, not only this stack's: the poll compares against it.
            "failures": len(status["failed"]),
            "generation": status["generation"],
        }

    def _built_summary(self, files: StackFiles) -> dict:
        store = files.store
        if store is None or not (os.path.isdir(store.root) or os.path.isdir(store.link)):
            return {"count": 0, "bytes": 0}
        try:
            listed = store.files()
        except OSError:
            return {"count": 0, "bytes": 0}
        return {"count": len(listed), "bytes": sum(item.get("bytes", 0) for item in listed)}

    # ----------------------------------------------------------- actions

    def _apply_action(
        self, instance: InstanceState, action_json, state_value, selected, multipliers, guidance,
        steps=None, sampler=None, steps2=None,
    ):
        no_change = (gr.update(), gr.update())
        try:
            action = json.loads(action_json or "{}")
        except (TypeError, ValueError):
            return no_change + (gr.update(),)

        native = (guidance, steps, sampler, steps2)
        try:
            model_type, inventory, stack, phases, context = self._context(
                instance, state_value, selected, multipliers, *native
            )
            if isinstance(action, dict) and str(action.get("type", "")).startswith("compare_"):
                changed = self._compare_action(
                    instance, action, state_value, stack, inventory, phases, model_type,
                    (selected, multipliers) + native,
                )
            else:
                changed = self._dispatch(instance, action, stack, inventory, phases, model_type, context)
            # Shapes a hand edit or a preset may have broken, then every
            # member of a group carrying its lead's multiplier.
            changed = sm.repair(stack, self._stack_files(instance, inventory).known) or changed
            changed = sm.sync_tokens(stack) or changed
            # A shrunk group's file for one phase runs in that phase only.
            changed = sm.pin_tracks(stack, phases.capacity) or changed

            if not changed:
                payload = self._build_payload(instance, state_value, selected, multipliers, *native)
                return no_change + (payload,)

            up.normalize_stack_tokens(stack, phases, instance.phase_memory)
            values, multiplier_text = stack.to_native(inventory)
            payload = self._build_payload(instance, state_value, values, multiplier_text, *native)
            return gr.update(value=values), gr.update(value=multiplier_text), payload
        except Exception as error:
            traceback.print_exc()
            instance.note(f"Action failed: {error}", True)
            payload = self._build_payload(instance, state_value, selected, multipliers, *native)
            return no_change + (payload,)

    def _dispatch(self, instance, action, stack, inventory, phases, model_type, context=None) -> bool:
        """Apply one typed frontend action. Returns True when native state moved."""
        kind = str(action.get("type", ""))

        if kind == "ready":
            instance.ready = True
            return False

        if kind == "batch":
            changed = False
            for item in action.get("actions", []) or []:
                if isinstance(item, dict):
                    changed = self._dispatch(
                        instance, item, stack, inventory, phases, model_type, context
                    ) or changed
            return changed

        if kind == "toggle":
            lora_id = normalize_id(action.get("id"))
            # A LoRA in a mode, or baked into a group, is still its tile.
            files = self._stack_files(instance, inventory)
            holder = files.inside_of(stack).get(lora_id)
            if holder and action.get("enabled"):
                # Held only inside a baked file: it goes in again on its own,
                # beside the file, and applies twice.
                if inventory.get(lora_id) is None:
                    instance.note("That LoRA is not available for the current model.", True)
                    return False
                if not stack.add(lora_id, phases.capacity):
                    return False
                instance.note(f"Added {display_name(lora_id)} on its own, beside {holder}, whose file already "
                              "holds it: it applies twice now. Unshrinking makes this copy a double, kept off.")
                return True
            alias = files.aliases(stack).get(lora_id)
            if alias is not None and alias[0] != lora_id:
                native, on = alias
                if action.get("enabled"):
                    return False if on else self._enable(instance, stack, files, native, True)
                return self._remove(instance, stack, files, native)
            # Only LoRAs WanGP actually offers may be activated.
            if action.get("enabled"):
                if stack.disabled_entry(lora_id) is not None:
                    # Switched off, not gone: its tile brings it back as it was.
                    return stack.add(lora_id, phases.capacity)
                if inventory.get(lora_id) is None:
                    instance.note("That LoRA is not available for the current model.", True)
                    return False
                return stack.add(lora_id, phases.capacity)
            return stack.remove(lora_id)

        if kind == "remove":
            files = self._stack_files(instance, inventory)
            letter = str(action.get("group", "") or "")
            if letter:
                return sm.remove_group(stack, letter)
            return self._remove(instance, stack, files, normalize_id(action.get("id")))

        if kind == "reorder":
            # The panel's rows, dragged into another order: WanGP gets its
            # LoRAs and their multipliers in that order.
            order = action.get("order")
            if not isinstance(order, list):
                return False
            return sm.reorder(stack, [str(key) for key in order[:500]],
                              self._stack_files(instance, inventory).known)

        if kind == "remove_double":
            lora_id = normalize_id(action.get("id"))
            kept = [double for double in stack.doubles if double.id != lora_id]
            if len(kept) == len(stack.doubles):
                return False
            stack.doubles = kept
            return True

        if kind == "set_enabled":
            # Off keeps the multiplier -- schedule and all -- where WanGP keeps
            # the rest of the stack, and applies none of it.
            return self._enable(
                instance, stack, self._stack_files(instance, inventory),
                normalize_id(action.get("id")), bool(action.get("value")), str(action.get("group", "") or ""),
            )

        if kind in ("set_mode", "set_mode_all", "group_create", "group_add", "group_leave",
                    "ungroup", "bake", "bake_plan", "unbake", "group_separate", "file_mode"):
            return self._mode_action(instance, action, stack, self._stack_files(instance, inventory))

        if kind in ("shrink_plan", "shrink", "unshrink"):
            return self._shrink_action(instance, action, stack, self._stack_files(instance, inventory), phases)

        if kind == "build_retry":
            self._builder.retry(normalize_id(action.get("id")))
            return False

        if kind == "compression":
            if self._metadata:
                self._metadata.set_compression(action.get("value"))
            return False

        if kind == "view":
            if self._metadata:
                self._metadata.set_stack_view(action.get("value"))
            return False

        if kind == "set_strength":
            # Routes itself: a scheduled phase moves its schedule base, an
            # unscheduled one moves the plain scalar.
            return up.set_phase_value(
                stack,
                normalize_id(action.get("id")),
                int(action.get("phase", 0) or 0),
                action.get("value"),
                phases,
                instance.phase_memory,
                bool(action.get("linked", False)),
                instance.schedules,
            )

        if kind.startswith("schedule_"):
            return self._schedule_action(instance, action, stack, phases, context)

        if kind == "convert_simple":
            return up.convert_to_simple(stack, normalize_id(action.get("id")), phases)

        if kind == "favorite":
            if self._metadata:
                self._metadata.set_favorite(model_type, normalize_id(action.get("id")), bool(action.get("value")))
            return False

        if kind == "tag":
            if self._metadata:
                self._metadata.set_tag(model_type, normalize_id(action.get("id")), action.get("value", ""))
            return False

        if kind == "zoom":
            if self._metadata:
                self._metadata.set_zoom(action.get("value"))
            return False

        if kind == "sort":
            if self._metadata:
                self._metadata.set_sort_mode(action.get("value"))
            return False

        if kind == "ltx_filter":
            if self._metadata:
                self._metadata.set_ltx_filter(action.get("value"))
            return False

        if kind == "ltx_version":
            # A LoRA marked as one LTX release by hand, or given back to
            # detection; presentation only, nothing native changes. Only a
            # LoRA WanGP lists for this model can be marked.
            lora_id = normalize_id(action.get("id"))
            if self._metadata and inventory.get(lora_id) is not None:
                self._metadata.set_ltx_version(lora_id, action.get("value"))
            return False

        if kind == "name_mode":
            if self._metadata:
                self._metadata.set_name_mode(action.get("value"))
            return False

        if kind == "civitai_key":
            if self._metadata:
                if os.environ.get("CIVITAI_API_KEY", "").strip():
                    instance.note(
                        "CIVITAI_API_KEY is set in the environment and takes precedence.", True
                    )
                    return False
                stored = self._metadata.set_civitai_api_key(action.get("value"))
                instance.note("Civitai API key saved." if stored else "Civitai API key cleared.")
            return False

        if kind == "disable_all":
            return self._set_all_enabled(instance, stack, False)

        if kind == "enable_all":
            return self._set_all_enabled(instance, stack, True, self._stack_files(instance, inventory))

        if kind == "stack_paste":
            return self._paste_stack(instance, action, stack, inventory, phases, context)

        if kind == "paste_schedule":
            return self._paste_schedule(instance, action, stack, phases, context)

        if kind.startswith("profile_"):
            return self._profile_action(instance, action, stack, inventory, phases, model_type)

        return False

    def _schedule_action(self, instance, action, stack, phases, context) -> bool:
        """Apply one timeline action. Python validates every committed range.

        The frontend never writes a raw token: it says what the user did and
        this decides whether the native multiplier moves at all.
        """
        kind = str(action.get("type", ""))
        lora_id = normalize_id(action.get("id"))
        phase = action.get("phase", 0)
        args = (phases, instance.phase_memory, instance.schedules, context)

        try:
            if kind == "schedule_enable":
                return up.schedule_enable(stack, lora_id, phase, *args)

            if kind == "schedule_set_base":
                return up.schedule_set_base(
                    stack, lora_id, phase, action.get("value"), *args,
                    linked=bool(action.get("linked", False)),
                )

            if kind == "schedule_add_region":
                return up.schedule_add_region(
                    stack, lora_id, phase, *args,
                    start=action.get("start"), end=action.get("end"),
                )

            if kind == "schedule_commit_region":
                return up.schedule_commit_region(
                    stack, lora_id, phase, str(action.get("region_id", "")),
                    action.get("start"), action.get("end"), *args,
                    keep_width=bool(action.get("keep_width", False)),
                )

            if kind == "schedule_set_region_strength":
                return up.schedule_set_region_strength(
                    stack, lora_id, phase, str(action.get("region_id", "")),
                    action.get("value"), *args,
                )

            if kind == "schedule_delete_region":
                return up.schedule_delete_region(
                    stack, lora_id, phase, str(action.get("region_id", "")), *args
                )

            if kind == "schedule_clear_phase":
                return up.schedule_clear_phase(stack, lora_id, phase, *args)

            if kind == "schedule_set_kind":
                return up.schedule_set_kind(
                    stack, lora_id, phase, bool(action.get("per_step")), *args,
                    parked=instance.parked_schedules,
                )

            if kind == "schedule_set_steps":
                return up.schedule_set_steps(
                    stack, lora_id, phase, action.get("steps") or [], action.get("value"), *args
                )

            if kind == "schedule_set_values":
                return up.schedule_set_values(stack, lora_id, phase, action.get("values") or [], *args)

            if kind == "schedule_fill_stage_2":
                # Described before it writes: afterwards stage 2 is drawn, and
                # there is nothing left on offer to describe.
                fill = up.stage_2_fill(
                    up.codec.classify(stack.token_for(lora_id), phases.capacity), phases, context
                )
                changed = up.schedule_fill_stage_2(stack, lora_id, *args)
                if changed and fill is not None:
                    instance.note(fill.done)
                return changed

            if kind == "schedule_resync":
                # First the phase structure: a token declaring more phases than
                # this mode runs is one WanGP refuses outright, and on a staged
                # model (LTX-2, MiniMax H3) a stage-1 schedule entering Two
                # Phases gets a stage 2 of its own. The timelines are then
                # re-derived from what it became before they move.
                scheduled = up.has_step_schedule(stack)
                entering = up.entering_two_phases(stack, phases)
                fitted = up.fit_phase_structure(stack, phases, instance.hidden_phases)
                if fitted:
                    up.sync_schedules(stack, phases, instance.schedules, context)
                    # Entering Two Phases, stage 2 carries on from where stage
                    # 1 ends -- what Fill from stage 1 draws.
                    up.fill_stages_from_stage_1(stack, entering, *args)
                changed = up.refit_schedules(
                    stack, phases, instance.schedules, instance.phase_memory, context
                )
                if changed:
                    instance.note(_follow_note(context))
                elif fitted:
                    instance.note(_fit_note(phases, scheduled, context, bool(entering)))
                return changed or fitted

            if kind == "schedule_normalize":
                changed = up.schedule_normalize(stack, lora_id, phase, action.get("slots"), *args)
                if changed:
                    instance.note("Schedule re-gridded; the native multiplier was rewritten.")
                return changed
        except sch.ScheduleError as error:
            # A refusal is a normal outcome (a full timeline, a preserved
            # token), so it is reported in the status bar, not raised.
            instance.note(str(error), True)
            return False

        return False

    def _set_all_enabled(self, instance, stack, on: bool, files: StackFiles | None = None) -> bool:
        """Every user LoRA on, or every one off -- each keeping its multiplier
        and its place.  WanGP-managed LoRAs are not the user's to switch.

        One its mode left nothing to apply comes back as Normal: switched on,
        it has to apply something."""
        needless = self._needless(stack, files) if files is not None else set()
        before = {lora_id for lora_id, entry_on, _ in stack.user_entries() if entry_on}
        reset = 0
        if on and files is not None:
            for lora_id in sorted(stack.skipped()):
                group = sm.group_of(stack, lora_id)
                track = next((key for key, value in group.bakes.items() if value == lora_id), "") if group else ""
                for member in (group.track_members(track) if track else [lora_id]):
                    if files.empty(member) and self._rename_mode(instance, stack, files, member, sm.NORMAL):
                        reset += 1
            self._rebake_changed(stack, files)
        stack.set_all_enabled(on)
        if on and files is not None:
            # A half its LoRA has nothing on stays off: it applies nothing.
            sm.settle(stack, files.empty)
        after = {lora_id for lora_id, entry_on, _ in stack.user_entries() if entry_on}
        moved = (after ^ before) - needless
        if files is not None:
            moved = {files.source(lora_id)[0] for lora_id in moved}
        changed = len(moved)
        if not changed:
            instance.note("Every LoRA is already on." if on else "No LoRAs are on.")
            return False
        note = f"Switched {changed} LoRA(s) {'on' if on else 'off'}."
        if reset:
            note += f" {reset} had nothing to apply in their mode, so they are back to normal."
        instance.note(note)
        return True

    # -------------------------------------------- modes, groups and bakes

    def _migrate_unit(self, instance: InstanceState, old: list[str], new: list[str]) -> None:
        """A LoRA now selected as other entries -- its halves, or one entry
        again: each new entry takes what the panel remembered for the old one
        on its side, or for the old one first."""
        old = [normalize_id(value) for value in old]
        new = [normalize_id(value) for value in new]
        if old == new:
            return
        by_track = {sm.entry_track(value): value for value in reversed(old)}
        sources = {value: by_track.get(sm.entry_track(value), old[0]) if old else "" for value in new}
        for memory in (instance.phase_memory, instance.hidden_phases):
            taken = {value: copy.deepcopy(memory[source]) for value, source in sources.items() if source in memory}
            for value in old:
                memory.pop(value, None)
            memory.update(taken)
        for kept in (instance.schedules, instance.parked_schedules):
            moved = {}
            for value, source in sources.items():
                for key in [key for key in kept if key[0] == source]:
                    # Each half edits a timeline of its own.
                    moved[(value, key[1])] = copy.deepcopy(kept[key])
            for key in [key for key in kept if key[0] in old]:
                del kept[key]
            kept.update(moved)

    def _rename_mode(self, instance, stack, files: StackFiles, lora_id: str, mode: str, letter: str = "") -> str:
        lora_id = normalize_id(lora_id)
        named = sm.groups(stack).get(letter) if letter else None
        group = named if named is not None and lora_id in named.members else sm.member_group(stack, lora_id)
        if group is not None:
            source = files.source(lora_id)[0]
            old = [member for member in group.members if files.source(member)[0] == source]
        else:
            old = sm.unit_of(stack, lora_id, files.known)
        new = sm.set_mode_entries(stack, lora_id, mode, files.known, group.letter if group is not None else "")
        if new:
            self._migrate_unit(instance, old, new)
        return new[0] if new else ""

    @staticmethod
    def _rebake_changed(stack, files: StackFiles) -> None:
        """A baked group whose members now bring something else points at the
        bakes of what they bring now -- built by the next payload, or already
        on disk if it was baked that way before.  A side that gained its
        second member is baked; one left with one member is not."""
        for group in sm.groups(stack).values():
            if group.baked:
                wanted = files.bake_ids(group, dv.parse(group.bake).size)
                if wanted != group.bakes:
                    sm.set_bakes(stack, group.letter, wanted)

    @staticmethod
    def _needless(stack, files: StackFiles) -> set[str]:
        """Halves that are off because their LoRA has nothing on that side --
        the sound half of a picture-only LoRA in a group with separate
        strengths.  Nothing switches them on: they would apply nothing."""
        found: set[str] = set()
        for group in sm.groups(stack).values():
            if not group.separate:
                continue
            by_source: dict[str, list[str]] = {}
            for member in group.members:
                by_source.setdefault(files.source(member)[0], []).append(member)
            for entries in by_source.values():
                if len(entries) == 2:
                    found.update(entry for entry in entries if files.empty(entry))
        return found

    @staticmethod
    def _text_mode(entry: ProfileEntry, entries: list[ProfileEntry]) -> str:
        """How stack text tags an entry: a LoRA with separate strengths is a
        ``picture`` line and a ``sound`` line."""
        if entry.mode == sm.VISUAL and any(
            other.id == entry.id and other.mode == sm.SOUND_HALF for other in entries
        ):
            return "picture"
        return entry.mode

    def _enable(self, instance, stack, files: StackFiles, lora_id: str, on: bool, letter: str = "") -> bool:
        lora_id = normalize_id(lora_id)
        if not letter and sm.partner(stack, lora_id, files.known):
            # Two halves, one LoRA: on and off together.
            changed = False
            for entry in sm.unit_of(stack, lora_id, files.known):
                changed = stack.set_enabled(entry, on) or changed
            return changed
        if letter:
            group = sm.groups(stack).get(letter)
            if group is None:
                return False
            if on and all(files.empty(member) for member in group.members):
                for member in list(group.members):
                    self._rename_mode(instance, stack, files, member, sm.NORMAL)
                self._rebake_changed(stack, files)
                instance.note(f"Group {letter} is on again and back to normal, since its mode left it nothing to apply.")
            changed = sm.set_group_enabled(stack, letter, on)
            sm.settle(stack, files.empty)
            return changed
        if on and files.empty(lora_id):
            source, mode = files.source(lora_id)
            new_id = self._rename_mode(instance, stack, files, lora_id, sm.NORMAL)
            if new_id:
                lora_id = new_id
                instance.note(f"{display_name(source)} is on again and back to normal, since {mode} only left it nothing to apply.")
        return stack.set_enabled(lora_id, on)

    def _remove(self, instance, stack, files: StackFiles, lora_id: str) -> bool:
        lora_id = normalize_id(lora_id)
        group = sm.group_of(stack, lora_id)
        if group is not None:
            if lora_id in group.files:
                return sm.remove_group(stack, group.letter)
            source = files.source(lora_id)[0]
            mine = [member for member in group.members if files.source(member)[0] == source]
            sm.leave_group(stack, group.letter, lora_id, files.known)
            self._rebake_changed(stack, files)
            # Out of the group it may have become its audio-only copy.
            gone = set(mine) | {dv.split_id(source, sm.AUDIO)}
            changed = False
            for value in gone:
                changed = stack.remove(value) or changed
            return changed
        changed = False
        for entry in sm.unit_of(stack, lora_id, files.known):
            changed = stack.remove(entry) or changed
        return changed

    def _mode_action(self, instance, action, stack, files: StackFiles) -> bool:
        kind = action["type"]
        letter = str(action.get("group", "") or "").upper()
        name = lambda lora_id: display_name(files.source(lora_id)[0])  # noqa: E731

        if kind in ("set_mode", "set_mode_all"):
            mode = str(action.get("mode", ""))
            if mode not in (sm.SINGLE_MODES if kind == "set_mode" else sm.MODES):
                return False
            if not files.sided:
                instance.note("Visual only and audio only are for LTX-2 models, whose LoRAs change picture and sound separately.", True)
                return False
            if files.store is None:
                instance.note("This model has no LoRA folder to build copies in.", True)
                return False
            if kind == "set_mode":
                targets = [normalize_id(action.get("id"))]
                if mode == sm.SEPARATE and not files.has_both(targets[0]):
                    instance.note(f"{name(targets[0])} changes only one of picture and sound, "
                                  "so there is no second strength to give it.", True)
                    return False
            else:
                targets = self._mode_targets(stack, action.get("ids"), files)
            # A group's row names its group: a member baked into its file
            # shares its id with any copy of it beside the file.
            member_of = letter if kind == "set_mode" else ""
            renamed = [new_id for new_id in (self._rename_mode(instance, stack, files, lora_id, mode, member_of)
                                             for lora_id in targets) if new_id]
            if not renamed:
                instance.note("Nothing to change." if kind == "set_mode_all" else "")
                return False
            self._rebake_changed(stack, files)
            moved = sm.settle(stack, files.empty)
            instance.note(self._mode_note(files, renamed, mode, moved))
            return True

        if kind == "group_create":
            ids = [normalize_id(value) for value in (action.get("ids") or [])]
            made = sm.create_group(stack, ids, normalize_id(action.get("lead")), files.known)
            if not made:
                instance.note("Pick two or more LoRAs that are not in a group yet.", True)
                return False
            sm.sync_tokens(stack)
            sm.settle(stack, files.empty)
            group = sm.groups(stack)[made]
            names = list(dict.fromkeys(name(member) for member in group.members))
            shared = ("They share a picture strength and a sound strength now"
                      if group.separate else "They share one strength and schedule now")
            instance.note(f"Grouped {', '.join(names)} as Group {made}. {shared}; nothing was built.")
            return True

        if kind == "group_add":
            lora_id = normalize_id(action.get("id"))
            if not sm.add_to_group(stack, letter, lora_id, files.known):
                return False
            self._rebake_changed(stack, files)
            sm.sync_tokens(stack)
            sm.settle(stack, files.empty)
            instance.note(f"{name(lora_id)} joined Group {letter} and takes its strength and schedule.")
            return True

        if kind == "group_leave":
            lora_id = normalize_id(action.get("id"))
            if not sm.leave_group(stack, letter, lora_id, files.known):
                return False
            self._rebake_changed(stack, files)
            sm.settle(stack, files.empty)
            instance.note(f"{name(lora_id)} left Group {letter} and keeps its strength and schedule.")
            return True

        if kind == "ungroup":
            if not sm.ungroup(stack, letter, files.known):
                return False
            sm.settle(stack, files.empty)
            instance.note(f"Group {letter} is separate LoRAs again; each keeps the group's strength and schedule.")
            return True

        if kind == "file_mode":
            group = sm.groups(stack).get(letter)
            mode = str(action.get("mode", "") or "")
            track = str(action.get("track", "") or "")
            if group is None or not group.weighted or track not in group.bakes or mode not in sm.MODES:
                return False
            if not files.sided:
                instance.note("Visual only and audio only are for LTX-2 models, whose LoRAs change picture and sound separately.", True)
                return False
            if not sm.set_file_mode(stack, letter, track, mode):
                return False
            moved = sm.settle(stack, files.empty)
            phase = dv.phase_of(track)
            which = f"Shrunk {letter}'s phase {phase} file" if phase else f"Shrunk {letter}'s file"
            if mode == sm.NORMAL:
                instance.note(f"{which} applies as it is again.")
            else:
                instance.note(f"{which} applies {mode} only now: a copy of the built file keeping its "
                              f"{'picture' if mode == sm.VISUAL else 'sound'} side, made without baking anything again."
                              + (" It leaves nothing to apply, so it is switched off." if moved.get("off") else ""))
            return True

        if kind == "bake_plan":
            group = sm.groups(stack).get(letter)
            if group is None:
                instance.bake_report = {"group": letter, "error": "That group is gone."}
                return False
            report = files.bake_options(stack, letter)
            report["group"] = letter
            if not report.get("error"):
                for track, key, members in files.measures(group):
                    self._measure(key, members, files.sided, f"Group {letter}")
            instance.bake_report = report
            return False

        if kind == "bake":
            group = sm.groups(stack).get(letter)
            if group is None or files.store is None:
                return False
            recognised = files.recognised(group)
            if recognised:
                instance.note(recognised, True)
                return False
            size = self._bake_size(action)
            if not size:
                instance.note("Choose how much to compress it.", True)
                return False
            wanted = files.bake_ids(group, size)
            if not wanted:
                instance.note(f"No side of Group {letter} has two LoRAs to bake together.", True)
                return False
            changed = sm.set_bakes(stack, letter, wanted)
            if changed:
                what = "the baked file" if len(wanted) == 1 else "the baked files"
                instance.note(f"Baking Group {letter} at {self._size_words(size)}. Until it is built, WanGP "
                              f"reports {what} as missing if you generate.")
            return changed

        if kind == "unbake":
            group = sm.groups(stack).get(letter)
            if group is not None and group.weighted:
                return self._shrink_action(instance, {"type": "unshrink", "group": letter}, stack, files)
            if not sm.unbake(stack, letter):
                return False
            sm.settle(stack, files.empty)
            instance.note(f"Group {letter} is unbaked; WanGP loads its LoRAs separately again. "
                          "The baked file stays under Built files until you delete it.")
            return True

        if kind == "group_separate":
            return self._group_separate(instance, stack, files, letter, bool(action.get("value")))
        return False

    def _shrink_action(self, instance, action, stack, files: StackFiles, phases=None) -> bool:
        """Plan a shrink, carry it out, or undo one group of it."""
        kind = action["type"]
        if kind == "unshrink":
            letter = str(action.get("group", "") or "").upper()
            group = sm.groups(stack).get(letter)
            if group is None or not group.weighted:
                return False
            count = len({files.source(member)[0] for member in group.members})
            moded = sm.file_modes(group)
            if not sm.unshrink(stack, letter):
                return False
            sm.settle(stack, files.empty)
            doubles = sum(1 for double in stack.doubles if dv.stem_of(double.id) in
                          {dv.stem_of(member) for member in group.members})
            instance.note(f"Unshrunk: WanGP loads those {count} LoRAs separately again, each at the strength "
                          "it had. The shrunk file stays under Built files until you delete it."
                          + (" Its files' visual/audio-only choices were the files' own: each LoRA is back in "
                             "the mode it was shrunk in." if moded else "")
                          + (f" {doubles} LoRA{'s' if doubles != 1 else ''} you had added beside it "
                             f"{'are doubles' if doubles != 1 else 'is a double'} now, kept off."
                             if doubles else ""))
            return True
        if files.store is None:
            instance.note("This model has no LoRA folder to build the shrunk files in.", True)
            instance.shrink_report = {"error": "This model has no LoRA folder to build the shrunk files in."}
            return False
        shrunk = [group.letter for group in sm.groups(stack).values() if group.weighted]
        if shrunk:
            message = (f"The stack is already shrunk ({', '.join('Shrunk ' + letter for letter in shrunk)}): "
                       "unshrink it before shrinking again.")
            if kind == "shrink_plan":
                instance.shrink_report = {"error": message}
            else:
                instance.note(message, True)
            return False
        size = self._bake_size(action)
        result = sk.plan(stack, files, phases.capacity if phases is not None else 1, size)
        if kind == "shrink_plan":
            for index, bundle in enumerate(result.bundles):
                for _, key, members in bundle.measures:
                    self._measure(key, members, files.sided, f"shrink file {index + 1}")
            instance.shrink_report = dict(result.to_dict(), size=size)
            return False
        if not result.bundles:
            instance.note("Nothing to shrink: no two LoRAs run at one strength, or share a schedule.", True)
            return False
        made = sk.apply(stack, result, files)
        if not made:
            return False
        sm.settle(stack, files.empty)
        loras = sum(bundle.loras for bundle in result.bundles)
        count = sum(len(values) for values in made.values())
        files_word = "file" if count == 1 else "files"
        per_phase = " (a file per phase where their phases differ)" if any(b.phased for b in result.bundles) else ""
        instance.note(f"Shrinking {loras} LoRAs into {count} {files_word}{per_phase} at {self._size_words(size)}. Until "
                      f"{'it is' if count == 1 else 'they are'} built, WanGP reports "
                      f"{'it' if count == 1 else 'them'} as missing if you generate.")
        return True

    def _group_separate(self, instance, stack, files: StackFiles, letter: str, separate: bool) -> bool:
        """Give a group a picture strength and a sound strength, or one again.
        A baked group is baked again the new way, at the size it had."""
        group = sm.groups(stack).get(letter)
        if group is None or group.separate == separate:
            return False
        if not files.sided:
            instance.note("Separate picture and sound strengths are for LTX-2 models.", True)
            return False
        if separate:
            brings = [files.brings(member) for member in group.members]
            if not (any(picture for picture, _ in brings) and any(sound for _, sound in brings)):
                instance.note(f"Group {letter} changes only one of picture and sound, "
                              "so there is no second strength to give it.", True)
                return False
        size = dv.parse(group.bake).size if group.baked else ""
        before: dict[str, list[str]] = {}
        for member in group.members:
            before.setdefault(files.source(member)[0], []).append(member)
        if size:
            sm.unbake(stack, letter)
        if not sm.set_separate(stack, letter, separate, files.known):
            if size:
                sm.set_bakes(stack, letter, files.bake_ids(sm.groups(stack)[letter], size))
            return False
        after: dict[str, list[str]] = {}
        for member in sm.groups(stack)[letter].members:
            after.setdefault(files.source(member)[0], []).append(member)
        for source, old in before.items():
            self._migrate_unit(instance, old, after.get(source, []))
        if size:
            sm.set_bakes(stack, letter, files.bake_ids(sm.groups(stack)[letter], size))
        sm.sync_tokens(stack)
        sm.settle(stack, files.empty)
        if separate:
            instance.note(f"Group {letter} has a picture strength and a sound strength now, "
                          "both at its strength until you change one.")
        else:
            instance.note(f"Group {letter} has one strength again: the picture's.")
        return True

    @staticmethod
    def _mode_targets(stack, ids, files: StackFiles | None = None) -> list[str]:
        """The LoRAs a bulk change reaches: those named -- a group's row names
        every member -- or, with none named, every user LoRA.  One entry per
        LoRA, though a LoRA with separate strengths is two."""
        targets = LoraBrowserPlugin._mode_targets_all(stack, ids)
        if files is None:
            return targets
        kept, seen = [], set()
        for lora_id in targets:
            source = files.source(lora_id)[0]
            if source not in seen:
                seen.add(source)
                kept.append(lora_id)
        return kept

    @staticmethod
    def _mode_targets_all(stack, ids) -> list[str]:
        found = sm.groups(stack)
        if ids:
            wanted, targets = [normalize_id(value) for value in ids], []
            for lora_id in wanted:
                group = next((g for g in found.values() if g.holds(lora_id)), None)
                for member in (group.members if group else [lora_id]):
                    if member not in targets:
                        targets.append(member)
            return targets
        targets = []
        for lora_id, _, _ in stack.user_entries():
            group = next((g for g in found.values() if lora_id in g.files), None)
            if group is None:
                targets.append(lora_id)
                continue
            track = next(key for key, value in group.bakes.items() if value == lora_id)
            targets.extend(group.track_members(track))
        return targets

    @staticmethod
    def _mode_note(files: StackFiles, renamed: list[str], mode: str, moved: dict) -> str:
        names = [display_name(files.source(lora_id)[0]) for lora_id in renamed]
        label = "normal" if mode == sm.NORMAL else f"{mode} only"
        if mode == sm.SEPARATE:
            message = (f"{names[0]} has a picture strength and a sound strength now, "
                       "both where its strength was until you change one.")
            waiting = [lora_id for lora_id in renamed if files.state(lora_id)["state"] in ("pending", "queued", "building")]
            if waiting:
                message += " Building its sound half." if len(waiting) == 1 else " Building its two halves."
            return message
        if len(renamed) == 1:
            if renamed[0] in moved["off"]:
                other = "picture" if mode == sm.AUDIO else "sound"
                back = "Visual" if mode == sm.AUDIO else "Audio"
                return f"{names[0]} only changes the {other}, so {label} switches it off. Normal or {back} only switches it back on."
            message = f"{names[0]} is back to normal." if mode == sm.NORMAL else f"{names[0]}: {label}."
        else:
            message = f"{len(renamed)} LoRAs set to {label}."
            if moved["off"]:
                other = "picture" if mode == sm.AUDIO else "sound"
                message += f" Switched off {len(moved['off'])} that only change the {other}."
        if moved["on"]:
            message += f" Switched {len(moved['on'])} back on."
        waiting = [
            lora_id for lora_id in renamed
            if not files.empty(lora_id) and files.state(lora_id)["state"] in ("pending", "queued", "building")
        ]
        if waiting:
            message += f" Building {len(waiting)} {'copy' if len(waiting) == 1 else 'copies'}."
        return message

    # ----------------------------------------------------- pasted stacks

    @staticmethod
    def _civitai_names(catalogue: dict) -> dict[str, str]:
        return {
            lora_id: str(getattr(record, "civitai_name", "") or "")
            for lora_id, record in (catalogue or {}).items()
        }

    def _paste_stack(self, instance, action, stack, inventory, phases, context) -> bool:
        """Load a stack pasted as text -- ``name: x<multiplier>`` per line.

        It replaces the user's side of the stack, switched-off LoRAs included,
        the way recalling a profile does; WanGP-managed LoRAs stay.  A line
        loads when its name is a LoRA this model offers and its multiplier is
        one WanGP can read.  Every other line is reported, and when no line
        can load nothing changes.

        What loaded is then settled the way a preset arriving in this phase
        mode would be (see ``schedule_resync``), so WanGP is never handed a
        token the mode refuses, not even until the next round trip.
        """
        report = {"seq": action.get("seq"), "ok": False, "loaded": 0, "lines": 0,
                  "problems": [], "notes": []}
        instance.paste_report = report
        lines = stack_text.parse(action.get("text", ""))
        report["lines"] = len(lines)
        if not lines:
            instance.note("Nothing to load - paste one LoRA per line, as name: x multiplier.", True)
            return False

        names = stack_text.NameIndex(
            inventory, self._civitai_names(self._catalogue_index(instance, inventory))
        )
        managed = {lora_id for position, lora_id in enumerate(stack.ids) if stack.is_system(position)}
        files = self._stack_files(instance, inventory)
        entries, problems, first_line, owners = [], [], {}, []
        groups: dict[str, list[str]] = {}
        #: What each LoRA of a shrunk group brings to its file.
        weights: dict[str, dict[str, float]] = {}
        #: The multiplier each side of a group was first given, and where.
        group_token: dict[tuple[str, str], tuple[str, int]] = {}
        bakes: dict[str, int] = {}
        ignored_modes = 0
        for line in lines:
            lora_id, candidates = names.resolve(line.name)
            token = line.token or up.codec.default_token(phases.capacity)
            if candidates:
                reason = (f"'{line.name}' matches {len(candidates)} LoRAs ("
                          + ", ".join(candidates[:3]) + ") - name one by its file or folder path")
            elif not lora_id:
                reason = f"no LoRA named '{line.name}' for this model"
            # A LoRA with separate strengths is two lines: its picture's and its sound's.
            half = sm.SOUND if line.mode == sm.SOUND_HALF else "main"
            side = sm.SOUND if line.mode in (sm.SOUND_HALF, sm.AUDIO) else sm.PICTURE
            # Inside a baked group's file, and beside it, are two places.
            seat = (lora_id, half) if not (line.group and line.baked) else (lora_id, half, "inside")
            if lora_id and not candidates:
                if lora_id in managed:
                    reason = f"{names.label(lora_id)} is managed by WanGP"
                elif seat in first_line:
                    reason = f"{names.label(lora_id)} is already on line {first_line[seat]}"
                elif half == sm.SOUND and not files.sided:
                    reason = "a separate sound strength is for LTX-2 models, whose LoRAs have a sound side"
                else:
                    reason = stack_text.token_problem(token) or self._paste_phase_problem(token, phases)
            if not reason and line.group:
                # Each side of a group moves as one: its lines share a multiplier.
                key = (line.group, side if any(other.group == line.group and other.mode == sm.SOUND_HALF
                                               for other in lines) else sm.ALL)
                if key in group_token and group_token[key][0] != token:
                    what = {sm.PICTURE: "its picture lines", sm.SOUND: "its sound lines"}.get(key[1], "its lines")
                    reason = (f"group {line.group} moves as one, so {what} share one multiplier; "
                              f"line {group_token[key][1]} gives x{group_token[key][0]}")
            if reason:
                problems.append(stack_text.LineProblem(line.number, line.text, reason))
                continue
            first_line[seat] = line.number
            native = lora_id
            mode = sm.VISUAL if line.mode == "picture" else line.mode
            if mode in (sm.VISUAL, sm.AUDIO, sm.SOUND_HALF):
                if files.sided:
                    native = dv.split_id(lora_id, mode)
                else:
                    ignored_modes += 1
            if line.group:
                group_token.setdefault(key, (token, line.number))
                groups.setdefault(line.group, []).append(native)
                if line.weight is not None:
                    weights.setdefault(line.group, {})[native] = list(line.weight)
                if line.baked:
                    bakes.setdefault(line.group, dv.bake_spec(line.baked, line.files))
            entries.append((native, True, token))
            owners.append(line.group or "")

        report["problems"] = [problem.to_dict() for problem in problems]
        if not entries:
            instance.note(
                f"Nothing loaded - line {problems[0].number}: {problems[0].reason}." if len(problems) == 1
                else f"Nothing loaded - none of the {len(problems)} lines names a LoRA this model can load.",
                True,
            )
            return False

        # The picture side of a LoRA that also has a sound line is its visual
        # half -- unless that LoRA is audio only, which a sound line contradicts.
        halves = {sm.source_of(native, files.known)[0] for native, _, _ in entries
                  if sm.source_of(native, files.known)[1] == sm.SOUND_HALF}
        audio_only = {sm.source_of(native, files.known)[0] for native, _, _ in entries
                      if sm.source_of(native, files.known)[1] == sm.AUDIO}
        for source in sorted(halves & audio_only):
            number = first_line.get((source, sm.SOUND), 0)
            text = next((line.text for line in lines if line.number == number), "")
            problems.append(stack_text.LineProblem(
                number, text, f"{names.label(source)} is audio only on line {first_line.get((source, 'main'), 0)}, "
                              "so it has no separate sound strength"))
            keep = [index for index, entry in enumerate(entries) if entry[0] != dv.split_id(source, sm.SOUND_HALF)]
            entries, owners = [entries[index] for index in keep], [owners[index] for index in keep]
            for letter in groups:
                groups[letter] = [value for value in groups[letter] if value != dv.split_id(source, sm.SOUND_HALF)]
        report["problems"] = [problem.to_dict() for problem in sorted(problems, key=lambda problem: problem.number)]
        halves -= audio_only
        entries = [
            (dv.split_id(native, sm.VISUAL) if native in halves else native, on, token)
            for native, on, token in entries
        ]
        for letter, members in groups.items():
            groups[letter] = [dv.split_id(value, sm.VISUAL) if value in halves else value for value in members]

        before = self._stack_snapshot(stack)
        for lora_id, _, _ in entries:
            # The text is the truth for these now: nothing remembered about how
            # they were set before -- a phase a narrower mode hid, a timeline
            # -- may carry over into what was pasted.
            instance.phase_memory.pop(lora_id, None)
            instance.hidden_phases.pop(lora_id, None)
            for key in [key for key in instance.schedules if key[0] == lora_id]:
                del instance.schedules[key]
        # A LoRA both inside a baked group's file and beside it: the copy
        # beside it waits for the file to take the group's place.
        inside = {value for letter in bakes for value in groups.get(letter, [])}
        beside: dict[str, tuple[str, bool, str]] = {}
        placed = []
        for index, ((native, on, token), owner) in enumerate(zip(entries, owners)):
            if owner not in bakes and native in inside:
                mark = f"\x00beside:{index}"
                beside[mark] = (native, on, token)
                placed.append((mark, on, token))
            else:
                placed.append((native, on, token))
        stack.set_user_entries(placed, set())
        stack.groups = {letter: members for letter, members in groups.items() if len(members) >= 2}
        stack.weights = {}
        sm.repair(stack, files.known)
        # A shrunk group's weights, once the groups have their shapes; one
        # that comes without a baked file is its LoRAs at what they brought.
        stack.weights = {letter: {member: found[member] for member in stack.groups[letter] if member in found}
                         for letter, found in weights.items() if letter in stack.groups}
        for letter, spec in bakes.items():
            size, modes = dv.parse_bake_spec(spec)
            group = sm.groups(stack).get(letter)
            if group is not None and size:
                sm.set_bakes(stack, letter, files.bake_ids(group, size))
                for track, mode in modes.items():
                    sm.set_file_mode(stack, letter, track, mode)
        self._place_beside(stack, beside)
        for letter in list(stack.weights):
            group = sm.groups(stack).get(letter)
            if group is not None and not group.baked:
                sm.unshrink(stack, letter)
        sm.settle(stack, files.empty)

        unrun = sum(1 for _, _, token in entries if stack_text.phase_count(token) > phases.effective)
        pasted = {lora_id for lora_id, _, _ in entries}
        entering = up.entering_two_phases(stack, phases)
        up.fit_phase_structure(stack, phases, instance.hidden_phases)
        up.sync_schedules(stack, phases, instance.schedules, context)
        up.fill_stages_from_stage_1(
            stack, entering, phases, instance.phase_memory, instance.schedules, context
        )
        up.refit_schedules(stack, phases, instance.schedules, instance.phase_memory, context)

        notes = []
        if unrun:
            notes.append(self._unrun_note(unrun, phases))
        if ignored_modes:
            notes.append(
                f"{ignored_modes} line{'s' if ignored_modes != 1 else ''} asked for visual or audio only, "
                "which only LTX-2 models have; loaded as normal."
            )
        lonely = [letter for letter, members in groups.items() if len(members) < 2]
        if lonely:
            notes.append(f"Group {', '.join(lonely)} has one LoRA, so it is not a group.")
        carried = sum(1 for lora_id in entering if lora_id in pasted)
        if carried:
            notes.append(
                f"{carried} line{'s' if carried != 1 else ''} gave stage 1 only; "
                "stage 2 carries on from where stage 1 ends."
            )

        loaded = len(entries)
        if problems:
            skipped = "; ".join(f"line {problem.number}: {problem.reason}" for problem in problems[:2])
            more = f" (+{len(problems) - 2} more)" if len(problems) > 2 else ""
            message = f"Loaded {loaded} of {len(lines)} LoRAs from text. Skipped {skipped}{more}."
        else:
            message = f"Loaded {loaded} LoRA{'s' if loaded != 1 else ''} from text."
        # A phase the text sets but the mode will not run is worth a warning
        # too: what renders is not everything that was pasted.
        instance.note(" ".join([message] + notes), bool(problems) or bool(unrun))
        report.update(ok=not problems, loaded=loaded, notes=notes)
        return self._stack_snapshot(stack) != before

    def _paste_schedule(self, instance, action, stack, phases, context) -> bool:
        """One LoRA's strength and schedule -- its multiplier, every phase and
        step -- onto others: a LoRA, a group (its lead, which the members
        follow), a shrunk file, or one side of a LoRA with two strengths.

        The token is checked as a pasted stack's are, and settled the same
        way, so this mode is never handed a token it refuses."""
        token = "".join(str(action.get("token") or "").split())
        problem = (stack_text.token_problem(token) or self._paste_phase_problem(token, phases)) if token \
            else "there is nothing copied"
        if problem:
            instance.note(f"Nothing pasted: {problem}.", True)
            return False
        managed = {lora_id for position, lora_id in enumerate(stack.ids) if stack.is_system(position)}
        targets = []
        for value in action.get("ids") or []:
            lora_id = normalize_id(value)
            if lora_id and lora_id not in managed and stack.has_entry(lora_id) and lora_id not in targets:
                targets.append(lora_id)
        if not targets:
            instance.note("Nothing pasted: pick a LoRA of yours to paste onto.", True)
            return False
        # A shrunk group's phase file takes its own phase of what is pasted
        # and stays 0 in the others: it never runs in another phase.
        pinned = {
            value: dv.phase_of(track)
            for group in sm.groups(stack).values() if group.weighted
            for track, value in group.bakes.items() if dv.phase_of(track)
        }
        moved = 0
        for lora_id in targets:
            wanted = mc.pin_token(token, pinned[lora_id], phases.capacity) if lora_id in pinned else token
            position = stack.index_of(lora_id)
            entry = stack.disabled_entry(lora_id) if position < 0 else None
            current = stack.tokens[position] if position >= 0 else (entry.token if entry else "")
            if current == wanted:
                continue
            if position >= 0:
                stack.tokens[position] = wanted
            elif entry is not None:
                entry.token = wanted
            # The pasted multiplier is the truth for it now: nothing
            # remembered about how it was set before may fill it in.
            instance.phase_memory.pop(lora_id, None)
            instance.hidden_phases.pop(lora_id, None)
            for key in [key for key in instance.schedules if key[0] == lora_id]:
                del instance.schedules[key]
            moved += 1
        source = str(action.get("from") or "").strip()
        if not moved:
            # A phase file already holding its phase of it has all it takes.
            held = {mc.pin_token(token, pinned[lora_id], phases.capacity) if lora_id in pinned else token
                    for lora_id in targets}
            instance.note("Nothing to paste: " + ("it already has" if len(targets) == 1 else "they already have")
                          + (f" x{held.pop()}." if len(held) == 1 else " it."))
            return False
        entering = up.entering_two_phases(stack, phases)
        up.fit_phase_structure(stack, phases, instance.hidden_phases)
        up.sync_schedules(stack, phases, instance.schedules, context)
        up.fill_stages_from_stage_1(stack, entering, phases, instance.phase_memory, instance.schedules, context)
        up.refit_schedules(stack, phases, instance.schedules, instance.phase_memory, context)
        what = "1 LoRA" if moved == 1 else f"{moved} LoRAs"
        instance.note(f"Pasted x{token}" + (f" from {source[:80]}" if source else "") + f" onto {what}."
                      + (" A phase's file keeps its own phase of it only, and stays 0 in the others."
                         if any(lora_id in pinned for lora_id in targets) else ""))
        return True

    @staticmethod
    def _paste_phase_problem(token: str, phases: up.PhaseConfig) -> str:
        """A pasted token naming more phases than WanGP accepts here.

        Plain lists are cut to fit with the rest of the stack, as a preset's
        are; branch syntax never is (``fit_phase_structure``), so a branch
        token naming too many phases could only be refused by WanGP.
        """
        count = stack_text.phase_count(token)
        if ":" in token and count > phases.capacity:
            return f"names {count} phases; this model takes {phases.capacity} here"
        return ""

    @staticmethod
    def _unrun_note(count: int, phases: up.PhaseConfig) -> str:
        lines = f"{count} line{'s' if count != 1 else ''}"
        if phases.effective <= 1:
            # On LTX-2 a stage 2 One Phase cut does not come back as it was
            # pasted, so say how to load it as written.
            advice = " - switch to Two Phases and paste again to use it" if phases.staged else ""
            return f"One Phase runs phase 1 only: phase 2 from {lines} is not applied{advice}."
        return f"This mode runs {phases.effective} phases: later phases from {lines} are not applied."

    @staticmethod
    def _stack_snapshot(stack: up.Stack) -> tuple:
        return (
            tuple(stack.ids), tuple(stack.tokens), stack.separator_index,
            tuple((entry.id, entry.token, entry.at, entry.skip) for entry in stack.disabled),
            tuple(sorted((letter, tuple(members)) for letter, members in stack.groups.items())),
        )

    # ---------------------------------------------------------- profiles

    def _profile_action(self, instance, action, stack, inventory, phases, model_type) -> bool:
        if not self._profiles:
            return False
        kind = action["type"]
        name = str(action.get("name", "") or "")

        try:
            if kind in ("profile_save", "profile_update"):
                entries, bakes = self._profile_entries(stack, self._stack_files(instance, inventory))
                if not entries:
                    instance.note("Select at least one LoRA before saving a profile.", True)
                    return False
                saved = self._profiles.save(
                    name, model_type, entries, overwrite=(kind == "profile_update"), bakes=bakes
                )
                extras = []
                modes = sum(1 for entry in entries if entry.mode != "normal")
                if modes:
                    extras.append(f"{modes} visual or audio only")
                letters = {entry.group for entry in entries if entry.group}
                if letters:
                    extras.append(f"{len(letters)} group{'s' if len(letters) != 1 else ''}")
                if bakes:
                    extras.append(f"{len(bakes)} baked")
                instance.note(f"Profile '{saved.name}' saved" + (f" ({', '.join(extras)})." if extras else "."))
                return False

            if kind == "profile_rename":
                renamed = self._profiles.rename(name, str(action.get("new_name", "") or ""))
                if self._metadata and self._metadata.default_profile(model_type) == name:
                    self._metadata.set_default_profile(model_type, renamed.name)
                instance.note(f"Profile renamed to '{renamed.name}'.")
                return False

            if kind == "profile_delete":
                self._profiles.delete(name)
                if self._metadata and self._metadata.default_profile(model_type) == name:
                    self._metadata.set_default_profile(model_type, "")
                instance.note(f"Profile '{name}' deleted.")
                return False

            if kind == "profile_default":
                # Toggle: choosing the current default clears it.
                if self._metadata:
                    current = self._metadata.default_profile(model_type)
                    if not name or current == name:
                        self._metadata.set_default_profile(model_type, "")
                        instance.note("Default profile cleared.")
                    elif self._profiles.get(name) is None:
                        instance.note(f"Profile '{name}' not found.", True)
                    else:
                        self._metadata.set_default_profile(model_type, name)
                        instance.note(
                            f"'{name}' is now the default for this model; "
                            "it is applied when you switch to it with no LoRAs selected."
                        )
                return False

            if kind == "profile_recall":
                return self._recall_profile(instance, name, stack, inventory)
        except ProfileError as error:
            instance.note(str(error), True)
        return False

    def _recall_profile(self, instance, name, stack, inventory) -> bool:
        profile = self._profiles.get(name)
        if profile is None:
            instance.note(f"Profile '{name}' not found.", True)
            return False
        if not profile.loras:
            instance.note(f"Profile '{name}' has no LoRAs to apply.", True)
            return False

        # The model a profile was saved under is provenance, not a gate: model
        # families that share a LoRA folder (every LTX 2 variant, say) see each
        # other's LoRAs, so availability is the only thing that can block a
        # recall.
        applied, missing = [], []
        for entry in profile.loras:
            if inventory.get(entry.id) is None:
                missing.append(entry.id)
                continue
            applied.append(entry)

        if not applied:
            instance.note(
                f"Profile '{name}' was not applied - none of its "
                f"{len(missing)} LoRA(s) are available to this model.", True
            )
            return False

        # WanGP-managed LoRAs (left of the accelerator bar) are preserved; a
        # profile only ever replaces the user side of the stack, switched-off
        # LoRAs included -- with their modes, groups and bakes, any copy or
        # bake this folder lacks being built by the next payload.
        files = self._stack_files(instance, inventory)
        present = {entry.group for entry in applied if entry.group}
        bakes = {letter: size for letter, size in profile.bakes.items() if letter in present}
        self._apply_entries(stack, files, applied, bakes)

        if missing:
            instance.note(
                f"Recalled '{name}' - {len(missing)} LoRA(s) not found locally: "
                + ", ".join(value.rsplit("/", 1)[-1] for value in missing[:3]),
                True,
            )
        else:
            instance.note(f"Profile '{name}' recalled.")
        return True

    # -------------------------------------------------------- thumbnails

    def _serve_media(self, instance: InstanceState, request_json, state_value) -> str:
        """One bridge for every on-demand asset the browser asks for.

        Kinds: ``thumbs`` (grid tiles), ``inspect`` (catalogue for one LoRA),
        ``media`` (one catalogue image/video), ``video`` (a tile's preview
        video). Everything is addressed by stable LoRA id -- the frontend never
        supplies a filesystem path.

        Every reply echoes the request's ``seq``. The browser only hears a
        reply through the result textbox's change event, and Gradio raises none
        when the new text equals the old -- two preview-less thumbnail batches,
        or reopening a LoRA with no media, would otherwise leave the request
        unanswered until its timeout, with everything queued behind it.
        """
        try:
            request = json.loads(request_json or "{}")
        except (TypeError, ValueError):
            request = None
        if not isinstance(request, dict):
            return json.dumps({"kind": "none"})

        kind = str(request.get("kind", "thumbs"))
        try:
            if kind == "inspect":
                reply = self._serve_inspect(instance, request, state_value)
            elif kind == "fetch":
                reply = self._serve_fetch(instance, request, state_value)
            elif kind == "fetch_all":
                reply = self._serve_fetch_all(instance, request, state_value)
            elif kind == "media":
                reply = self._serve_catalogue_media(instance, request, state_value)
            elif kind == "video":
                reply = self._serve_preview_video(instance, request, state_value)
            elif kind == "builds":
                reply = {"kind": "builds", **self._builder.status()}
            elif kind == "built":
                reply = self._serve_built(instance, request, state_value)
            elif kind == "measure":
                reply = self._serve_measure(request)
            else:
                reply = self._serve_thumbnails(instance, request, state_value)
        except Exception as error:
            traceback.print_exc()
            reply = {"kind": kind, "error": str(error)}
        reply["seq"] = request.get("seq")
        return json.dumps(reply)

    def _request_files(self, instance: InstanceState, state_value) -> StackFiles:
        model_type = self._model_type(state_value)
        lora_dir = self._lora_dir(model_type)
        inventory = build_inventory(self._native_loras(state_value, []), lora_dir)
        instance.lora_dir = lora_dir
        instance.sided = up.is_ltx2(self._model_def(model_type))
        return self._stack_files(instance, inventory)

    def _profile_references(self, files: StackFiles) -> dict[str, list[str]]:
        """Built file id -> the profiles that use it."""
        used: dict[str, list[str]] = {}
        if not self._profiles:
            return used
        for name in self._profiles.names():
            profile = self._profiles.get(name)
            if profile is None:
                continue
            stack = up.Stack()
            self._apply_entries(stack, files, profile.loras, profile.bakes)
            for lora_id, _, _ in stack.user_entries():
                if dv.parse(lora_id) is not None:
                    used.setdefault(lora_id, []).append(name)
        return used

    def _serve_built(self, instance, request, state_value) -> dict:
        """The built files for this model's LoRA folder, what uses each, and
        deleting the ones nothing uses.

        The frontend says which built files its stack uses -- it is the one
        that knows the stack -- and the profiles are read here.
        """
        files = self._request_files(instance, state_value)
        store = files.store
        if store is None:
            return {"kind": "built", "files": [], "error": "This model has no LoRA folder."}
        in_stack = {normalize_id(value) for value in (request.get("in_use") or []) if dv.parse(value)}
        used = self._profile_references(files)
        listed = store.files() if (os.path.isdir(store.root) or os.path.isdir(store.link)) else []
        unused = [item["id"] for item in listed if item["id"] not in in_stack and item["id"] not in used]
        action = request.get("action")
        if action in ("delete_unused", "delete", "delete_all"):
            # Never this stack's: it would only be built again at once.
            if action == "delete_unused":
                targets = unused
            elif action == "delete_all":
                targets = [item["id"] for item in listed if item["id"] not in in_stack]
            else:
                wanted = {normalize_id(value) for value in (request.get("ids") or [])}
                targets = [item["id"] for item in listed if item["id"] in wanted and item["id"] not in in_stack]
            removed = store.delete(targets)
            instance.note(f"Deleted {removed} built file{'s' if removed != 1 else ''}. "
                          + ("Its recipe is kept" if removed == 1 else "Their recipes are kept")
                          + ": whatever names one again builds it again.")
            listed = store.files()
            unused = [item["id"] for item in listed if item["id"] not in in_stack and item["id"] not in used]
        rows = []
        for item in listed:
            users = (["this stack"] if item["id"] in in_stack else []) + used.get(item["id"], [])
            rows.append({
                "id": item["id"], "bytes": item.get("bytes", 0), "kind": item.get("kind", ""),
                "mode": item.get("mode", ""), "rank": item.get("rank", 0), "kept": item.get("kept"),
                "quality": getattr(dv.parse(item["id"]), "quality", 0),
                "exact": item.get("exact"), "label": item.get("label", ""), "linked": bool(item.get("linked")),
                "members": [member.get("name", "") for member in item.get("members", []) or []],
                "shrink": bool(item.get("shrink")),
                "used_by": users,
                "deletable": item["id"] not in in_stack,
            })
        # Recipes of files no longer on disk: built again whenever named.
        on_disk = {item["id"] for item in listed}
        kept = []
        for derived_id, recipe in sorted(store.recipes().items()):
            if derived_id in on_disk or not isinstance(recipe, dict):
                continue
            kept.append({
                "id": derived_id, "kind": recipe.get("kind", ""), "mode": recipe.get("mode", ""),
                "rank": recipe.get("rank", 0), "label": recipe.get("label", ""), "shrink": bool(recipe.get("shrink")),
                "quality": getattr(dv.parse(derived_id), "quality", 0),
                "members": [member.get("name", "") for member in recipe.get("members", []) or []
                            if isinstance(member, dict)],
            })
        folder = os.path.relpath(store.root, os.path.dirname(PLUGIN_DIR)).replace("\\", "/")
        return {
            "kind": "built", "files": rows, "unused": len(unused), "folder": folder,
            "link": f"{dv.LINK_NAME}/", "linked": store.linked if listed else True,
            "deletable": sum(1 for row in rows if row["deletable"]), "recipes": kept,
        }

    # ------------------------------------------------------------ compression

    def _compression(self) -> str:
        """The compression level Shrink and Bake use: the one last picked."""
        return self._metadata.compression if self._metadata else bk.DEFAULT_LEVEL

    def _bake_size(self, action: dict) -> str:
        """The size an action asks to bake at: a level's share (``quality``,
        per mille, one of the levels), a rank (``rank``) -- the exact size
        stacks every LoRA as it is -- or the remembered level."""
        quality = action.get("quality")
        if quality is not None:
            try:
                quality = int(quality)
            except (TypeError, ValueError):
                return ""
            return f"q{quality}" if any(quality == value for _, _, value in bk.LEVELS) else ""
        rank = action.get("rank")
        if rank is not None:
            try:
                return dv.size_tag(int(rank))
            except (TypeError, ValueError):
                return ""
        return f"q{bk.level_quality(self._compression())}"

    @staticmethod
    def _size_words(size) -> str:
        rank, quality = dv.size_parts(size)
        if quality:
            return f"{bk.level_of(quality)[1].lower()} (keeping {quality / 10:g}% of their combined change)"
        return f"rank {rank}"

    def _measure(self, key: str, members, sided: bool, label: str) -> None:
        """Measure a file-to-be in the background, unless it has been."""
        if bk.recall(key) is not None:
            return
        job_key = bd.MEASURE + key
        # Asked again: a measurement that failed gets another try.
        self._measurer.retry(job_key)
        self._measurer.submit(bd.measure_job(key, members, sided, label))

    def _serve_measure(self, request) -> dict:
        """What each compression level would keep and weigh, per set of
        measured files -- or how far the measuring is."""
        sets = request.get("sets") if isinstance(request.get("sets"), dict) else {}
        found = {}
        for name, keys in list(sets.items())[:32]:
            keys = [str(key) for key in (keys or []) if isinstance(key, str)][:16]
            spectra, waiting, done, error = [], 0, 0.0, ""
            for key in keys:
                spectrum = bk.recall(key)
                if spectrum is not None:
                    spectra.append(spectrum)
                    done += 1
                    continue
                job_key = bd.MEASURE + key
                busy = self._measurer.busy(job_key)
                if busy == "failed":
                    error = self._measurer.failure(job_key) or "It could not be measured."
                elif busy == "building":
                    done += self._measurer.progress(job_key)
                    waiting += 1
                elif busy == "queued":
                    waiting += 1
                else:
                    waiting += 1
                    found.setdefault("_lost", []).append(str(name))
            if error:
                found[str(name)] = {"state": "failed", "error": error}
            elif waiting or not keys:
                found[str(name)] = {"state": "measuring", "pct": round(100 * done / len(keys)) if keys else 0}
            else:
                memo = tuple(keys)
                if memo not in self._predicted:
                    if len(self._predicted) >= 64:
                        self._predicted.pop(next(iter(self._predicted)))
                    self._predicted[memo] = bk.predictions(spectra)
                found[str(name)] = dict(self._predicted[memo], state="done")
        lost = found.pop("_lost", [])
        return {"kind": "measure", "sets": found, "lost": lost}

    def _entry_for(self, state_value, lora_id):
        """Resolve a frontend-supplied id against the current native inventory."""
        model_type = self._model_type(state_value)
        lora_dir = self._lora_dir(model_type)
        inventory = build_inventory(self._native_loras(state_value, []), lora_dir)
        return inventory.get(normalize_id(lora_id)), lora_dir

    def _inspect_payload(self, entry) -> dict:
        """What the Inspect view renders for one LoRA.

        A LoRA with no catalogue at all still gets a payload rather than a bare
        error: the view is also where the catalogue is fetched from, so it has
        to be openable before there is anything to show.
        """
        detail = cat.read_detail(entry.path)
        return {
            "kind": "inspect",
            "id": entry.id,
            "name": entry.name,
            "civitai_name": detail.civitai_name,
            "version_name": detail.version_name,
            "creator": detail.creator,
            "base_model": detail.base_model,
            "description": detail.description,
            "version_description": detail.version_description,
            "trained_words": detail.trained_words,
            "civitai_url": detail.civitai_url,
            "sha256": detail.sha256,
            "has_catalogue": cat.sidecar_dir(entry.path) is not None,
            # Named so the view can say what an existing catalogue still lacks
            # rather than looking finished because it has pictures.
            "missing": civitai.missing_parts(entry.path),
            "note": detail.error,
            # Paths stay server-side; the browser asks for media by index.
            "media": [
                {
                    "index": item.index,
                    "kind": item.kind,
                    "prompt": item.prompt,
                    "negative_prompt": item.negative_prompt,
                    "width": item.width,
                    "height": item.height,
                }
                for item in detail.media
            ],
        }

    def _serve_inspect(self, instance, request, state_value) -> dict:
        entry, lora_dir = self._entry_for(state_value, request.get("id"))
        if entry is None or not entry.path:
            return {"kind": "inspect", "error": "That LoRA is not in the current inventory."}
        return self._inspect_payload(entry)

    def _civitai_key(self) -> str:
        """The environment wins: a key exported for the session is never
        written into the plugin's own JSON."""
        from_env = str(os.environ.get("CIVITAI_API_KEY", "") or "").strip()
        if from_env:
            return from_env
        return self._metadata.civitai_api_key if self._metadata else ""

    def _serve_fetch(self, instance, request, state_value) -> dict:
        """Build or top up the Civitai catalogue folder for one LoRA.

        Deliberately synchronous: it runs on an explicit click, the frontend
        shows it as in flight, and a background job would need progress
        plumbing that a one-LoRA fetch does not earn.
        """
        entry, lora_dir = self._entry_for(state_value, request.get("id"))
        if entry is None or not entry.path:
            return {"kind": "fetch", "error": "That LoRA is not in the current inventory."}

        report = civitai.fetch_sidecar(
            entry.path, api_key=self._civitai_key(), lora_root=lora_dir
        )
        # The index is cached against the sidecar folder's mtime; a fetch that
        # only rewrote documents inside it must not read as unchanged.
        instance.catalogue_cache.pop(entry.id, None)

        payload = self._inspect_payload(entry) if report.ok else {}
        payload.update({
            "kind": "fetch",
            "id": entry.id,
            "ok": report.ok,
            "message": report.message,
            "downloaded": report.downloaded,
        })
        instance.note(report.message, not report.ok)
        return payload

    def _bulk_payload(self, extra: dict | None = None) -> dict:
        payload = {"kind": "fetch_all", "running": False, "total": 0, "done": 0}
        if self._bulk is not None:
            payload.update(self._bulk.status())
            payload["running"] = self._bulk.running
        payload.update(extra or {})
        return payload

    def _serve_fetch_all(self, instance, request, state_value) -> dict:
        """Start, poll or stop a catalogue fetch across the whole inventory.

        The work runs on a worker thread and the frontend polls: a hundred
        LoRAs is minutes of hashing and downloading, which no single bridge
        call should be holding open.
        """
        action = str(request.get("action", "start"))

        if action == "stop":
            if self._bulk is not None:
                self._bulk.cancel()
            return self._bulk_payload()

        if action == "status":
            if self._bulk is not None and not self._bulk.running:
                instance.note(self._bulk.summary())
            return self._bulk_payload()

        if self._bulk is not None and self._bulk.running:
            return self._bulk_payload()      # already going; just report it

        model_type = self._model_type(state_value)
        lora_dir = self._lora_dir(model_type)
        inventory = build_inventory(self._native_loras(state_value, []), lora_dir)
        targets = [
            entry.path for entry in inventory.entries
            if entry.path and civitai.needs_fetch(entry.path)
        ]
        if not targets:
            instance.note("Every LoRA this model offers already has a catalogue.")
            return self._bulk_payload({"running": False, "total": 0, "finished": True})

        self._bulk = civitai.BulkFetch(
            targets, api_key=self._civitai_key(), lora_root=lora_dir
        ).start()
        return self._bulk_payload({"running": True})

    def _serve_catalogue_media(self, instance, request, state_value) -> dict:
        entry, _ = self._entry_for(state_value, request.get("id"))
        if entry is None or not entry.path:
            return {"kind": "media", "error": "unknown LoRA"}

        try:
            wanted = int(request.get("index", 0))
        except (TypeError, ValueError):
            return {"kind": "media", "error": "bad index"}

        detail = cat.read_detail(entry.path)
        item = next((media for media in detail.media if media.index == wanted), None)
        if item is None:
            return {"kind": "media", "error": "no such media"}

        if item.kind != "image":
            return {"kind": "media", "id": entry.id, "index": wanted, "media_kind": item.kind,
                    **self._video_reply(item.path, bool(request.get("convert")))}
        data = self._image_data_uri(item.path)
        if not data:
            return {"kind": "media", "id": entry.id, "index": wanted,
                    "error": "could not read media"}
        return {"kind": "media", "id": entry.id, "index": wanted,
                "media_kind": item.kind, "data": data}

    def _serve_preview_video(self, instance, request, state_value) -> dict:
        """The same-stem video beside the .safetensors, for tile playback."""
        entry, lora_dir = self._entry_for(state_value, request.get("id"))
        if entry is None or not entry.path:
            return {"kind": "video", "error": "unknown LoRA"}

        directory = os.path.dirname(entry.path)
        stem = os.path.splitext(os.path.basename(entry.path))[0].lower()
        try:
            listing = os.listdir(directory)
        except OSError:
            listing = []

        match = None
        for name in listing:
            base, extension = os.path.splitext(name)
            if base.lower() == stem and extension.lower() in VIDEO_EXTENSIONS:
                match = os.path.join(directory, name)
                break
        if match is None or (lora_dir and not is_within(lora_dir, match)):
            return {"kind": "video", "id": entry.id, "error": "no preview video"}

        return {"kind": "video", "id": entry.id, **self._video_reply(match, bool(request.get("convert")))}

    def _video_reply(self, path: str, convert: bool = False) -> dict:
        """A video for the browser: ``data`` (plus ``converted`` and ``note``
        when it is a converted copy), or ``error``.

        A video in a format browsers do not play -- HEVC, 10-bit or 4:4:4
        H.264, ProRes, MPEG-4 Part 2, an MKV -- or too large to send is
        converted to H.264 first (see ``playable_video``).  ``convert`` is the
        browser saying it could not play what it was sent, which converts
        whatever the file is.
        """
        try:
            size = os.path.getsize(path)
            with open(path, "rb") as handle:
                head = handle.read(cat.SNIFF_BYTES)
        except OSError:
            return {"error": "could not read media"}
        _, container = cat.sniff_media(head)
        container = container or os.path.splitext(path)[1].lower()
        name = os.path.basename(path)

        playable = self._playable
        if playable is None:
            reason = ""
        elif convert:
            reason = "a format your browser could not play"
        else:
            reason = pv.unplayable_reason(playable.info(path), container)
            if not reason and size > MEDIA_INLINE_LIMIT:
                reason = f"{size / (1024 * 1024):.0f} MB, too large to send as it is"

        if reason:
            converted, why_not = playable.convert(path)
            data = self._file_data_uri(converted) if converted else ""
            if data:
                print(f"[LoRA Browser] Sending an H.264 copy of '{name}': the original is {reason}.")
                return {"data": data, "converted": True,
                        "note": f"Converted to play here: the original is {reason}."}
            if converted:
                why_not = "the converted copy is still too large to send"
            print(f"[LoRA Browser] '{name}' is {reason}, but {why_not}.")
            if convert:
                return {"error": f"This video can't play in your browser, and {why_not}."}

        data = self._file_data_uri(path)
        if not data:
            if size > MEDIA_INLINE_LIMIT:
                return {"error": "video too large to preview"}
            return {"error": "could not read media"}
        return {"data": data}

    def _image_data_uri(self, path: str) -> str:
        """Re-encode a catalogue image down to a sane size for the modal."""
        if self._thumbnails is None:
            return ""
        preview = Preview(path, "image")
        return ThumbnailCache(self._thumbnails.cache_dir, MODAL_IMAGE_MAX_DIM).get(preview) or ""

    @staticmethod
    def _file_data_uri(path: str) -> str:
        """Raw bytes as a data: URI, refused above the size cap.

        Videos are only ever fetched one at a time, on an explicit click, which
        is what keeps this affordable and avoids exposing the LoRA folder as a
        static route.
        """
        try:
            if os.path.getsize(path) > MEDIA_INLINE_LIMIT:
                return ""
            with open(path, "rb") as handle:
                raw = handle.read()
        except OSError:
            return ""
        payload = base64.b64encode(raw).decode("ascii")
        # Typed by what the bytes are, not the name: a WebM saved as .mp4 by an
        # older catalogue still plays. QuickTime is labelled MP4 because that is
        # what browsers will play an H.264 .mov as.
        _, sniffed = cat.sniff_media(raw[: cat.SNIFF_BYTES])
        mime = _SNIFFED_MIME.get(sniffed) or mimetypes.guess_type(path)[0] or "application/octet-stream"
        return f"data:{mime};base64,{payload}"

    def _serve_thumbnails(self, instance: InstanceState, request, state_value) -> dict:
        """Resolve previews for the tiles the browser can actually see.

        The frontend only ever sends stable LoRA IDs; paths are resolved here
        against the current model's LoRA directory, and nothing under it is
        exposed as a static route -- each tile gets a small derived WebP as a
        data URI instead.
        """
        requested = [normalize_id(value) for value in request.get("ids", []) or []]
        if not requested or self._thumbnails is None:
            return {"kind": "thumbs", "thumbs": {}}

        model_type = self._model_type(state_value)
        lora_dir = self._lora_dir(model_type) or instance.lora_dir
        inventory = build_inventory(self._native_loras(state_value, []), lora_dir)

        thumbs: dict[str, str] = {}
        listings: dict[str, list[str]] = {}
        for lora_id in requested[:32]:
            entry = inventory.get(lora_id)
            if entry is None or not entry.path:
                continue
            directory = os.path.dirname(entry.path)
            if directory not in listings:
                try:
                    listings[directory] = os.listdir(directory)
                except OSError:
                    listings[directory] = []
            preview = find_preview(entry.path, lora_dir, listings[directory])
            if preview is None:
                continue
            data_uri = self._thumbnails.get(preview)
            if data_uri:
                thumbs[lora_id] = data_uri
        return {"kind": "thumbs", "thumbs": thumbs}
