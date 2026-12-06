"""Queue History: every task that entered WanGP's queue, on disk from then on.

The history is fed WanGP's per-session ``gen`` dict, so these tests build one
by hand and move tasks through it the way WanGP's queue worker does: append
to ``gen["queue"]``, set ``gen["api_active_queue_task"]`` while one runs, add
its files to ``gen["file_list"]``, and take it out of the queue.
"""

import base64
import io
import json
import os
import zipfile

import pytest

from lora_browser import queue_history as qh
from tests.test_plugin_bridge import plugin_module

PIL = pytest.importorskip("PIL.Image")


def make_task(task_id, prompt="a fox in the snow", **params):
    values = {"model_type": "ltx2_22B_distilled", "prompt": prompt, "seed": 7, "resolution": "832x480",
              "video_length": 97, "num_inference_steps": 8, "activated_loras": ["a.safetensors", "b.safetensors"],
              "loras_multipliers": "1 0.5", "repeat_generation": 1, "client_id": ""}
    values.update(params)
    return {"id": task_id, "params": values, "plugin_data": {}, "prompt": prompt}


def picture_uri(color=(200, 30, 30)):
    buffer = io.BytesIO()
    PIL.new("RGB", (64, 48), color).save(buffer, "JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@pytest.fixture
def folder(tmp_path):
    return str(tmp_path / "history")


@pytest.fixture
def history(folder):
    return qh.QueueHistory(folder, describe=lambda model_type: "LTX-2 Distilled")


@pytest.fixture
def gen():
    return {"queue": [], "file_list": [], "in_progress": False}


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "inputs" / "guide.mp4"
    path.parent.mkdir()
    path.write_bytes(b"not really a video, but bytes all the same" * 100)
    return str(path)


def only(history):
    entries = history.entries()
    assert len(entries) == 1
    return entries[0]


def on_disk(folder):
    with open(os.path.join(folder, qh.INDEX), encoding="utf-8") as handle:
        return json.load(handle)["entries"]


def media_files(folder):
    path = os.path.join(folder, qh.MEDIA)
    return sorted(name for name in os.listdir(path) if not name.startswith(".")) if os.path.isdir(path) else []


# ------------------------------------------------------------ lifecycle


def test_a_task_is_on_disk_as_soon_as_it_is_queued(history, gen, folder, video):
    gen["queue"].append(make_task(3, video_guide=video))
    assert history.observe(gen)

    entry = only(history)
    assert entry["status"] == qh.QUEUED
    assert entry["model"] == "LTX-2 Distilled"
    assert entry["prompt"] == "a fox in the snow"
    assert entry["loras"] == 2 and entry["steps"] == 8 and entry["length"] == 97
    assert entry["saved"] is True
    # Written down before it runs: a crash now cannot lose it.
    assert [item["uid"] for item in on_disk(folder)] == [entry["uid"]]
    with open(history.task_path(entry["uid"]), encoding="utf-8") as handle:
        saved = json.load(handle)
    assert saved[0]["params"]["prompt"] == "a fox in the snow"
    assert "state" not in saved[0]["params"]
    # The control video is kept by content, beside the history.
    assert saved[0]["params"]["video_guide"] in media_files(folder)


def test_observing_again_changes_nothing(history, gen):
    gen["queue"].append(make_task(1))
    assert history.observe(gen)
    assert not history.observe(gen)
    assert len(history.entries()) == 1


def test_a_task_that_runs_and_makes_a_file_is_done(history, gen, tmp_path):
    task = make_task(1)
    gen["queue"].append(task)
    history.observe(gen)
    gen["in_progress"], gen["api_active_queue_task"] = True, task
    history.observe(gen)
    assert only(history)["status"] == qh.RUNNING

    output = str(tmp_path / "outputs" / "fox.mp4")
    gen["file_list"].append(output)
    gen["queue"].remove(task)
    gen.pop("api_active_queue_task")
    assert history.observe(gen)

    entry = only(history)
    assert entry["status"] == qh.DONE
    assert entry["outputs"] == [output]
    assert entry["ended"] >= entry["started"]


def test_files_already_in_the_gallery_are_not_the_tasks(history, gen):
    gen["file_list"].append("/outputs/older.mp4")
    task = make_task(1)
    gen["queue"].append(task)
    gen["api_active_queue_task"] = task
    history.observe(gen)
    gen["queue"].clear()
    history.observe(gen)
    entry = only(history)
    assert entry["status"] == qh.STOPPED
    assert not entry.get("outputs")


def test_a_task_that_runs_and_makes_nothing_is_stopped(history, gen):
    task = make_task(1)
    gen["queue"].append(task)
    gen["api_active_queue_task"] = task
    history.observe(gen)
    gen["queue"].clear()
    history.observe(gen)
    assert only(history)["status"] == qh.STOPPED


def test_a_task_removed_before_it_ran(history, gen):
    running, waiting = make_task(1, "first"), make_task(2, "second")
    gen["queue"] += [running, waiting]
    gen["api_active_queue_task"] = running
    history.observe(gen)
    gen["queue"].remove(waiting)
    history.observe(gen)
    statuses = {entry["prompt"]: entry["status"] for entry in history.entries()}
    assert statuses == {"first": qh.RUNNING, "second": qh.REMOVED}


def test_a_quick_task_first_in_line_counts_as_run(history, gen):
    """An image made between two looks: never seen running, but it was
    first in line and a file appeared."""
    task = make_task(1)
    gen["queue"].append(task)
    history.observe(gen)
    gen["file_list"].append("/outputs/quick.png")
    gen["queue"].clear()
    history.observe(gen)
    entry = only(history)
    assert entry["status"] == qh.DONE
    assert entry["outputs"] == ["/outputs/quick.png"]


def test_an_error_wangp_records_marks_the_task_failed(history, gen):
    task = make_task(1, client_id="api-42")
    gen["queue"].append(task)
    gen["api_active_queue_task"] = task
    history.observe(gen)
    gen["queue_errors"] = {"api-42": ("CUDA out of memory", False, False)}
    gen["queue"].clear()
    history.observe(gen)
    entry = only(history)
    assert entry["status"] == qh.FAILED
    assert "out of memory" in entry["error"]


def test_an_abort_is_stopped_without_an_error(history, gen):
    task = make_task(1, client_id="api-43")
    gen["queue"].append(task)
    gen["api_active_queue_task"] = task
    history.observe(gen)
    gen["queue_errors"] = {"api-43": ("abort", True, False)}
    gen["queue"].clear()
    history.observe(gen)
    entry = only(history)
    assert entry["status"] == qh.STOPPED
    assert not entry.get("error")


def test_an_edit_in_the_queue_is_kept(history, gen):
    task = make_task(5, "before")
    gen["queue"].append(task)
    history.observe(gen)
    uid = only(history)["uid"]

    # WanGP's queue edit replaces the task's params.
    task["params"] = dict(task["params"], prompt="after", num_inference_steps=12)
    assert history.observe(gen)
    entry = only(history)
    assert entry["uid"] == uid
    assert entry["prompt"] == "after" and entry["steps"] == 12
    with open(history.task_path(uid), encoding="utf-8") as handle:
        assert json.load(handle)[0]["params"]["prompt"] == "after"


# ------------------------------------------------------------ crashes


def test_tasks_in_the_queue_when_wangp_stopped_are_lost(folder, gen):
    first = qh.QueueHistory(folder)
    running, waiting = make_task(1, "first"), make_task(2, "second")
    gen["queue"] += [running, waiting]
    gen["api_active_queue_task"] = running
    first.observe(gen)

    # WanGP crashes; the queue is gone.  The history is still on disk.
    after = qh.QueueHistory(folder)
    entries = after.entries()
    assert {entry["prompt"]: entry["status"] for entry in entries} == {"first": qh.LOST, "second": qh.LOST}
    assert all(entry["saved"] for entry in entries)


def test_a_queue_wangp_restores_picks_its_tasks_back_up(folder, gen):
    first = qh.QueueHistory(folder)
    gen["queue"].append(make_task(4, "saved and quit"))
    first.observe(gen)
    uid = only(first)["uid"]

    after = qh.QueueHistory(folder)
    assert only(after)["status"] == qh.LOST
    restored = {"queue": [make_task(4, "saved and quit")], "file_list": []}
    after.observe(restored)
    entry = only(after)
    assert entry["uid"] == uid
    assert entry["status"] == qh.QUEUED


# ------------------------------------------------------------ actions


def test_queue_again_hands_wangp_the_task_with_its_media(history, gen, video):
    gen["queue"].append(make_task(1, video_guide=video, client_id="api-1"))
    history.observe(gen)
    uid = only(history)["uid"]

    tasks = history.queue_again(uid, 9)
    assert len(tasks) == 1
    task = tasks[0]
    assert task["id"] == 9
    assert task["params"]["prompt"] == "a fox in the snow"
    assert task["params"]["client_id"] == ""
    assert os.path.isabs(task["params"]["video_guide"]) and os.path.isfile(task["params"]["video_guide"])
    with open(task["params"]["video_guide"], "rb") as handle, open(video, "rb") as original:
        assert handle.read() == original.read()
    assert task["plugin_data"][qh.MARK] == {"from": uid}


#: WanGP's form as its save-form step puts it in the session: another LoRA,
#: other settings, a picture of its own and another prompt.
FORM = {"model_type": "ltx2_22B_distilled", "prompt": "what the form says now", "seed": -1,
        "resolution": "1280x720", "video_length": 121, "num_inference_steps": 12,
        "activated_loras": ["new.safetensors"], "loras_multipliers": "0.8", "repeat_generation": 1,
        "image_prompt_type": "", "image_start": ["the form's own picture.png"], "negative_prompt": "blurry",
        "lset_name": "a preset", "client_id": ""}


def test_with_current_setup_the_task_keeps_its_inputs_and_takes_the_forms_settings(history, gen, video):
    gen["queue"].append(make_task(1, "a fox on a video", video_guide=video, video_prompt_type="VG",
                                  image_prompt_type="", alt_prompt="soft wind"))
    history.observe(gen)
    uid = only(history)["uid"]

    tasks = history.queue_with_setup(uid, 9, FORM, "ltx2_22B_distilled")
    assert len(tasks) == 1 and tasks[0]["id"] == 9
    params = tasks[0]["params"]
    # The task's own: what it was given.
    assert params["prompt"] == "a fox on a video" and params["alt_prompt"] == "soft wind"
    assert os.path.isfile(params["video_guide"]) and params["video_prompt_type"] == "VG"
    assert params["image_prompt_type"] == ""
    # Not the form's picture: the task had none.
    assert params["image_start"] is None
    # The form's: model, LoRAs and every other setting.
    assert params["activated_loras"] == ["new.safetensors"] and params["loras_multipliers"] == "0.8"
    assert (params["resolution"], params["video_length"], params["num_inference_steps"]) == ("1280x720", 121, 12)
    assert params["negative_prompt"] == "blurry" and params["seed"] == -1
    assert params["model_type"] == "ltx2_22B_distilled" and params["client_id"] == ""
    assert "lset_name" not in params and "state" not in params
    assert tasks[0]["plugin_data"][qh.MARK] == {"from": uid}
    # The form itself is not touched.
    assert FORM["image_start"] == ["the form's own picture.png"] and FORM["prompt"] == "what the form says now"


def test_a_post_processing_task_has_no_setup_to_run_with(history, gen):
    gen["queue"].append(make_task(1, mode="edit_postprocessing"))
    history.observe(gen)
    with pytest.raises(LookupError):
        history.queue_with_setup(only(history)["uid"], 2, FORM, "ltx2_22B_distilled")


def test_a_task_queued_again_is_a_new_entry(history, gen):
    gen["queue"].append(make_task(1))
    history.observe(gen)
    gen["queue"].clear()
    history.observe(gen)
    uid = only(history)["uid"]

    gen["queue"] += history.queue_again(uid, 1)
    history.observe(gen)
    entries = history.entries()
    assert len(entries) == 2
    assert entries[0]["again_of"] == uid and entries[0]["status"] == qh.QUEUED


def test_queueing_a_lost_task_again_leaves_the_lost_one(folder, gen):
    first = qh.QueueHistory(folder)
    gen["queue"].append(make_task(1))
    first.observe(gen)
    after = qh.QueueHistory(folder)
    lost = only(after)["uid"]

    fresh = {"queue": [], "file_list": []}
    fresh["queue"] += after.queue_again(lost, 1)        # same id, same settings
    after.observe(fresh)
    statuses = {entry["uid"]: entry["status"] for entry in after.entries()}
    assert statuses[lost] == qh.LOST
    assert sorted(statuses.values()) == [qh.LOST, qh.QUEUED]


def test_the_settings_file_is_a_zip_wangp_loads(history, gen, video):
    gen["queue"].append(make_task(1, video_guide=video, image_refs=[picture_uri_file(video)]))
    history.observe(gen)
    uid = only(history)["uid"]

    path = history.settings_file(uid)
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("queue.json"))
    params = manifest[0]["params"]
    assert params["prompt"] == "a fox in the snow"
    assert params["video_guide"] in names
    assert all(name in names for name in params["image_refs"])


def picture_uri_file(beside):
    path = os.path.join(os.path.dirname(beside), "ref.png")
    PIL.new("RGB", (8, 8), (1, 2, 3)).save(path)
    return path


def test_a_file_used_by_many_tasks_is_kept_once(history, gen, folder, video):
    gen["queue"] += [make_task(1, "one", video_guide=video), make_task(2, "two", video_guide=video)]
    history.observe(gen)
    assert len(media_files(folder)) == 1

    gen["queue"].clear()
    history.observe(gen)
    one, two = sorted(history.entries(), key=lambda entry: entry["prompt"])
    assert history.forget([one["uid"]]) == 1
    assert len(media_files(folder)) == 1                 # "two" still uses it
    assert history.forget([two["uid"]]) == 1
    assert media_files(folder) == []
    assert not os.path.exists(history.task_path(two["uid"]))


def test_a_task_still_in_the_queue_cannot_be_forgotten(history, gen):
    gen["queue"].append(make_task(1))
    history.observe(gen)
    assert history.forget([only(history)["uid"]]) == 0
    assert history.clear() == 0
    assert len(history.entries()) == 1


def test_media_queued_again_survives_forgetting_its_entry(history, gen, folder, video):
    gen["queue"].append(make_task(1, video_guide=video))
    history.observe(gen)
    gen["queue"].clear()
    history.observe(gen)
    uid = only(history)["uid"]
    tasks = history.queue_again(uid, 2)
    history.forget([uid])
    assert os.path.isfile(tasks[0]["params"]["video_guide"])


def test_the_oldest_tasks_go_beyond_the_limit(folder, gen):
    history = qh.QueueHistory(folder, limit=3)
    for number in range(1, 6):
        gen["queue"].append(make_task(number, f"task {number}"))
        history.observe(gen)
        gen["queue"].clear()
        history.observe(gen)
    prompts = [entry["prompt"] for entry in history.entries()]
    assert prompts == ["task 5", "task 4", "task 3"]
    assert len(os.listdir(os.path.join(folder, qh.TASKS))) == 3


def test_a_task_that_cannot_be_saved_is_still_listed(folder, gen):
    def broken(queue, path):
        raise RuntimeError("disk full")

    history = qh.QueueHistory(folder, save_zip=broken)
    gen["queue"].append(make_task(1))
    history.observe(gen)
    entry = only(history)
    assert entry["saved"] is False
    with pytest.raises(LookupError):
        history.queue_again(entry["uid"], 1)
    html = qh.render(history.entries(), "ns")
    assert "'requeue'" not in html and "'load'" not in html
    assert "could not be saved" in html


def test_wangps_own_zip_is_taken_apart_the_same_way(folder, gen, video):
    calls = []

    def wangp_save(queue, path):
        calls.append(path)
        return qh.write_bundle(queue, path)

    history = qh.QueueHistory(folder, save_zip=wangp_save)
    gen["queue"].append(make_task(1, video_guide=video))
    history.observe(gen)
    assert len(calls) == 1
    assert not os.path.exists(calls[0])                  # the zip itself is not kept
    assert len(media_files(folder)) == 1


def test_the_list_picture_comes_from_the_queue_thumbnail(history, gen):
    task = make_task(1)
    task["start_image_data_base64"] = [picture_uri()]
    gen["queue"].append(task)
    history.observe(gen)
    entry = only(history)
    assert entry["thumb"]
    assert history.thumb_uri(entry).startswith("data:image/jpeg;base64,")


def test_a_done_image_task_gets_its_output_as_picture(history, gen, tmp_path):
    task = make_task(1)
    gen["queue"].append(task)
    gen["api_active_queue_task"] = task
    history.observe(gen)
    output = str(tmp_path / "made.png")
    PIL.new("RGB", (300, 200), (10, 200, 10)).save(output)
    gen["file_list"].append(output)
    gen["queue"].clear()
    history.observe(gen)
    entry = only(history)
    assert entry["thumb"]
    with PIL.open(os.path.join(history.folder, qh.THUMBS, entry["thumb"])) as picture:
        assert max(picture.size) <= qh.THUMB_SIZE


# ------------------------------------------------------------ the list


def test_the_list_offers_load_and_queue_again(history, gen):
    gen["queue"].append(make_task(1, "a <script>alert(1)</script> prompt"))
    history.observe(gen)
    uid = only(history)["uid"]
    html = qh.render(history.entries(), "ns-1")
    assert f"wgpQueueHistory('ns-1', 'load', '{uid}')" in html
    assert f"wgpQueueHistory('ns-1', 'requeue', '{uid}')" in html
    # The row is found again after WanGP redraws the list, to keep it in view.
    assert f'data-uid="{uid}"' in html
    assert "<script>" not in html
    assert 'data-live="1"' in html
    assert "'forget'" not in html                        # still queued


def test_edit_tasks_cannot_be_loaded_into_the_form(history, gen):
    gen["queue"].append(make_task(1, mode="edit_postprocessing"))
    history.observe(gen)
    html = qh.render(history.entries(), "ns")
    assert "'load'" not in html and "'requeue'" in html


def test_the_history_keeps_the_newest_50_and_shows_them_all(folder, gen):
    assert qh.LIMIT == 50
    history = qh.QueueHistory(folder)
    for number in range(1, 56):
        gen["queue"].append(make_task(number, f"task {number}"))
        history.observe(gen)
        gen["queue"].clear()
        history.observe(gen)
    entries = history.entries()
    assert len(entries) == 50
    assert entries[0]["prompt"] == "task 55" and entries[-1]["prompt"] == "task 6"
    assert len(os.listdir(os.path.join(folder, qh.TASKS))) == 50
    assert qh.render(entries, "ns").count('<tbody class="lbh-entry') == 50


def test_a_bigger_history_from_before_is_cut_to_the_limit(folder, gen):
    history = qh.QueueHistory(folder, limit=500)
    for number in range(1, 8):
        gen["queue"].append(make_task(number, f"task {number}"))
        history.observe(gen)
        gen["queue"].clear()
        history.observe(gen)

    after = qh.QueueHistory(folder, limit=5)
    assert [entry["prompt"] for entry in after.entries()] == [f"task {n}" for n in range(7, 2, -1)]
    assert len(on_disk(folder)) == 5
    assert len(os.listdir(os.path.join(folder, qh.TASKS))) == 5


def test_tasks_still_queued_are_never_dropped_for_the_limit(folder, gen):
    history = qh.QueueHistory(folder, limit=3)
    gen["queue"] += [make_task(number, f"task {number}") for number in range(1, 6)]
    history.observe(gen)
    assert len(history.entries()) == 5                   # all five still queued
    gen["queue"].clear()
    history.observe(gen)
    assert len(history.entries()) == 3


def test_every_change_moves_the_revision_the_page_refreshes_by(history, gen):
    start = history.revision
    gen["queue"].append(make_task(1))
    history.observe(gen)
    queued = history.revision
    assert queued > start
    history.observe(gen)
    assert history.revision == queued                  # nothing new, nothing to draw
    gen["queue"].clear()
    history.observe(gen)
    assert history.revision > queued
    assert f'data-rev="{history.revision}"' in qh.render(history.entries(), "ns", revision=history.revision)


def test_an_empty_history_says_what_it_will_hold():
    html = qh.render([], "ns")
    assert "No task has entered the queue yet" in html
    assert 'data-live="0"' in html


def test_the_list_is_drawn_as_wangps_queue(history, gen):
    """The table WanGP's queue draws -- its columns and row colours, so WanGP's
    own queue rules style it -- with each task on two lines: what it was,
    then buttons that say what they do."""
    gen["queue"].append(make_task(4))
    history.observe(gen)
    gen["queue"].clear()
    history.observe(gen)
    html = qh.render(history.entries(), "ns")
    assert "<th" in html and ">Prompt</th>" in html and ">Length</th>" in html and ">Steps</th>" in html
    assert 'class="pastel-row lbh-info"' in html and 'class="pastel-row lbh-do"' in html
    assert html.count(f"--item-hue: {qh.row_hue(4)};") == 2           # both lines, one colour
    assert 'class="prompt-cell"' in html and 'colspan="5"' in html
    for label in (">Load settings<", ">Queue again<", ">Remove<"):
        assert label in html
    assert qh.EDIT_ICON in html and qh.REMOVE_ICON in html and qh.REQUEUE_ICON in html
    # No narrow icon column left to squeeze them.
    assert "action-button" not in html and "width:4%" not in html
    grey = qh.render(history.entries(), "ns", scheme="grey")
    assert grey.count("alternating-grey-row even-row") == 2 and "pastel-row" not in grey


def test_the_second_line_says_what_the_task_ran_on(history, gen):
    task = make_task(5)
    gen["queue"].append(task)
    history.observe(gen)
    gen["queue"].clear()
    history.observe(gen)
    entry = only(history)
    html = qh.render(history.entries(), "ns")
    assert f'<span class="lbh-note">{qh.html.escape(qh.details(entry))}</span>' in html


def test_the_queue_rules_come_from_wangps_stylesheet():
    stylesheet = """
    :root { --wangp-ui-scale: 0.9; }
    /* the queue */
    #queue_html_container table { width: 100%; }
    #queue_html_container .pastel-row td,
    #queue_html_container .pastel-row td * { color: #111827; }
    .unrelated { color: red; }
    @media (prefers-color-scheme: dark) {
        #queue_html_container tr:hover td { background: black; }
        .other { color: blue; }
    }
    @media print { .nothing-of-the-queue { display: none; } }
    """
    css = qh.queue_css(stylesheet, "#lbh_list_1")
    assert "#lbh_list_1 table { width: 100%; }" in css
    assert "#lbh_list_1 .pastel-row td,\n    #lbh_list_1 .pastel-row td *" in css
    assert "@media (prefers-color-scheme: dark)" in css and "#lbh_list_1 tr:hover td" in css
    assert "queue_html_container" not in css
    assert "unrelated" not in css and ".other" not in css and "print" not in css and ":root" not in css


def test_the_shipped_copy_matches_what_is_read():
    """The copy used when WanGP's stylesheet cannot be read is the same
    extraction, so the history looks the same either way."""
    with open(os.path.join(os.path.dirname(qh.__file__), "..", "assets", "queue_history.css"), encoding="utf-8") as handle:
        asset = handle.read()
    extras, mark, fallback = asset.partition(qh.CSS_FALLBACK_MARK)
    assert mark and "#__LIST__ table" in fallback and "#__LIST__ .pastel-row" in fallback
    assert qh.queue_css(fallback, "#x") == ""             # nothing of WanGP's selector left in it


# ------------------------------------------------------------ the plugin


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    monkeypatch.setattr(plugin_module, "PLUGIN_DIR", str(tmp_path / "plugin"))
    instance = plugin_module.LoraBrowserPlugin()
    instance.server_config_filename = str(tmp_path / "wgp_config.json")
    instance._init_history()
    return instance


def queued_once(plugin, gen, task):
    gen["queue"].append(task)
    plugin._history.observe(gen)
    gen["queue"].clear()
    plugin._history.observe(gen)
    return plugin._history.entries()[0]["uid"]


def request(action, uid=""):
    return json.dumps({"action": action, "uid": uid, "t": 1})


def test_the_history_goes_under_the_queue_on_the_main_tab_only(tmp_path, monkeypatch):
    monkeypatch.setattr(plugin_module, "PLUGIN_DIR", str(tmp_path / "plugin"))
    instance = plugin_module.LoraBrowserPlugin()
    instance.server_config_filename = str(tmp_path / "wgp_config.json")
    shared = {"state": object(), "main": object(), "queue_accordion": object()}

    instance._setup_history(dict(shared, tab_id="edit"))
    assert instance._insert_after_requests == []
    instance._setup_history(dict(shared, tab_id="generate"))
    assert [target for target, _ in instance._insert_after_requests] == ["queue_accordion"]
    assert instance._history is not None
    assert instance._history.folder == os.path.join(str(tmp_path), qh.FOLDER)


def test_the_history_needs_wangps_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(plugin_module, "PLUGIN_DIR", str(tmp_path / "plugin"))
    instance = plugin_module.LoraBrowserPlugin()
    instance._setup_history({"state": object(), "main": object(), "tab_id": "generate"})
    assert instance._insert_after_requests == []


def test_queue_again_goes_through_wangps_inline_queue(plugin):
    gen = {"queue": [], "file_list": []}
    state = {"gen": gen}
    uid = queued_once(plugin, gen, make_task(1))
    gen["queue"].append(make_task(6, "already waiting"))

    (note, warn, live), form, model, trigger = plugin._history_act(
        request("requeue", uid), state, None, True)
    assert live and not warn and "queue again" in note and "a fox in the snow" in note
    assert isinstance(trigger, str) and trigger
    waiting = gen["inline_queue"]
    assert len(waiting) == 1
    assert waiting[0]["id"] == 7
    assert waiting[0]["params"]["prompt"] == "a fox in the snow"

    # A second click before WanGP has read the first adds to it.
    plugin._history_act(request("requeue", uid), state, None, True)
    assert len(gen["inline_queue"]) == 2


def test_queue_with_current_setup_reads_wangps_form_from_the_session(plugin):
    gen = {"queue": [], "file_list": []}
    state = {"gen": gen, "model_type": "ltx2_22B_distilled", "all_settings": {"ltx2_22B_distilled": dict(FORM)}}
    uid = queued_once(plugin, gen, make_task(1))

    (note, warn, live), form, model, trigger = plugin._history_act(
        request("requeue_setup", uid), state, None, True)
    assert live and not warn and "current setup" in note and "a fox in the snow" in note
    assert isinstance(trigger, str) and trigger
    params = gen["inline_queue"][0]["params"]
    assert params["prompt"] == "a fox in the snow"
    assert params["activated_loras"] == ["new.safetensors"] and params["num_inference_steps"] == 12

    # WanGP's own readers win where it has them.
    plugin.get_state_model_type = lambda state: "other_model"
    plugin.get_model_settings = lambda state, model_type: dict(FORM, model_type=model_type, seed=5)
    gen.pop("inline_queue")
    plugin._history_act(request("requeue_setup", uid), state, None, True)
    params = gen["inline_queue"][0]["params"]
    assert params["model_type"] == "other_model" and params["seed"] == 5


def test_queue_with_current_setup_says_when_the_form_cannot_be_read(plugin):
    gen = {"queue": [], "file_list": []}
    uid = queued_once(plugin, gen, make_task(1))
    (note, warn, live), *_ = plugin._history_act(request("requeue_setup", uid), {"gen": gen}, None, True)
    assert warn and "form could not be read" in note
    assert "inline_queue" not in gen


def test_the_current_setup_button_is_offered_only_where_it_works(history, gen):
    gen["queue"].append(make_task(1))
    history.observe(gen)
    assert "'requeue_setup'" not in qh.render(history.entries(), "ns")
    html = qh.render(history.entries(), "ns", can_setup=True)
    assert "'requeue_setup'" in html and ">Queue with current setup<" in html and qh.SETUP_ICON in html


def test_next_task_id_follows_wangps_counter(plugin):
    # WanGP's counter is a module global, read through one of its functions.
    namespace = {"task_id": 41}
    exec("def get_gen_info(state):\n    return state['gen']\n", namespace)
    plugin.get_gen_info = namespace["get_gen_info"]
    assert plugin._next_task_id({"queue": [{"id": 3}]}) == 42
    namespace["task_id"] = 2
    assert plugin._next_task_id({"queue": [{"id": 3}]}) == 4


def test_load_hands_wangp_a_settings_zip_and_removes_it(plugin):
    gen = {"queue": [], "file_list": []}
    state = {"gen": gen}
    uid = queued_once(plugin, gen, make_task(1))
    seen = {}

    def load_settings_from_file(state_value, path):
        seen["path"] = path
        with zipfile.ZipFile(path) as archive:
            seen["prompt"] = json.loads(archive.read("queue.json"))[0]["params"]["prompt"]
        return "1234.5", "ltx2_22B_distilled|1234.5", None

    (note, warn, live), form, model, trigger = plugin._history_act(
        request("load", uid), state, load_settings_from_file, True)
    assert seen["prompt"] == "a fox in the snow"
    assert not os.path.exists(seen["path"])
    assert (form, model) == ("1234.5", "ltx2_22B_distilled|1234.5")
    assert note == ""                                    # WanGP says what it loaded


def test_forget_and_clear(plugin):
    gen = {"queue": [], "file_list": []}
    state = {"gen": gen}
    first = queued_once(plugin, gen, make_task(1, "one"))
    queued_once(plugin, gen, make_task(2, "two"))

    plugin._history_act(request("forget", first), state, None, True)
    assert [entry["prompt"] for entry in plugin._history.entries()] == ["two"]
    (note, _, _), *_ = plugin._history_act(request("clear"), state, None, True)
    assert plugin._history.entries() == [] and "1 task" in note


def test_a_missing_task_says_so(plugin):
    (note, warn, live), *_ = plugin._history_act(request("requeue", "nope"), {"gen": {"queue": []}}, None, True)
    assert "no longer in the history" in note and warn and not live


def test_the_history_css_is_wangps_queue_css(plugin, tmp_path):
    wangp = tmp_path / "wangp"
    (wangp / "shared" / "gradio").mkdir(parents=True)
    (wangp / "shared" / "gradio" / "ui_styles.css").write_text(
        "#queue_html_container th { color: #a0aec0; }\n.x { color: red; }\n", encoding="utf-8")
    namespace = {"__file__": str(wangp / "wgp.py")}
    exec("def get_gen_info(state):\n    return state['gen']\n", namespace)
    plugin.get_gen_info = namespace["get_gen_info"]
    css = plugin._history_css("lbh_list_7")
    assert "#lbh_list_7 th { color: #a0aec0; }" in css
    assert ".x" not in css and "#__LIST__" not in css
    assert "#lbh_list_7 .lbh-when" in css                # what the history adds

    # Without WanGP's stylesheet, the copy shipped with the plugin.
    namespace["__file__"] = str(tmp_path / "elsewhere" / "wgp.py")
    css = plugin._history_css("lbh_list_7")
    assert "#lbh_list_7 .pastel-row" in css and "#lbh_list_7 table" in css


def test_the_watcher_follows_a_session(plugin):
    gen = {"queue": [make_task(1)], "file_list": []}
    assert plugin._watch_gen({"gen": gen}) is gen
    plugin._observe_all()
    assert plugin._history.entries()[0]["status"] == qh.QUEUED
