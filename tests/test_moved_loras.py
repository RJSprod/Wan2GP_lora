"""LoRAs that moved: built files are made from wherever WanGP lists them now,
and a LoRA folder that moved -- to another drive, say -- brings its built
files with it instead of building them all again.

Also the path check every build runs, which on Windows used to fail with
"Paths don't have the same drive" when two paths it compared were on
different drives, or one carried the ``\\\\?\\`` prefix and the other not.
"""

import json
import ntpath
import os
import shutil
import types

import pytest

from lora_browser import builder as bd
from lora_browser import derived as dv
from lora_browser import lora_files as lf
from lora_browser import ui_payloads as up
from lora_browser import utils
from lora_browser.inventory import build_inventory
from lora_browser.stack_files import StackFiles, file_key
from tests.test_av_bridge import (  # noqa: F401 - fixtures
    BOTH, PICTURE, SOUND, act, build_all, loras, payload_of, plugin, state, _write,
)


# ------------------------------------------------------------- path checks


@pytest.fixture
def windows(monkeypatch):
    """``utils`` with Windows path rules, and a realpath the test sets."""
    resolved = {}
    fake = types.SimpleNamespace(path=types.SimpleNamespace(
        abspath=ntpath.abspath, normcase=ntpath.normcase, commonpath=ntpath.commonpath,
        realpath=lambda path: resolved.get(path, ntpath.abspath(path)),
    ))
    monkeypatch.setattr(utils, "os", fake)
    return resolved


def test_paths_on_two_drives_are_not_inside_each_other_and_do_not_raise(windows):
    # ntpath.commonpath raises "Paths don't have the same drive" for these.
    with pytest.raises(ValueError):
        ntpath.commonpath(["C:\\Wan2GP\\loras", "D:\\LoRAs\\a.safetensors"])
    assert utils.is_within("C:\\Wan2GP\\loras", "D:\\LoRAs\\a.safetensors") is False
    assert utils.is_within("C:\\Wan2GP\\loras", "loras\\relative.safetensors") is False


def test_the_long_path_prefix_is_the_same_drive(windows):
    # realpath keeps \\?\ on a path it cannot shorten (too long, or through a
    # link it could not resolve) and drops it elsewhere.
    root = "C:\\Wan2GP\\plugins\\Wan2GP_lora\\derived\\ltx2-1a2b3c4d"
    windows[root + "\\_bakes\\x.safetensors"] = "\\\\?\\" + root + "\\_bakes\\x.safetensors"
    windows["D:\\LoRAs\\ltx2\\_lora_browser"] = root
    assert utils.is_within(root, root + "\\_bakes\\x.safetensors")
    # The built file's path, through the link in a LoRA folder on another drive.
    assert utils.is_within("D:\\LoRAs\\ltx2\\_lora_browser", "D:\\LoRAs\\ltx2\\_lora_browser\\x.visual.safetensors")
    assert utils.plain_path("\\\\?\\UNC\\nas\\share\\x") == "\\\\nas\\share\\x"


def test_dot_dots_and_absolute_values_still_cannot_escape(windows):
    assert not utils.is_within("C:\\loras", "C:\\loras\\..\\secrets\\key.txt")
    assert not utils.is_within("C:\\loras", "C:\\Windows\\win.ini")
    assert utils.is_within("C:\\loras", "c:/LORAS/sub/a.safetensors")
    assert utils.is_within("C:\\loras\\", "C:\\loras")


def test_a_library_linked_in_from_another_drive_is_inside(windows):
    windows["C:\\loras\\library\\a"] = "E:\\library\\a"
    assert utils.is_within("C:\\loras", "C:\\loras\\library\\a")


def test_store_paths_on_posix_still_refuse_escapes(tmp_path):
    store = dv.Store(str(tmp_path / "plugin"), str(tmp_path / "loras"))
    (tmp_path / "loras").mkdir()
    with pytest.raises(ValueError):
        store.write_path("_lora_browser/../../escape.visual.safetensors")
    assert store.path("_lora_browser/a.visual.safetensors").endswith("a.visual.safetensors")


# ---------------------------------------------------------- moved LoRAs


def files_for(folder, ids, store=None, builder=None):
    inventory = build_inventory(ids, str(folder))
    return StackFiles(store, builder or bd.Builder(), lf.SummaryCache(), inventory, True)


def move(folder, old, new):
    target = folder / new
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(folder / old, target)            # keeps the modification time


def test_file_keys_ignore_folders_case_and_extension():
    assert file_key("Old/Sub/Detail.safetensors") == file_key("detail.sft") == "detail"
    assert file_key("_notes.txt") == "_notes.txt"


def test_a_lora_moved_into_a_subfolder_is_found(loras):
    move(loras, BOTH, "styles/" + BOTH)
    files = files_for(loras, ["styles/" + BOTH, PICTURE])
    assert files.path_of(BOTH) == str(loras / "styles" / BOTH)
    assert files.locate("nowhere.safetensors") is None
    # Where it is named, it is used as it is.
    assert files.path_of(PICTURE) == str(loras / PICTURE)


def test_a_split_names_its_original_where_it_was_and_is_built_from_where_it_is(tmp_path, loras):
    move(loras, BOTH, "new/" + BOTH)
    store = dv.Store(str(tmp_path / "plugin"), str(loras))
    builder = bd.Builder()
    files = files_for(loras, ["new/" + BOTH], store, builder)
    visual = dv.split_id(BOTH, "visual")
    assert files.state(visual)["state"] == "pending"
    files.ensure(up.Stack.from_native([visual], "1"))
    builder.run_pending()
    assert builder.status()["failed"] == {}
    assert files.state(visual)["state"] == "built"
    entry = store.entry(visual)
    assert entry["sources"][0]["id"] == BOTH
    assert entry["sources"][0]["size"] == os.path.getsize(loras / "new" / BOTH)


def test_a_built_file_whose_original_moved_is_not_built_again(tmp_path, loras):
    store = dv.Store(str(tmp_path / "plugin"), str(loras))
    visual = dv.split_id(BOTH, "visual")
    bd.split_job(store, visual, BOTH, str(loras / BOTH), "visual", "both").work(lambda f: None)
    move(loras, BOTH, "archive/" + BOTH)
    files = files_for(loras, ["archive/" + BOTH], store)
    assert files.ready(visual)
    assert files.state(visual)["state"] == "built"
    files.ensure(up.Stack.from_native([visual], "1"))
    assert files.builder.status()["queued"] == []


def test_a_built_file_whose_original_is_gone_is_still_used(tmp_path, loras):
    store = dv.Store(str(tmp_path / "plugin"), str(loras))
    visual = dv.split_id(BOTH, "visual")
    bd.split_job(store, visual, BOTH, str(loras / BOTH), "visual", "both").work(lambda f: None)
    os.remove(loras / BOTH)
    assert store.ready(visual)
    # Replaced by another file is still noticed.
    _write(loras / BOTH, ["attn1.to_q"], 2, 9)
    os.utime(loras / BOTH, (12345, 12345))
    assert not store.ready(visual)


def test_of_two_with_the_name_the_recorded_size_decides(tmp_path, loras):
    store = dv.Store(str(tmp_path / "plugin"), str(loras))
    visual = dv.split_id(BOTH, "visual")
    bd.split_job(store, visual, BOTH, str(loras / BOTH), "visual", "both").work(lambda f: None)
    move(loras, BOTH, "a/" + BOTH)
    (loras / "b").mkdir()
    _write(loras / "b" / BOTH, ["attn1.to_q"], 2, 9)     # same name, another LoRA
    files = files_for(loras, ["b/" + BOTH, "a/" + BOTH], store)
    assert files.path_of(BOTH) == str(loras / "a" / BOTH)


def test_of_two_with_the_name_and_no_telling_neither_is_guessed(loras):
    (loras / "a").mkdir()
    (loras / "b").mkdir()
    shutil.copy2(loras / PICTURE, loras / "a" / "x.safetensors")
    shutil.copy2(loras / PICTURE, loras / "b" / "x.safetensors")
    files = files_for(loras, ["a/x.safetensors", "b/x.safetensors"])
    assert files.locate("x.safetensors") is None
    assert files.locate("old/a/x.safetensors") == str(loras / "a" / "x.safetensors")


def test_a_bake_is_built_from_members_that_moved(plugin, state, loras):
    selected, text = [BOTH, PICTURE], "1 1"
    choices, mults, _ = act(plugin, {"type": "group_create", "ids": selected, "lead": BOTH}, state, selected, text)
    selected, text = choices["value"], mults["value"]
    choices, mults, payload = act(plugin, {"type": "bake", "group": "A", "rank": 4}, state, selected, text)
    selected, text = choices["value"], mults["value"]
    bake = next(value for value in selected if dv.parse(value) is not None)
    assert payload["builds"]["waiting"] == 1
    # WanGP restarts before the bake is built, and both LoRAs move into a
    # folder meanwhile: the stack still names them where they were.
    plugin._builder = type(plugin._builder)()
    move(loras, BOTH, "kept/" + BOTH)
    move(loras, PICTURE, "kept/" + PICTURE)
    state = dict(state, loras=["kept/" + BOTH, "kept/" + PICTURE, SOUND])
    payload = payload_of(plugin, state, selected, text)
    assert payload["builds"]["lost"] == {}
    build_all(plugin)
    assert plugin._builder.status()["failed"] == {}
    payload = payload_of(plugin, state, selected, text)
    assert payload["builds"]["waiting"] == 0
    store = plugin._store(str(loras))
    assert store.exists(bake)


def test_a_file_whose_lora_is_nowhere_says_which(plugin, state, loras):
    visual = dv.split_id(BOTH, "visual")
    os.remove(loras / BOTH)
    state = dict(state, loras=[PICTURE, SOUND])
    payload = payload_of(plugin, state, [visual], "1")
    assert payload["builds"]["waiting"] == 1
    assert payload["builds"]["lost"] == {visual: [BOTH]}


# --------------------------------------------------- a LoRA folder moved


def test_a_lora_folder_that_moved_brings_its_built_files(tmp_path, loras):
    plugin_dir = str(tmp_path / "plugin")
    old = dv.Store(plugin_dir, str(loras))
    visual = dv.split_id(BOTH, "visual")
    bd.split_job(old, visual, BOTH, str(loras / BOTH), "visual", "both").work(lambda f: None)
    built = os.path.getsize(old.path(visual))

    # The whole folder moves -- a new drive, set as WanGP's LoRA folder.
    moved = tmp_path / "new drive" / "LoRAs" / "ltx2"
    moved.mkdir(parents=True)
    for name in (BOTH, PICTURE):
        shutil.copy2(loras / name, moved / name)          # keeps the modification time
    new = dv.Store(plugin_dir, str(moved))
    assert new.root != old.root
    builder = bd.Builder()
    files = files_for(moved, [BOTH, PICTURE], new, builder)
    job = files.job(up.Stack.from_native([visual], "1"), visual)
    assert job is not None and "earlier LoRA folder" in job.label
    builder.submit(job, start=False)
    builder.run_pending()
    assert builder.status()["failed"] == {}
    assert files.ready(visual) and os.path.getsize(new.path(visual)) == built
    assert new.recipe(visual)["source"] == BOTH


def test_a_built_file_from_other_originals_is_not_brought_over(tmp_path, loras):
    plugin_dir = str(tmp_path / "plugin")
    old = dv.Store(plugin_dir, str(loras))
    visual = dv.split_id(BOTH, "visual")
    bd.split_job(old, visual, BOTH, str(loras / BOTH), "visual", "both").work(lambda f: None)
    other = tmp_path / "other" / "ltx2"
    other.mkdir(parents=True)
    _write(other / BOTH, ["attn1.to_q", "audio_attn1.to_q"], 2, 7)     # same name, not the same LoRA
    files = files_for(other, [BOTH], dv.Store(plugin_dir, str(other)))
    job = files.job(up.Stack.from_native([visual], "1"), visual)
    assert job is not None and "earlier LoRA folder" not in job.label


def test_a_recipe_is_found_in_the_store_of_the_folder_before_it_moved(tmp_path, loras):
    plugin_dir = str(tmp_path / "plugin")
    old = dv.Store(plugin_dir, str(loras))
    old.base()
    old.remember("_lora_browser/_bakes/abcdef123456.r4.safetensors", {"kind": "bake", "members": [{"id": BOTH}]})
    new = dv.Store(plugin_dir, str(tmp_path / "elsewhere"))
    assert new.recipe("_lora_browser/_bakes/abcdef123456.r4.safetensors")["members"] == [{"id": BOTH}]
    assert new.recipe("_lora_browser/_bakes/000000000000.r4.safetensors") is None
    assert json.dumps(new.recipes()) == "{}"
