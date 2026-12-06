"""Every task that entered WanGP's queue, kept on disk from the moment it did.

WanGP's queue forgets a task once it has run, and a crash forgets the whole
queue.  This keeps a history beside it: each task is written down within a
second of entering the queue -- before it runs, so a crash cannot lose it --
and keeps its outcome once it leaves.

A task is saved the way WanGP saves a queue -- WanGP's own
``_save_queue_to_zip`` when the plugin has it -- and then taken apart:

    history.json          the list, newest first, with what the list shows
    tasks/<uid>.json      the task's ``queue.json`` entry; its images and
                          media are named by the files in media/
    media/<hash>.<ext>    each image, video or audio file once, by content:
                          a control video used by fifty tasks is kept once
    thumbs/<uid>.<ext>    the small picture the list shows
    work/                 zips being made; emptied at start

"Load" puts a task back together as the zip WanGP's "Load Settings" reads;
"Queue again" hands WanGP the task with its media by full path, as WanGP
takes a task from a settings file.  A task moves through:

    queued -> running -> done      it ran and made something
                      -> stopped   it ran and made nothing (aborted, failed)
           -> removed              it left the queue before it ran
           -> failed               WanGP recorded an error for it
           -> lost                 WanGP stopped while it was in the queue

Nothing here knows about Gradio: the plugin feeds :meth:`QueueHistory.observe`
each session's ``gen`` dict, from a watcher thread and from its events.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import html
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from datetime import datetime
from typing import Any, Callable

FOLDER = "lora_browser_history"
INDEX = "history.json"
TASKS = "tasks"
MEDIA = "media"
THUMBS = "thumbs"
WORK = "work"
#: Tasks kept, newest first; the oldest beyond it go, with whatever only
#: they used.  A task still in the queue is never dropped for it.
LIMIT = 50
#: The key in a task's ``plugin_data`` that marks one queued from the
#: history, naming the entry it came from.
MARK = "lora_browser_history"
#: How long media handed to WanGP for "Queue again" is kept whatever
#: happens to its entry: WanGP has the task in its queue long before.
PIN_SECONDS = 600
#: Longest side of a list picture.
THUMB_SIZE = 160

QUEUED, RUNNING, DONE, STOPPED, REMOVED, FAILED, LOST = (
    "queued", "running", "done", "stopped", "removed", "failed", "lost")
#: Still in a queue: a WanGP that stops loses them.
IN_QUEUE = (QUEUED, RUNNING)

#: The keys WanGP keeps media under -- wgp.ATTACHMENT_KEYS, as of WanGP 18.
ATTACHMENT_KEYS = (
    "image_start", "image_end", "image_refs", "image_guide", "image_mask",
    "video_guide", "video_guide2", "video_guide3", "video_mask", "video_source",
    "audio_guide", "audio_guide2", "audio_guide3", "audio_source",
    "replace_voice_sample", "replace_voice_sample2", "custom_guide",
)
#: A task's keys that live only while WanGP runs.
RUNTIME_KEYS = (
    "state", "start_image_labels", "end_image_labels", "start_image_data_base64",
    "end_image_data_base64", "start_image_data", "end_image_data", "model_filename", "lset_name",
)
#: What makes two tasks the same request, for a task WanGP put back in its
#: queue after a restart.
_SIGNATURE_KEYS = (
    "model_type", "mode", "prompt", "negative_prompt", "seed", "resolution", "video_length",
    "num_inference_steps", "guidance_scale", "activated_loras", "loras_multipliers",
)

_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
_VIDEO_EXTENSIONS = (".mp4", ".mkv", ".mov", ".webm", ".avi")


# ------------------------------------------------------------- bundles


def _json_safe(value: Any) -> Any:
    """``value`` with whatever JSON cannot hold left out."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        found = {}
        for key, item in value.items():
            safe = _json_safe(item)
            if safe is not None or item is None:
                found[str(key)] = safe
        return found
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return None


def _attachment_path(item: Any) -> Any:
    """A Gradio file value -- a path, a dict, a tuple, a file object -- as a
    path, or the item itself (an image)."""
    if isinstance(item, (tuple, list)) and item:
        item = item[0]
    if isinstance(item, dict):
        return item.get("path") or item.get("name") or item.get("orig_name") or item.get("url")
    if isinstance(item, str) or hasattr(item, "save"):
        return item
    return getattr(item, "path", None) or getattr(item, "name", None) or item


def write_bundle(queue: list, path: str, attachment_keys=ATTACHMENT_KEYS) -> bool:
    """Write ``queue`` as WanGP's ``_save_queue_to_zip`` does: ``queue.json``
    and the tasks' media.  For a WanGP without that function; the format is
    the same, so WanGP reads either."""
    manifest = []
    files: dict[str, bytes | str] = {}
    for task in queue:
        if not isinstance(task, dict) or task.get("id") is None:
            continue
        params = dict(task.get("params") or {})
        task_id = task.get("id")
        for key in attachment_keys:
            value = params.get(key)
            if value is None:
                continue
            listed = isinstance(value, list)
            names = []
            for index, item in enumerate(value if listed else [value]):
                item = _attachment_path(item)
                if hasattr(item, "save"):                          # an image
                    buffer = io.BytesIO()
                    try:
                        item.save(buffer, "PNG")
                    except Exception:
                        continue
                    name = f"task{task_id}_{key}_{index}.png"
                    files[name] = buffer.getvalue()
                    names.append(name)
                elif isinstance(item, str) and os.path.isfile(item):
                    name = f"task{task_id}_{key}_{index}{os.path.splitext(item)[1]}"
                    files[name] = item
                    names.append(name)
            if names:
                params[key] = names if listed else names[0]
        for key in RUNTIME_KEYS:
            params.pop(key, None)
        manifest.append({"id": task_id, "params": _json_safe(params)})
    if not manifest:
        return False
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("queue.json", json.dumps(manifest, indent=1))
        for name, content in files.items():
            if isinstance(content, bytes):
                archive.writestr(name, content)
            else:
                archive.write(content, arcname=name)
    return True


def signature(params: dict) -> str:
    """One value per request: what was asked, not what the run made of it."""
    picked = {key: _json_safe(params.get(key)) for key in _SIGNATURE_KEYS}
    return hashlib.sha256(json.dumps(picked, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _output_lists(gen: dict) -> dict[str, list]:
    """Every gallery's file list in ``gen``: videos and images, audio, 3D..."""
    return {key: value for key, value in gen.items()
            if isinstance(key, str) and key.endswith("file_list") and isinstance(value, list)}


def _outputs(gen: dict) -> list[str]:
    found: list[str] = []
    for files in _output_lists(gen).values():
        found.extend(str(item) for item in list(files) if isinstance(item, str))
    return found


# ------------------------------------------------------------- history


class QueueHistory:
    """The history kept in ``folder``.

    ``save_zip(queue, path) -> bool`` writes tasks as a WanGP queue zip --
    WanGP's own ``_save_queue_to_zip`` when the plugin has it, else
    :func:`write_bundle`.  ``describe(model_type) -> str`` names a model.
    """

    def __init__(self, folder: str, save_zip: Callable[[list, str], bool] | None = None,
                 describe: Callable[[str], str] | None = None, limit: int = LIMIT,
                 attachment_keys=ATTACHMENT_KEYS) -> None:
        self.folder = folder
        #: Goes up with every change written: a page that has drawn this
        #: revision has nothing to draw again.
        self.revision = 0
        self.attachment_keys = tuple(attachment_keys)
        self.save_zip = save_zip or (lambda queue, path: write_bundle(queue, path, self.attachment_keys))
        self.describe = describe or (lambda model_type: model_type)
        self.limit = limit
        self._lock = threading.RLock()
        #: Saves run outside the list's lock; one at a time, so a task
        #: edited twice is never left with its older settings.
        self._save_lock = threading.Lock()
        self._saving = 0
        self._thumb_uris: dict[str, tuple[float, str]] = {}
        #: Media handed to WanGP by "Queue again", and when: kept a while
        #: even if its entry is forgotten, until WanGP has the task.
        self._pinned: dict[str, float] = {}
        self._entries: list[dict] = self._read()
        #: id(gen) -> {(id(task), task id): what is followed of that task}.
        self._live: dict[int, dict[tuple, dict]] = {}
        shutil.rmtree(os.path.join(folder, WORK), ignore_errors=True)
        # Whatever was in a queue when WanGP last stopped did not get to run.
        changed = False
        for entry in self._entries:
            if entry.get("status") in IN_QUEUE:
                entry["status"] = LOST
                entry["ended"] = entry.get("seen") or entry.get("added")
                changed = True
        # A history kept under a higher limit comes down to this one.
        if len(self._entries) > self.limit:
            self._trim()
            changed = True
        if changed:
            self._write()
        self._collect()

    # ----------------------------------------------------------- storage

    def _path(self, *parts: str) -> str:
        return os.path.join(self.folder, *parts)

    def task_path(self, uid: str) -> str:
        return self._path(TASKS, f"{_safe(uid)}.json")

    def _read(self) -> list[dict]:
        try:
            with open(self._path(INDEX), "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            return []
        entries = data.get("entries") if isinstance(data, dict) else None
        return [entry for entry in entries or [] if isinstance(entry, dict) and entry.get("uid")]

    def _write(self) -> None:
        self.revision += 1
        _write_json(self._path(INDEX), {"version": 1, "entries": self._entries})

    def entries(self) -> list[dict]:
        with self._lock:
            return [dict(entry) for entry in self._entries]

    def get(self, uid: str) -> dict | None:
        with self._lock:
            entry = self._entry(uid)
            return dict(entry) if entry is not None else None

    def _entry(self, uid: str) -> dict | None:
        return next((entry for entry in self._entries if entry.get("uid") == uid), None)

    # ----------------------------------------------------------- watching

    def observe(self, gen: dict, lock=None) -> bool:
        """Bring the history up to date with one session's queue: record
        tasks that entered it, follow the one running, and settle those that
        left.  True when anything changed."""
        if not isinstance(gen, dict):
            return False
        tasks = [task for task in _snapshot(gen.get("queue"), lock)
                 if isinstance(task, dict) and isinstance(task.get("params"), dict)]
        now = time.time()
        jobs: list[tuple] = []
        with self._lock:
            followed = self._live.setdefault(id(gen), {})
            active = gen.get("api_active_queue_task")
            outputs = None
            changed = False
            present = set()
            for index, task in enumerate(tasks):
                key = (id(task), task.get("id"))
                present.add(key)
                follow = followed.get(key)
                if follow is None:
                    follow = followed[key] = self._enter(task, now, jobs)
                    changed = True
                elif follow["params"] is not task["params"]:
                    # Edited in the queue: keep what it is now.
                    self._edited(follow, task, jobs)
                    changed = True
                entry = self._entry(follow["uid"])
                if entry is None:
                    continue
                entry["seen"] = now
                if index == 0 and not follow.get("head"):
                    # First in line: what it makes is what appears from now.
                    outputs = _outputs(gen) if outputs is None else outputs
                    follow["head"], follow["before"] = True, set(outputs)
                if task is active and entry.get("status") != RUNNING:
                    entry["status"], entry["started"] = RUNNING, now
                    changed = True
            for key in [key for key in followed if key not in present]:
                follow = followed.pop(key)
                entry = self._entry(follow["uid"])
                if entry is not None and entry.get("status") in IN_QUEUE:
                    outputs = _outputs(gen) if outputs is None else outputs
                    self._settle(entry, follow, gen, outputs, now, jobs)
                    changed = True
            if changed:
                self._trim()
                self._write()
        if jobs:
            self._run(jobs)
        return changed

    def release(self, gen: dict) -> None:
        """Stop following a session's queue; what it held stays as it was."""
        with self._lock:
            self._live.pop(id(gen), None)

    def _enter(self, task: dict, now: float, jobs: list) -> dict:
        params = task["params"]
        sign = signature(params)
        mark = task.get("plugin_data", {}).get(MARK) if isinstance(task.get("plugin_data"), dict) else None
        source = mark.get("from") if isinstance(mark, dict) else None
        follow = {"params": params, "before": set(), "head": False}
        # A task WanGP put back after a restart is the one it lost -- unless
        # it is that one queued again from the list.
        for entry in self._entries:
            if (entry.get("status") == LOST and entry.get("signature") == sign
                    and entry.get("task_id") == task.get("id") and entry.get("uid") != source):
                entry.update(status=QUEUED, ended=None, returned=now)
                follow["uid"] = entry["uid"]
                return follow
        uid = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
        entry = {"uid": uid, "added": now, "status": QUEUED, "task_id": task.get("id"),
                 "signature": sign, "rev": 1, "saved": False, "media": [], "thumb": ""}
        if source:
            entry["again_of"] = str(source)
        entry.update(self._fields(task))
        self._entries.insert(0, entry)
        jobs.append(("save", uid, 1, task))
        jobs.append(("thumb_task", uid, task))
        follow["uid"] = uid
        return follow

    def _edited(self, follow: dict, task: dict, jobs: list) -> None:
        follow["params"] = task["params"]
        entry = self._entry(follow["uid"])
        if entry is None:
            return
        entry.update(self._fields(task), signature=signature(task["params"]), edited=time.time(),
                     rev=int(entry.get("rev") or 0) + 1)
        jobs.append(("save", entry["uid"], entry["rev"], task))
        jobs.append(("thumb_task", entry["uid"], task))

    def _fields(self, task: dict) -> dict:
        params = task["params"]
        model_type = str(params.get("model_type") or "")
        mode = str(params.get("mode") or "")
        loras = params.get("activated_loras") or []
        return {
            "model_type": model_type,
            "model": self._name(model_type) if model_type else (mode.replace("_", " ").strip() or "Task"),
            "mode": mode,
            "prompt": str(params.get("prompt") or task.get("prompt") or ""),
            "steps": _int(params.get("num_inference_steps")),
            "length": _int(params.get("video_length")),
            "resolution": str(params.get("resolution") or ""),
            "seed": _int(params.get("seed")),
            "repeats": _int(params.get("repeat_generation")) or 1,
            "loras": len(loras) if isinstance(loras, list) else 0,
        }

    def _name(self, model_type: str) -> str:
        try:
            return str(self.describe(model_type) or model_type)
        except Exception:
            return model_type

    def _settle(self, entry: dict, follow: dict, gen: dict, outputs: list[str], now: float, jobs: list) -> None:
        """What became of a task that left the queue."""
        entry["ended"] = now
        errors = gen.get("queue_errors") if isinstance(gen.get("queue_errors"), dict) else {}
        client_id = str((follow.get("params") or {}).get("client_id") or "")
        error = errors.get(client_id) if client_id else None
        if entry.get("status") == RUNNING or follow.get("head"):
            made = [path for path in outputs if path not in follow.get("before", ())]
            made = list(dict.fromkeys(made))
            entry["outputs"] = made[-8:]
            entry["status"] = DONE if made else STOPPED
            if made and not entry.get("thumb"):
                jobs.append(("thumb_file", entry["uid"], made[0]))
        else:
            entry["status"] = REMOVED
        if error:
            message = error[0] if isinstance(error, (tuple, list)) and error else error
            aborted = bool(error[1]) if isinstance(error, (tuple, list)) and len(error) > 1 else False
            if entry["status"] != DONE:
                entry["status"] = STOPPED if aborted else FAILED
            if not aborted and str(message) != "abort":
                entry["error"] = str(message)[:300]

    def _trim(self) -> None:
        kept, dropped = [], []
        for entry in self._entries:
            (kept if len(kept) < self.limit or entry.get("status") in IN_QUEUE else dropped).append(entry)
        if dropped:
            self._entries = kept
            for entry in dropped:
                self._forget_files(entry)
            self._collect()

    # ------------------------------------------------------------ jobs

    def _run(self, jobs: list[tuple]) -> None:
        """Save tasks and make pictures, outside the list's lock: a long
        control video takes a while to copy, and the list stays usable."""
        changed = False
        for job in jobs:
            try:
                if job[0] == "save":
                    changed |= self._save_job(*job[1:])
                elif job[0] == "thumb_task":
                    changed |= self._thumb_job(job[1], _task_picture(job[2]))
                elif job[0] == "thumb_file":
                    changed |= self._thumb_job(job[1], job[2])
            except Exception as error:          # one task's files never stop the history
                print(f"[LoRA Browser] Queue history could not keep a file for {job[1]}: {error}")
        if changed:
            with self._lock:
                self._write()

    def _save_job(self, uid: str, rev: int, task: dict) -> bool:
        with self._save_lock:
            with self._lock:
                entry = self._entry(uid)
                if entry is None or entry.get("rev") != rev:
                    return False                 # forgotten, or edited again since
                self._saving += 1
            try:
                manifest, media = self._store(uid, task)
            finally:
                with self._lock:
                    self._saving -= 1
            with self._lock:
                entry = self._entry(uid)
                if entry is None:
                    _remove(self.task_path(uid))
                    return False
                if entry.get("rev") != rev:
                    return False
                entry["saved"], entry["media"], entry["tried"] = bool(manifest), media, True
                return True

    def _store(self, uid: str, task: dict) -> tuple[list, list[str]]:
        """Save ``task`` as WanGP would, then keep its media by content."""
        work = self._path(WORK)
        os.makedirs(work, exist_ok=True)
        temp = os.path.join(work, f"{_safe(uid)}-{uuid.uuid4().hex[:6]}.zip")
        try:
            try:
                saved = bool(self.save_zip([task], temp))
            except Exception as error:
                print(f"[LoRA Browser] Queue history could not save task {task.get('id')}: {error}")
                saved = False
            if not saved or not os.path.isfile(temp):
                return [], []
            manifest, media = self._absorb(temp)
        finally:
            _remove(temp)
        if manifest:
            _write_json(self.task_path(uid), manifest)
        return manifest, media

    def _absorb(self, zip_path: str) -> tuple[list, list[str]]:
        """A queue zip's ``queue.json``, its media moved into media/."""
        renamed: dict[str, str] = {}
        with zipfile.ZipFile(zip_path, "r") as archive:
            data = json.loads(archive.read("queue.json").decode("utf-8"))
            for member in archive.infolist():
                name = member.filename
                if name == "queue.json" or member.is_dir() or os.path.basename(name) != name or not name:
                    continue                     # flat zips only: no paths out of the folder
                renamed[name] = self._keep(archive, member)
        manifest = [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []
        media: list[str] = []
        for item in manifest:
            params = item.get("params")
            if not isinstance(params, dict):
                continue
            for key in self.attachment_keys:
                value = params.get(key)
                if value is None:
                    continue
                listed = isinstance(value, list)
                names = [renamed.get(name) for name in (value if listed else [value]) if isinstance(name, str)]
                names = [name for name in names if name]
                if names:
                    params[key] = names if listed else names[0]
                    media.extend(names)
                else:
                    params.pop(key, None)
        return manifest, list(dict.fromkeys(media))

    def _keep(self, archive: zipfile.ZipFile, member: zipfile.ZipInfo) -> str:
        folder = self._path(MEDIA)
        os.makedirs(folder, exist_ok=True)
        part = os.path.join(folder, f".part-{uuid.uuid4().hex[:8]}")
        digest = hashlib.sha256()
        try:
            with archive.open(member) as source, open(part, "wb") as sink:
                for block in iter(lambda: source.read(1 << 20), b""):
                    digest.update(block)
                    sink.write(block)
            extension = os.path.splitext(member.filename)[1].lower()[:10]
            name = digest.hexdigest()[:32] + extension
            target = os.path.join(folder, name)
            if os.path.isfile(target):
                _remove(part)
            else:
                os.replace(part, target)
            return name
        except BaseException:
            _remove(part)
            raise

    def _thumb_job(self, uid: str, source) -> bool:
        if source is None:
            return False
        with self._lock:
            entry = self._entry(uid)
            if entry is None:
                return False
        folder = self._path(THUMBS)
        os.makedirs(folder, exist_ok=True)
        name = _write_thumb(source, os.path.join(folder, _safe(uid)))
        if not name:
            return False
        with self._lock:
            entry = self._entry(uid)
            if entry is None:
                _remove(os.path.join(folder, name))
                return False
            if entry.get("thumb") and entry["thumb"] != name:
                _remove(os.path.join(folder, entry["thumb"]))
            entry["thumb"] = name
            self._thumb_uris.pop(uid, None)
            return True

    # ----------------------------------------------------------- actions

    def forget(self, uids) -> int:
        """Take entries out of the history, with what only they used.  One
        still in the queue stays: it would only come back."""
        wanted = set(uids)
        with self._lock:
            gone = [entry for entry in self._entries
                    if entry.get("uid") in wanted and entry.get("status") not in IN_QUEUE]
            if not gone:
                return 0
            self._entries = [entry for entry in self._entries if entry not in gone]
            for entry in gone:
                self._forget_files(entry)
            self._write()
            self._collect()
            return len(gone)

    def clear(self) -> int:
        """Forget every task that is no longer in a queue."""
        with self._lock:
            return self.forget([entry["uid"] for entry in self._entries])

    def _forget_files(self, entry: dict) -> None:
        _remove(self.task_path(entry["uid"]))
        if entry.get("thumb"):
            _remove(self._path(THUMBS, entry["thumb"]))
        self._thumb_uris.pop(entry["uid"], None)

    def _collect(self) -> None:
        """Delete media no task in the list uses any more."""
        with self._lock:
            if self._saving:
                return                           # a save may be about to use one
            used = {name for entry in self._entries for name in entry.get("media") or ()}
            now = time.time()
            self._pinned = {name: when for name, when in self._pinned.items() if now - when < PIN_SECONDS}
            used.update(self._pinned)
            folder = self._path(MEDIA)
            try:
                names = os.listdir(folder)
            except OSError:
                return
            for name in names:
                if name not in used and not name.startswith(".part-"):
                    _remove(os.path.join(folder, name))

    def _manifest(self, uid: str) -> list[dict]:
        entry = self.get(uid)
        if entry is None:
            raise LookupError("This task is no longer in the history.")
        if not entry.get("saved"):
            raise LookupError("This task's settings were not saved.")
        try:
            with open(self.task_path(uid), "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            raise LookupError("This task's settings file is missing or damaged.") from None
        tasks = [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []
        if not tasks:
            raise LookupError("This task's settings are empty.")
        return tasks

    def _media_names(self, params: dict) -> list[str]:
        names = []
        for key in self.attachment_keys:
            value = params.get(key)
            for name in value if isinstance(value, list) else [value]:
                if isinstance(name, str) and name and os.path.basename(name) == name:
                    names.append(name)
        return names

    def settings_file(self, uid: str) -> str:
        """The task as a zip WanGP's "Load Settings" reads.  The caller
        removes it once WanGP has read it."""
        tasks = self._manifest(uid)
        work = self._path(WORK)
        os.makedirs(work, exist_ok=True)
        path = os.path.join(work, f"settings-{_safe(uid)}-{uuid.uuid4().hex[:6]}.zip")
        missing = []
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
            archive.writestr("queue.json", json.dumps(tasks[:1], indent=1))
            for name in dict.fromkeys(self._media_names(tasks[0].get("params") or {})):
                source = self._path(MEDIA, name)
                if os.path.isfile(source):
                    archive.write(source, arcname=name)
                else:
                    missing.append(name)
        if missing:
            print(f"[LoRA Browser] Queue history: {len(missing)} media file(s) of {uid} are missing.")
        return path

    def queue_again(self, uid: str, task_id: int) -> list[dict]:
        """The task as WanGP takes one into its queue (``gen["inline_queue"]``),
        its media by full path, so WanGP loads them as it loads a task from
        a settings file."""
        found = []
        for offset, item in enumerate(self._manifest(uid)):
            params = dict(item.get("params") or {})
            for key in self.attachment_keys:
                value = params.get(key)
                if value is None:
                    continue
                listed = isinstance(value, list)
                paths = [self._path(MEDIA, name) for name in (value if listed else [value])
                         if isinstance(name, str) and name and os.path.basename(name) == name]
                paths = [path for path in paths if os.path.isfile(path)]
                with self._lock:
                    self._pinned.update((os.path.basename(path), time.time()) for path in paths)
                if paths:
                    params[key] = paths if listed else paths[0]
                else:
                    params.pop(key, None)
            # A new request: the run that made the original is not this one.
            params["client_id"] = ""
            found.append({"id": int(task_id) + offset, "params": params, "plugin_data": {MARK: {"from": uid}}})
        return found

    def queue_with_setup(self, uid: str, task_id: int, settings: dict, model_type: str) -> list[dict]:
        """The task's images, videos, audio and prompt, run with the setup in
        WanGP's form now -- its model, LoRAs and every other setting -- as
        WanGP takes a task into its queue (see :func:`with_setup`)."""
        tasks = self.queue_again(uid, task_id)
        for task in tasks:
            if str(task["params"].get("mode") or "").startswith("edit_"):
                raise LookupError("A post-processing task has no settings of the form's to run with.")
            task["params"] = with_setup(task["params"], settings, model_type, self.attachment_keys)
        return tasks

    def thumb_uri(self, entry: dict) -> str:
        """The entry's picture as a data URI, or ""."""
        name = entry.get("thumb") or ""
        if not name:
            return ""
        path = self._path(THUMBS, name)
        try:
            stamp = os.path.getmtime(path)
        except OSError:
            return ""
        cached = self._thumb_uris.get(entry["uid"])
        if cached and cached[0] == stamp:
            return cached[1]
        try:
            with open(path, "rb") as handle:
                payload = base64.b64encode(handle.read()).decode("ascii")
        except OSError:
            return ""
        kind = "jpeg" if name.endswith(".jpg") else "webp"
        uri = f"data:image/{kind};base64,{payload}"
        self._thumb_uris[entry["uid"]] = (stamp, uri)
        return uri


# ------------------------------------------------------------- helpers


def _write_json(path: str, data) -> None:
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    handle, temp = tempfile.mkstemp(prefix=".write-", suffix=".json", dir=folder)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as writer:
            json.dump(data, writer, indent=1)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temp, path)
    except BaseException:
        _remove(temp)
        raise


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _task_picture(task: dict):
    """What the list shows for a task: the small picture WanGP's queue shows,
    else its first image."""
    thumbs = task.get("start_image_data_base64")
    if isinstance(thumbs, list) and thumbs and isinstance(thumbs[0], str):
        return thumbs[0]
    images = task.get("start_image_data")
    if isinstance(images, list) and images and hasattr(images[0], "save"):
        return images[0]
    return None


def _write_thumb(source, stem: str) -> str:
    """Write the picture ``source`` -- a data URI, an image, an image or
    video file -- beside ``stem``; the file's name, or ""."""
    if isinstance(source, str) and source.startswith("data:image/"):
        header, _, payload = source.partition(",")
        try:
            data = base64.b64decode(payload, validate=False)
        except (binascii.Error, ValueError):
            return ""
        if ";base64" not in header or not data:
            return ""
        path = stem + ".jpg"
        try:
            from PIL import Image
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                picture = image.convert("RGB")
            picture.thumbnail((THUMB_SIZE, THUMB_SIZE))
            picture.save(path, "JPEG", quality=80)
        except Exception:
            return ""
        return os.path.basename(path)
    path = stem + ".jpg"
    try:
        from PIL import Image
        if hasattr(source, "save"):
            picture = source.convert("RGB")
        elif isinstance(source, str) and source.lower().endswith(_IMAGE_EXTENSIONS) and os.path.isfile(source):
            with Image.open(source) as image:
                image.load()
                picture = image.convert("RGB")
        elif isinstance(source, str) and source.lower().endswith(_VIDEO_EXTENSIONS) and os.path.isfile(source):
            picture = _first_frame(source)
            if picture is None:
                return ""
        else:
            return ""
        picture.thumbnail((THUMB_SIZE, THUMB_SIZE))
        picture.save(path, "JPEG", quality=80)
    except Exception:
        return ""
    return os.path.basename(path)


def _first_frame(path: str):
    try:
        import cv2
        from PIL import Image
    except ImportError:
        return None
    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            return None
        ok, frame = capture.read()
        if not ok or frame is None:
            return None
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()


def _snapshot(queue, lock) -> list:
    if not isinstance(queue, list):
        return []
    acquired = False
    if lock is not None:
        try:
            acquired = lock.acquire(timeout=0.5)
        except Exception:
            acquired = False
    try:
        return list(queue)
    finally:
        if acquired:
            lock.release()


def _safe(uid: str) -> str:
    return "".join(char for char in str(uid) if char.isalnum() or char in "-_") or "task"


def _int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


# ----------------------------------------------------------------- list

STATUS_TEXT = {
    QUEUED: ("Queued", "Waiting in WanGP's queue."),
    RUNNING: ("Running", "WanGP is running it now."),
    DONE: ("Done", "It ran and made what is listed."),
    STOPPED: ("Stopped", "It started but made nothing: aborted, or it failed."),
    REMOVED: ("Removed", "It left the queue before it ran."),
    FAILED: ("Failed", "WanGP reported an error for it."),
    LOST: ("Lost", "WanGP stopped -- closed or crashed -- while it was in the queue."),
}


def _when(timestamp) -> str:
    try:
        moment = datetime.fromtimestamp(float(timestamp))
    except (TypeError, ValueError, OSError, OverflowError):
        return ""
    today = datetime.now().date()
    if moment.date() == today:
        return moment.strftime("%H:%M")
    if moment.year == today.year:
        return f"{moment:%b} {moment.day}, {moment:%H:%M}"
    return moment.strftime("%Y-%m-%d %H:%M")


#: WanGP's queue icons, served by WanGP itself, as its queue uses them.
EDIT_ICON = "/gradio_api/file=icons/edit.svg"
REMOVE_ICON = "/gradio_api/file=icons/remove.svg"
#: "Queue again": WanGP has no icon for it; this one is drawn in the colours
#: of its edit icon and shown as its icons are, an image in the button.
REQUEUE_ICON = "data:image/svg+xml;base64," + base64.b64encode(
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
    b'<path d="M51 36A19 19 0 1 1 41.5 19.5" fill="none" stroke="#5F7D8B" stroke-width="10" stroke-linecap="round"/>'
    b'<path d="M54.5 27 L33 31 L45 9 Z" fill="#42A5F5"/></svg>').decode("ascii")


#: "Queue with current setup": WanGP's sliders, in the same colours.
SETUP_ICON = "data:image/svg+xml;base64," + base64.b64encode(
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
    b'<g stroke="#5F7D8B" stroke-width="7" stroke-linecap="round">'
    b'<path d="M8 14H56"/><path d="M8 32H56"/><path d="M8 50H56"/></g>'
    b'<g fill="#42A5F5"><circle cx="40" cy="14" r="8"/><circle cx="22" cy="32" r="8"/>'
    b'<circle cx="46" cy="50" r="8"/></g></svg>').decode("ascii")

#: What a task run with the current setup keeps of its own: what it was
#: given -- its prompt, and (with ATTACHMENT_KEYS) its images, videos and
#: audio, with the switches that say which of them it uses.  The rest is
#: the form's.
OWN_KEYS = ("prompt", "alt_prompt", "image_prompt_type", "video_prompt_type", "audio_prompt_type")


def with_setup(task: dict, settings: dict, model_type: str, attachment_keys=ATTACHMENT_KEYS) -> dict:
    """``task``'s inputs on ``settings`` (WanGP's form as it saves it):
    every attachment the task's own, or none; its prompt and input switches;
    the model, LoRAs and everything else from the form."""
    params = {key: value for key, value in dict(settings or {}).items()
              if key not in ("state", "lset_name")}
    for key in attachment_keys:
        value = task.get(key)
        # The form's own pictures are not this task's: none rather than those.
        params[key] = None if value in (None, "", []) else value
    for key in OWN_KEYS:
        if key in task:
            params[key] = task[key]
    params["model_type"] = model_type
    params["client_id"] = ""
    return params


def row_hue(task_id) -> int:
    """The pastel hue WanGP's queue gives a task, so a task keeps its colour
    from the queue to the history."""
    return int((_int(task_id) * 137.508 + 22241) % 360)


def _button(ns: str, action: str, uid: str, label: str, title: str, icon: str) -> str:
    """A button that says what it does: WanGP's icon and a word or two."""
    esc = html.escape
    return (f'<button type="button" onclick="wgpQueueHistory(\'{esc(ns)}\', \'{action}\', \'{esc(uid)}\')" '
            f'class="lbh-btn lbh-{action}" title="{esc(title)}">'
            f'<img src="{esc(icon)}" alt="" aria-hidden="true"><span>{esc(label)}</span></button>')


def details(entry: dict) -> str:
    """Model, resolution, LoRAs and seed, on one line."""
    items = [str(entry.get("model") or entry.get("model_type") or "")]
    if entry.get("resolution"):
        items.append(str(entry["resolution"]))
    if entry.get("loras"):
        items.append(f'{entry["loras"]} LoRA{"s" if entry["loras"] != 1 else ""}')
    if entry.get("seed") not in (None, 0, -1):
        items.append(f'seed {entry["seed"]}')
    return " · ".join(item for item in items if item)


def _unsaved(entry: dict) -> str:
    if entry.get("saved"):
        return ""
    return ("Its settings could not be saved." if entry.get("tried") or entry.get("status") not in IN_QUEUE
            else "Saving its settings...")


def summary(entry: dict) -> str:
    """Everything about an entry the table has no column for, for its tooltip."""
    label, meaning = STATUS_TEXT.get(str(entry.get("status") or QUEUED), (str(entry.get("status")), ""))
    lines = [f"{label}: {meaning}"]
    if entry.get("error"):
        lines.append(str(entry["error"]))
    lines.append(details(entry))
    outputs = [os.path.basename(str(path)) for path in entry.get("outputs") or []]
    if outputs:
        lines.append("Made: " + ", ".join(outputs))
    lines.append(_unsaved(entry))
    return "\n".join(line for line in lines if line)


def render(entries: list[dict], ns: str, thumbs: dict[str, str] | None = None,
           can_load: bool = True, can_queue: bool = True, live: bool = False, scheme: str = "pastel",
           can_setup: bool = False, revision: int = 0) -> str:
    """The history in WanGP's queue table, styled by WanGP's own queue rules
    (see :func:`queue_css`), its row colours included -- with each task on
    two lines: what it was, then what can be done with it, in buttons that
    say so.  Each button calls ``wgpQueueHistory(ns, action, uid)``, which
    the plugin installs."""
    esc = html.escape
    thumbs = thumbs or {}
    live = live or any(entry.get("status") in IN_QUEUE for entry in entries)
    if not entries:
        return (f'<div data-ns="{esc(ns)}" data-live="{int(live)}" data-rev="{int(revision)}" class="lbh" '
                f'style=\'text-align: center; color: grey; padding: 20px;\'>No task has entered the queue yet.</div>')
    bodies = []
    for index, entry in enumerate(entries):
        uid = str(entry.get("uid", ""))
        status = str(entry.get("status") or QUEUED)
        label = STATUS_TEXT.get(status, (status, ""))[0]
        prompt = str(entry.get("prompt") or "")
        full = esc(prompt)
        short = esc(prompt[:97]) + "..." if len(prompt) > 100 else full
        picture = thumbs.get(uid) or ""
        image = (f'<div class="hover-image"><img src="{esc(picture)}" alt="" /></div>'
                 if picture.startswith("data:image/") else "")
        saved = bool(entry.get("saved"))
        editing = str(entry.get("mode") or "").startswith("edit_")
        buttons = []
        if can_load and saved and not editing:
            buttons.append(_button(ns, "load", uid, "Load settings",
                                   "Load its settings into the form, as dropping its video would", EDIT_ICON))
        if can_queue and saved:
            buttons.append(_button(ns, "requeue", uid, "Queue again",
                                   "Add it to the end of the queue again, as it was", REQUEUE_ICON))
        if can_setup and saved and not editing:
            buttons.append(_button(
                ns, "requeue_setup", uid, "Queue with current setup",
                "Add its images, videos, audio and prompt to the queue with what is in the form now: "
                "the model, LoRAs and every other setting", SETUP_ICON))
        if status not in IN_QUEUE:
            buttons.append(_button(ns, "forget", uid, "Remove", "Remove it from the history", REMOVE_ICON))
        note = _unsaved(entry) or details(entry)
        if scheme == "pastel":
            row_class, row_style = "pastel-row", f"--item-hue: {row_hue(entry.get('task_id'))};"
        else:
            row_class, row_style = "alternating-grey-row" + (" even-row" if index % 2 == 0 else ""), ""
        bodies.append(
            f'<tbody class="lbh-entry lbh-{esc(status)}" data-uid="{esc(uid)}" title="{esc(summary(entry))}">'
            f'<tr class="{row_class} lbh-info" style="{row_style}">'
            f'<td class="center-align">{esc(label)}<div class="lbh-when">{esc(_when(entry.get("added")))}</div></td>'
            f'<td><div class="prompt-cell" title="{full}">{short}</div></td>'
            f'<td class="center-align">{_int(entry.get("length")) or ""}</td>'
            f'<td class="center-align">{_int(entry.get("steps")) or ""}</td>'
            f'<td class="center-align">{image}</td>'
            '</tr>'
            f'<tr class="{row_class} lbh-do" style="{row_style}"><td colspan="5"><div class="lbh-actions">'
            f'<span class="lbh-note">{esc(note)}</span><span class="lbh-buttons">{"".join(buttons)}</span>'
            '</div></td></tr>'
            '</tbody>')
    table = (
        '<table><thead><tr>'
        '<th style="width:8.5em;" class="center-align">Status</th>'
        '<th style="width:auto;" class="text-left">Prompt</th>'
        '<th style="width:9%;" class="center-align">Length</th>'
        '<th style="width:9%;" class="center-align">Steps</th>'
        '<th style="width:13%;" class="center-align">Start/Ref</th>'
        '</tr></thead>' + "".join(bodies) + '</table>')
    return (f'<div class="lbh" data-ns="{esc(ns)}" data-live="{int(live)}" data-rev="{int(revision)}" '
            f'style="max-height: 650px; overflow-y: auto;">{table}</div>')


#: The selector WanGP's stylesheet gives its queue table.
QUEUE_SELECTOR = "#queue_html_container"
#: Where assets/queue_history.css's copy of WanGP's rules starts.
CSS_FALLBACK_MARK = "/* --- WanGP 20.40 queue rules --- */"


def _css_blocks(text: str) -> list[tuple[str, str]]:
    """``text``'s top-level rules as (prelude, body) pairs."""
    blocks, depth, start, prelude = [], 0, 0, ""
    for index, char in enumerate(text):
        if char == "{":
            if depth == 0:
                prelude, start = text[start:index].strip(), index + 1
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                blocks.append((prelude, text[start:index]))
                start = index + 1
            elif depth < 0:
                return blocks                    # unbalanced: keep what was read
    return blocks


def queue_css(stylesheet: str, target: str) -> str:
    """WanGP's rules for its queue table, from its own stylesheet, aimed at
    ``target`` instead: the history looks the way the queue looks, in every
    theme, and follows WanGP when that changes."""
    text = re.sub(r"/\*.*?\*/", "", stylesheet or "", flags=re.S)
    found = []
    for prelude, body in _css_blocks(text):
        if prelude.startswith("@media") or prelude.startswith("@supports"):
            inner = queue_css(body, target)
            if inner:
                found.append(f"{prelude} {{\n{inner}\n}}")
        elif QUEUE_SELECTOR in prelude and not prelude.startswith("@"):
            found.append(f"{prelude.replace(QUEUE_SELECTOR, target)} {{{body}}}")
    return "\n".join(found)
