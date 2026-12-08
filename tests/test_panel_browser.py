"""The panel driven in a real browser, against the real Python bridge.

Everything below the DOM is already covered by the other suites.  What only a
browser can answer is whether the rules survive contact with layout and pointer
events: that the grid really stops at three rows, that a tile's Inspector button
does not toggle the LoRA underneath it, that an imported 0.71 is still 0.71
after rendering, and that setting a phase's steps ends up as the multiplier
WanGP will actually be given.

Skipped unless Playwright and a Chromium build are both present, the same way
the thumbnail tests skip without Pillow.
"""

import json
import os
import shutil
import socket
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import unquote

import pytest

sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

from . import test_plugin_bridge as bridge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTANCE = "browsertest"
NS = "wgp-lora-browser-browsertest"

#: Enough LoRAs that the grid needs more than the three rows it may show.
LORAS = [f"lora_{index:02d}.safetensors" for index in range(1, 41)]
MODEL_DEF = {"guidance_max_phases": 2, "lora_multiplier_phases": 2}
STATE = {"model_type": "browser_model", "loras": list(LORAS)}

#: A simple token with values the slider cannot represent, a two-phase
#: schedule, and a branch token that must stay read-only.
START = {
    "selected": ["lora_01.safetensors", "lora_02.safetensors", "lora_03.safetensors"],
    "multipliers": "0.71;1.23 1,0.8,0.4,0;0.7,0.5,0.2,0 0.5:0.9",
}

#: What the step counter says, so slot counts can be checked against it.
STEPS = 30

IDS = {
    "__INST__": INSTANCE,
    "__NS__": NS,
    "__ROOT__": "lb_root_b",
    "__PAYLOAD_ID__": "lb_payload_b",
    "__ACTION_ID__": "lb_action_b",
    "__ACTION_BTN__": "lb_action_btn_b",
    "__THUMB_REQ_ID__": "lb_thumb_req_b",
    "__THUMB_BTN__": "lb_thumb_btn_b",
    "__THUMB_RES_ID__": "lb_thumb_res_b",
    "__REFRESH_BTN__": "lb_refresh_btn_b",
    "__NATIVE_CHOICES__": "lb_native_choices_b",
    "__NATIVE_MULTIPLIERS__": "lb_native_multipliers_b",
}

# Gradio's job, reduced to what the panel actually depends on: hidden text
# fields for the payload and the action, a button that submits the action, and
# the callback that pushes the answer back in.
PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>panel</title><style>
body { margin:0; font-family:system-ui,sans-serif; background:#111216; color:#ececf1; font-size:13px;
  --border-color-primary:#3a3c42; --input-background-fill:#222328; --background-fill-primary:#18191d;
  --background-fill-secondary:#1d1e23; --body-text-color:#ececf1; --body-text-color-subdued:#a8abb2;
  --color-accent:#4c8dff; --button-secondary-background-fill:#222328;
  --button-secondary-text-color:#ececf1; --input-text-color:#ececf1; }
.wrap { max-width:1180px; margin:16px auto; padding:0 12px; }
.bridge { position:absolute; left:-9999px; }
__CSS__
</style></head><body><div class="wrap">
<div id="__ROOT__"></div>
<div class="bridge">
  <div id="__PAYLOAD_ID__"><textarea></textarea></div>
  <div id="__ACTION_ID__"><textarea></textarea></div>
  <div id="__ACTION_BTN__"><button type="button"></button></div>
  <div id="__THUMB_REQ_ID__"><textarea></textarea></div>
  <div id="__THUMB_BTN__"><button type="button"></button></div>
  <div id="__THUMB_RES_ID__"><textarea></textarea></div>
  <div id="__REFRESH_BTN__"><button type="button"></button></div>
  <div id="__NATIVE_CHOICES__" class="block"><select multiple></select></div>
  <div id="__NATIVE_MULTIPLIERS__" class="block"><textarea></textarea></div>
  <!-- WanGP's two prompt boxes, as Gradio 5 draws them: the plain one shown,
       its wizard's hidden ("hidden" on the block and its form). -->
  <div class="form"><div id="wangp-prompt-advanced" class="block"><label><textarea></textarea></label></div></div>
  <div class="form hidden"><div id="wangp-prompt-wizard" class="block hidden"><label><textarea></textarea></label></div></div>
</div></div>
<script>
(function () {
  var action = document.querySelector("#__ACTION_ID__ textarea");
  var payload = document.querySelector("#__PAYLOAD_ID__ textarea");
  function push(text) {
    payload.value = text;
    var api = window.wgpLoraBrowser && window.wgpLoraBrowser["__INST__"];
    if (api) { api.apply(text); }
  }
  window.__push = push;
  document.querySelector("#__ACTION_BTN__ button").addEventListener("click", function () {
    fetch("/act", { method: "POST", body: action.value })
      .then(function (response) { return response.json(); })
      .then(function (data) { window.__native = data.multipliers; push(data.payload); });
  });
  // The media bridge as Gradio runs it: the request reaches the plugin's real
  // handler, and the reply only reaches the panel when its text differs from
  // the last one -- a Textbox raises no change event for an identical value.
  var mediaReq = document.querySelector("#__THUMB_REQ_ID__ textarea");
  var mediaRes = document.querySelector("#__THUMB_RES_ID__ textarea");
  document.querySelector("#__THUMB_BTN__ button").addEventListener("click", function () {
    fetch("/media", { method: "POST", body: mediaReq.value })
      .then(function (response) { return response.text(); })
      .then(function (text) {
        if (text === mediaRes.value) { return; }
        mediaRes.value = text;
        var api = window.wgpLoraBrowser && window.wgpLoraBrowser["__INST__"];
        if (api) { api.applyMedia(text); }
      });
  });
})();
</script>
<script>__SCRIPT__</script>
<script>
fetch("/payload").then(function (r) { return r.json(); }).then(function (data) {
  window.__native = data.multipliers;
  window.__push(data.payload);
});
</script></body></html>"""


def _asset(name):
    with open(os.path.join(ROOT, "assets", name), encoding="utf-8") as handle:
        return handle.read()


class _Host:
    """The plugin plus the native state a browser session mutates.

    The active LoRAs start in Cards, where every row's editor is open, which
    is what most of these tests drive; the list view's tests ask for "list".
    """

    def __init__(self, tmp_path, view="cards", state=None):
        module = bridge._load_plugin_module()
        self.plugin = module.LoraBrowserPlugin()
        self.plugin.server_config_filename = str(tmp_path / "wgp_config.json")
        self.plugin.get_state_model_type = lambda state: state.get("model_type", "")
        self.plugin.get_model_def = lambda model_type: MODEL_DEF
        self.plugin.get_lora_dir = lambda model_type: str(tmp_path / "loras")
        self.plugin._init_stores()
        self.plugin._metadata.set_stack_view(view)
        self.state = state or STATE
        self.selected = list(START["selected"])
        self.multipliers = START["multipliers"]
        self.steps = STEPS
        #: WanGP's prompt, as the compare view's Apply sets it.
        self.prompt = ""
        #: Guidance phases, as WanGP's own dropdown would report them. Step
        #: schedules exist only at 1, so that is where this starts; the tests
        #: about more phases switch and switch back.
        self.guidance = 1

    def payload(self):
        return self.plugin._build_payload(
            self.plugin._instance(INSTANCE), self.state, self.selected, self.multipliers,
            self.guidance, self.steps,
        )

    def act(self, action_json):
        instance = self.plugin._instance(INSTANCE)
        choices, mults, text = self.plugin._apply_action(
            instance, action_json, self.state, self.selected,
            self.multipliers, self.guidance, self.steps,
        )
        if isinstance(choices, dict) and "value" in choices:
            self.selected = list(choices["value"])
        if isinstance(mults, dict) and "value" in mults:
            self.multipliers = mults["value"]
        # WanGP's prompt box and its wizard's trigger, as the action's outputs.
        prompt = self.plugin._prompt_updates(instance, self.state, 2)[0]
        if "value" in prompt:
            self.prompt = prompt["value"]
        return text

    def media(self, request_json):
        return self.plugin._serve_media(self.plugin._instance(INSTANCE), request_json, self.state)


def _serve(host):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, content_type="application/json"):
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith("/steps"):
                host.steps = int(self.path.rsplit("=", 1)[-1])
                self._send(json.dumps({"steps": host.steps}))
                return
            if self.path.startswith("/guidance"):
                host.guidance = int(self.path.rsplit("=", 1)[-1])
                self._send(json.dumps({"guidance": host.guidance}))
                return
            if self.path.startswith("/multipliers"):
                host.multipliers = unquote(self.path.split("v=", 1)[-1])
                self._send(json.dumps({"multipliers": host.multipliers}))
                return
            if self.path == "/":
                page = PAGE.replace("__CSS__", _asset("lora_browser.css").replace("__NS__", NS))
                page = page.replace("__SCRIPT__", _asset("lora_browser.js"))
                for key, value in IDS.items():
                    page = page.replace(key, value)
                self._send(page, "text/html; charset=utf-8")
                return
            if self.path == "/payload":
                self._send(json.dumps({"payload": host.payload(), "multipliers": host.multipliers}))
                return
            if self.path.startswith("/gradio_api/file="):
                # Gradio's file route: a file inside an allowed folder, or 403.
                wanted = os.path.realpath(unquote(self.path.split("=", 1)[1].split("?")[0]))
                allowed = getattr(host, "served_root", "")
                if allowed and wanted.startswith(os.path.realpath(allowed) + os.sep) and os.path.isfile(wanted):
                    with open(wanted, "rb") as handle:
                        data = handle.read()
                    # Byte ranges, as Gradio's FileResponse serves them: what
                    # lets a video seek before it has all been read.
                    first, last = 0, len(data) - 1
                    asked = self.headers.get("Range", "")
                    if asked.startswith("bytes=") and "-" in asked:
                        start, _, end = asked[6:].partition("-")
                        first = int(start or 0)
                        last = min(last, int(end)) if end else last
                    self.send_response(206 if asked else 200)
                    self.send_header("Content-Type", "video/webm" if wanted.endswith(".webm") else "application/octet-stream")
                    self.send_header("Accept-Ranges", "bytes")
                    # Each test sees the files as they are now.
                    self.send_header("Cache-Control", "no-store")
                    if asked:
                        self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
                    self.send_header("Content-Length", str(last - first + 1))
                    self.end_headers()
                    try:
                        self.wfile.write(data[first:last + 1])
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                self.send_response(403)
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")
            if self.path == "/media":
                self._send(host.media(body))
                return
            text = host.act(body)
            self._send(json.dumps({"payload": text, "multipliers": host.multipliers}))

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = HTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{port}/"


def _chromium():
    """Playwright's own build, or the one this image ships."""
    candidates = [
        os.environ.get("CHROMIUM_PATH", ""),
        "/opt/pw-browsers/chromium-1194/chrome-linux/chrome",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    root = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "")
    if root and os.path.isdir(root):
        for entry in sorted(os.listdir(root)):
            for folder in ("chrome-linux", "chrome-linux64"):
                path = os.path.join(root, entry, folder, "chrome")
                if entry.startswith("chromium-") and os.path.exists(path):
                    return path
    return ""


@pytest.fixture(scope="module")
def chromium():
    """One browser for the module: Playwright's sync API allows a single
    session per thread, so every panel opens a page in this one."""
    executable = _chromium()
    if not executable:
        pytest.skip("no Chromium build available for Playwright")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=executable, args=["--no-sandbox"])
        yield browser
        browser.close()


@contextmanager
def _open_panel(browser, host):
    """A page on the harness, serving ``host``."""
    server, url = _serve(host)
    page = browser.new_page(viewport={"width": 1100, "height": 1000})
    problems = []
    page.on("console", lambda msg: problems.append(msg.text)
            if msg.type == "error" and "favicon" not in msg.text and "404" not in msg.text
            else None)
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("dialog", lambda dialog: dialog.accept())
    try:
        page.goto(url)
        page.wait_for_selector(".lb-row, .lb-li", timeout=15000)
        page.wait_for_timeout(400)
        yield page, host, problems
    finally:
        page.close()
        server.shutdown()


@pytest.fixture(scope="module")
def panel(chromium, tmp_path_factory):
    with _open_panel(chromium, _Host(tmp_path_factory.mktemp("browser"))) as opened:
        yield opened


#: LTX-2.3 Distilled as WanGP's get_model_def describes it: two phases at most,
#: and they are the pipeline's stages.
LTX_MODEL_DEF = {
    "architecture": "ltx2_22B", "ltx2_pipeline": "distilled", "guidance_max_phases": 2,
    "visible_phases": 0, "lock_inference_steps": True, "ltx2_22B_class": True,
}


#: MiniMax H3 as its handler defines it: its phase 2 is a pass of its own, so
#: both phases are stages and phase 1 is the same full run in either mode.
H3_MODEL_DEF = {
    "guidance_max_phases": 2, "lora_multiplier_phases": 2, "phase_2_spatial_tiling": True,
    "inference_steps2": True,
}


@pytest.fixture(scope="module")
def h3_panel(chromium, tmp_path_factory):
    """The reported setup: H3 in One Phase, a four-step run, phase 1 scheduled."""
    host = _Host(tmp_path_factory.mktemp("browser-h3"))
    host.plugin.get_model_def = lambda model_type: H3_MODEL_DEF
    host.steps, host.guidance = 4, 1
    host.selected = ["lora_01.safetensors", "lora_02.safetensors"]
    host.multipliers = "0,-2,0,0;1 0.7;0.5"
    with _open_panel(chromium, host) as opened:
        yield opened


@pytest.fixture(scope="module")
def off_panel(chromium, tmp_path_factory):
    """Three LoRAs, the middle one scheduled, for switching them off and on."""
    host = _Host(tmp_path_factory.mktemp("browser-off"))
    host.steps = 4
    host.selected = ["lora_01.safetensors", "lora_02.safetensors", "lora_03.safetensors"]
    host.multipliers = "0.7;0.7 1,1,0,0;0.5 0.4;0.4"
    with _open_panel(chromium, host) as opened:
        yield opened


@pytest.fixture(scope="module")
def ltx_panel(chromium, tmp_path_factory):
    """The same harness on LTX-2.3 Distilled, in WanGP's default Two Phases."""
    host = _Host(tmp_path_factory.mktemp("browser-ltx"))
    host.plugin.get_model_def = lambda model_type: LTX_MODEL_DEF
    host.steps, host.guidance = 8, 2
    host.multipliers = "1;1 1;1 0.5:0.9"
    with _open_panel(chromium, host) as opened:
        yield opened


def native(page):
    return page.evaluate("window.__native")


def settle(page, ms=500):
    page.wait_for_timeout(ms)


def schedule_of(page, lora_id, phase=0):
    """The schedule the panel is currently showing, as the payload gave it."""
    return page.evaluate(
        """(args) => window.wgpLoraBrowser[args.instance].state.rows
             .find(r => r.id === args.id).phase_schedules[args.phase]""",
        {"instance": INSTANCE, "id": lora_id, "phase": phase},
    )


def repaint(page, ms=1800):
    """Push a fresh payload, as any WanGP change event would."""
    page.evaluate("""() => fetch('/payload').then(r => r.json()).then(d => {
        window.__native = d.multipliers; window.__push(d.payload); })""")
    settle(page, ms)


def set_guidance(page, count):
    """Move WanGP's guidance-phase dropdown."""
    page.evaluate("(n) => fetch('/guidance?n=' + n)", count)
    settle(page, 250)
    repaint(page)


def set_steps(page, count):
    """Move WanGP's step counter, then push a payload as its change event does."""
    page.evaluate("(n) => fetch('/steps?n=' + n)", count)
    settle(page, 250)
    repaint(page)


def set_token(page, position, token):
    """Write one LoRA's multiplier the way a preset or a hand edit would."""
    tokens = native(page).split()
    tokens[position] = token
    page.evaluate(
        "(v) => fetch('/multipliers?v=' + encodeURIComponent(v))", " ".join(tokens)
    )
    settle(page, 250)
    repaint(page)


def bars(row):
    return row.locator(".lb-bars .lb-bar")


def bar_values(row):
    """What each step's bar says it is worth, as WanGP's token spells it."""
    return row.locator(".lb-bars .lb-bar").evaluate_all("bars => bars.map(bar => bar.dataset.value)")


def picked(row):
    return row.locator(".lb-bars .lb-bar-on").evaluate_all("bars => bars.map(bar => bar.dataset.step)")


def per_step(row):
    """Whether the phase the row shows runs per step."""
    return row.locator("button.lb-kind-steps").first.get_attribute("aria-checked") == "true"


def set_kind(page, row, steps):
    """One strength or Per step, for the phase the row shows."""
    if per_step(row) != steps:
        row.locator("button.lb-kind-steps" if steps else "button.lb-kind-flat").first.click()
        settle(page, 900)


def pick(page, row, step):
    """Select ``step`` (1-based), and so no other: a tap on its bar."""
    row.locator(f'.lb-bar[data-step="{step}"]').click()
    settle(page, 150)


def bar_mode(page, row, mode):
    """Tap or Drag, for every editor."""
    row.locator(f"button.lb-bar-mode-{mode}").first.click()
    settle(page, 200)


def set_pull(page, row, percent):
    """How much the other steps follow a dragged one."""
    row.locator(".lb-pull input[type=range]").first.evaluate(
        "(input, v) => { input.value = String(v); input.dispatchEvent(new Event('input', {bubbles: true})); }",
        percent,
    )


def drag_bar(page, row, step, pixels):
    """Hold a bar and drag it up (positive) or down by ``pixels``, in small
    moves; the caller lets go."""
    row.locator(".lb-bars").scroll_into_view_if_needed()
    box = row.locator(f'.lb-bar[data-step="{step}"]').bounding_box()
    x, y = round(box["x"] + box["width"] / 2), round(box["y"] + box["height"] / 2)
    pixels = round(pixels)
    page.mouse.move(x, y)
    page.mouse.down()
    # Past the few pixels a tap may wobble, in one move: the drag counts from there.
    lift = -5 if pixels >= 0 else 5
    page.mouse.move(x, y + lift)
    page.mouse.move(x, y + lift - pixels, steps=12)


def unit(row, step=1):
    """How many pixels a strength of 1 is on a bar."""
    return row.locator(f'.lb-bar[data-step="{step}"] .lb-bar-up').bounding_box()["height"]


def type_value(page, row, value, ms=1300):
    """Type a value for the selected steps, as a person would."""
    number = row.locator(".lb-weight-steps input.lb-number")
    number.fill(str(value))
    number.press("Enter")
    settle(page, ms)


def select_phase(page, row, index):
    """These tests share one page, so never inherit whichever chip was left on."""
    chips = row.locator(".lb-phase-strip .lb-chip")
    if chips.count() > index:
        chips.nth(index).click()
        settle(page, 500)


class TestPanelInTheBrowser:
    def test_the_grid_shows_exactly_three_rows_and_scrolls(self, panel):
        page, _, _ = panel
        measured = page.evaluate("""() => {
          const grid = document.querySelector('.lb-grid');
          const wrap = document.querySelector('.lb-grid-wrap');
          const tiles = grid.querySelectorAll('.lb-tile');
          const gs = getComputedStyle(grid), ws = getComputedStyle(wrap);
          const cols = gs.gridTemplateColumns.split(' ').filter(Boolean).length;
          return {
            rows: Math.ceil(tiles.length / cols),
            expected: 3 * tiles[0].getBoundingClientRect().height + 2 * parseFloat(gs.rowGap)
              + parseFloat(ws.paddingTop) + parseFloat(ws.paddingBottom)
              + parseFloat(ws.borderTopWidth) + parseFloat(ws.borderBottomWidth),
            height: wrap.getBoundingClientRect().height,
            scrollHeight: wrap.scrollHeight,
          };
        }""")
        assert measured["rows"] > 3
        assert abs(measured["height"] - measured["expected"]) < 1.5
        assert measured["scrollHeight"] > measured["height"] + 10

    def test_the_tile_inspector_opens_without_toggling_the_lora(self, panel):
        page, _, _ = panel
        before = native(page)
        page.locator(".lb-tile").first.locator("button.lb-tile-inspect").click()
        settle(page)
        assert page.locator(".lb-modal-overlay").count() == 1
        assert native(page) == before

        # The flyout is still the near-full-page view it was.
        box = page.locator(".lb-modal").bounding_box()
        assert box["width"] > 900 and box["height"] > 700
        page.keyboard.press("Escape")
        settle(page, 200)

    def test_reopening_the_inspector_is_answered_at_once(self, panel):
        """A LoRA with no catalogue gets the same Inspect reply every time, and
        preview-less thumbnail batches all reply alike. Gradio drops a reply
        whose text equals the last one, so without the echoed sequence number
        the view sat on "Loading..." until the 30 s timeout, then claimed the
        LoRA could not be read."""
        page, _, _ = panel
        inspect = page.locator(".lb-tile").first.locator("button.lb-tile-inspect")
        for _ in range(2):
            inspect.click()
            page.wait_for_selector(".lb-modal .lb-fetch-btn", timeout=5000)
            assert page.locator(".lb-modal-title").inner_text() != "Loading..."
            page.keyboard.press("Escape")
            settle(page, 200)

    def test_imported_values_survive_rendering(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_01.safetensors"]')
        assert row.locator(".lb-weight-main input[type=number]").input_value() == "0.71"
        # The slider cannot say 0.71, so it shows the nearest grid stop and the
        # token keeps the exact value.
        assert row.locator(".lb-weight-main input[type=range]").input_value() == "0.7"
        assert native(page).split()[0] == "0.71;1.23"

    def test_a_value_outside_the_slider_range_is_kept(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_01.safetensors"]')
        number = row.locator(".lb-weight-main input[type=number]")
        number.fill("1.23")
        number.press("Enter")
        settle(page, 1200)

        # The slider pins at its maximum and the exact value stays in the token.
        assert number.input_value() == "1.23"
        assert row.locator(".lb-weight-main input[type=range]").input_value() == "1"
        assert native(page).split()[0].split(";")[0] == "1.23"

        number.fill("0.71")
        number.press("Enter")
        settle(page, 1200)

    def test_the_three_weight_controls_have_three_semantics(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_01.safetensors"]')
        number = row.locator(".lb-weight-main input[type=number]")

        # One Phase guidance, so these act on phase 1; phase 2 rides along in
        # the token untouched.
        row.locator(".lb-weight-main button.lb-step").nth(1).click()
        settle(page)
        assert native(page).split()[0] == "0.72;1.23"

        number.fill("0.855")
        number.press("Enter")
        settle(page)
        assert native(page).split()[0] == "0.855;1.23"

        slider = row.locator(".lb-weight-main input[type=range]")
        slider.click()
        slider.press("ArrowRight")
        settle(page)
        value = float(native(page).split()[0].split(";")[0])
        assert round(value * 100) % 5 == 0

    def test_each_phase_is_one_strength_or_per_step(self, panel):
        page, _, _ = panel
        assert page.evaluate(
            "() => window.wgpLoraBrowser['%s'].state.schedulingEnabled" % INSTANCE
        ) is True
        plain = page.locator('.lb-row[data-id="lora_01.safetensors"]')
        stepped = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        for row, steps in ((plain, False), (stepped, True)):
            seg = row.locator(".lb-kind-seg")
            assert seg.get_attribute("role") == "radiogroup"
            labels = [text.replace("∿", "").strip() for text in seg.locator("button").all_inner_texts()]
            assert labels == ["One strength", "Per step"]
            assert per_step(row) is steps
        # One or the other: a phase run per step has no one-strength scrubber,
        # and a phase at one strength has no bars.
        assert plain.locator(".lb-bars").count() == 0
        assert plain.locator(".lb-weight-main input[type=range]").count() == 1
        assert stepped.locator(".lb-weight-main").count() == 0
        assert stepped.locator("input[type=range]").count() == 1
        # Scheduling needs One Phase, so there are no phase chips to pick from.
        assert stepped.locator(".lb-phase-strip").count() == 0

    def test_a_per_step_phase_shows_a_bar_for_every_step(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        before = native(page)
        assert schedule_of(page, "lora_02.safetensors")["slots"] == STEPS
        assert bars(row).count() == STEPS
        # Each bar says what WanGP is given for its step.
        assert bar_values(row) == native(page).split()[1].split(";")[0].split(",")
        # A long run numbers every fifth step, and its ends.
        numbered = row.locator(".lb-bar:not(.lb-bar-quiet) .lb-bar-n").all_inner_texts()
        assert numbered == ["1", "5", "10", "15", "20", "25", "30"]
        # Looking changes nothing; nothing is selected, so nothing can be set.
        assert native(page) == before
        assert picked(row) == []
        assert row.locator(".lb-weight-steps input[type=range]").is_disabled()

    def test_a_tap_selects_that_step_and_no_other(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        token = native(page).split()[1]
        before, hidden = token.split(";")[0].split(","), token.split(";")[1]
        assert row.locator("button.lb-bar-mode-tap").get_attribute("aria-checked") == "true"
        assert row.locator(".lb-pull").count() == 0
        assert row.locator(".lb-steps-picked").inner_text() == "Tap a step to select it."

        pick(page, row, 3)
        assert picked(row) == ["3"]
        # Another tap moves the selection: the step before is let go.
        pick(page, row, 4)
        assert picked(row) == ["4"]
        assert row.locator(".lb-steps-picked").inner_text() == "Step 4 selected."
        # Tapping it again keeps it.
        pick(page, row, 4)
        assert picked(row) == ["4"]
        # Nothing else is offered for picking several.
        assert row.locator("button.lb-pick-all, button.lb-pick-none").count() == 0

        type_value(page, row, 0.33)
        token = native(page).split()[1]
        after = token.split(";")[0].split(",")
        assert after[3] == "0.33"
        assert after[:3] + after[4:] == before[:3] + before[4:]
        # The phase this guidance mode hides is untouched.
        assert token.split(";")[1] == hidden
        assert bar_values(row)[3] == "0.33"
        assert row.locator(".lb-weight-steps input.lb-number").input_value() == "0.33"

    def test_a_sideways_drag_in_tap_selects_no_more_than_one(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        before = native(page)
        row.locator(".lb-bars").scroll_into_view_if_needed()
        first = row.locator('.lb-bar[data-step="5"]').bounding_box()
        last = row.locator('.lb-bar[data-step="9"]').bounding_box()
        page.mouse.move(first["x"] + first["width"] / 2, first["y"] + first["height"] / 2)
        page.mouse.down()
        page.mouse.move(last["x"] + last["width"] / 2, last["y"] + last["height"] / 2, steps=12)
        page.mouse.up()
        settle(page, 300)
        assert len(picked(row)) <= 1
        assert native(page) == before

    def test_minus_and_plus_move_the_selected_step(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        pick(page, row, 6)
        before = native(page).split()[1].split(";")[0].split(",")
        row.locator(".lb-weight-steps button.lb-down").click()
        settle(page, 1300)
        after = native(page).split()[1].split(";")[0].split(",")
        assert after[5] == "%g" % round(float(before[5]) - 0.01, 4)
        assert after[:5] + after[6:] == before[:5] + before[6:]

    def test_drag_sets_a_step_live_and_alone_at_0_percent(self, panel):
        page, _, problems = panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        set_token(page, 1, ",".join(["0.5"] * STEPS) + ";" + native(page).split()[1].split(";")[1])
        try:
            bar_mode(page, row, "drag")
            assert row.locator("button.lb-bar-mode-drag").get_attribute("aria-checked") == "true"
            assert "Drag a step up or down" in row.locator(".lb-bars").get_attribute("aria-label")
            set_pull(page, row, 0)
            assert row.locator(".lb-pull-value").inner_text() == "0%"

            drag_bar(page, row, 10, unit(row, 10) * 0.25)
            # Live: the bar and the field follow the pointer before it lets go.
            live = bar_values(row)
            assert live[9] == "0.75"
            assert row.locator(".lb-weight-steps input.lb-number").input_value() == "0.75"
            assert row.locator(".lb-steps-picked").inner_text() == "Step 10 selected."
            page.mouse.up()
            settle(page, 1300)
            values = native(page).split()[1].split(";")[0].split(",")
            assert values[9] == "0.75"
            assert values[:9] + values[10:] == ["0.5"] * (STEPS - 1)
            assert picked(row) == ["10"]
            assert row.locator(".lb-steps-picked").inner_text() == "Step 10 selected."
            assert problems == []
        finally:
            bar_mode(page, row, "tap")

    def test_drag_pulls_the_other_steps_by_the_weight(self, panel):
        page, _, problems = panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        set_token(page, 1, ",".join(["0.2"] * STEPS) + ";" + native(page).split()[1].split(";")[1])
        try:
            bar_mode(page, row, "drag")
            set_pull(page, row, 50)
            drag_bar(page, row, 10, unit(row, 10) * 0.4)
            page.mouse.up()
            settle(page, 1300)
            values = [float(v) for v in native(page).split()[1].split(";")[0].split(",")]
            # The step dragged by 0.4, the next ones by half as much each time.
            assert values[9] == pytest.approx(0.6, abs=0.011)
            assert values[8] == values[10] == pytest.approx(0.4, abs=0.011)
            assert values[7] == values[11] == pytest.approx(0.3, abs=0.011)
            assert values[6] == values[12] == pytest.approx(0.25, abs=0.011)
            # Far away, nothing.
            assert values[0] == values[-1] == 0.2

            # 100%: every step by as much -- and never past the slider's 1.
            set_pull(page, row, 100)
            drag_bar(page, row, 1, unit(row, 1) * 0.6)
            page.mouse.up()
            settle(page, 1300)
            moved = [float(v) for v in native(page).split()[1].split(";")[0].split(",")]
            assert moved[0] == pytest.approx(0.8, abs=0.011)
            assert moved[-1] == pytest.approx(0.8, abs=0.011)
            assert moved[9] == 1
            assert max(moved) == 1
            # The weight is kept for the next visit.
            assert page.evaluate("JSON.parse(localStorage.getItem('lb-bar-drag')).pull") == 1
            assert problems == []
        finally:
            set_pull(page, row, 50)
            bar_mode(page, row, "tap")

    def test_a_tap_in_drag_selects_and_changes_nothing(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        try:
            bar_mode(page, row, "drag")
            before = native(page)
            row.locator('.lb-bar[data-step="7"]').click()
            settle(page, 800)
            assert picked(row) == ["7"]
            assert native(page) == before
            # The page does not scroll under a finger on the bars here.
            assert row.locator(".lb-bars").evaluate("s => getComputedStyle(s).touchAction") == "none"
        finally:
            bar_mode(page, row, "tap")
        assert row.locator(".lb-bars").evaluate("s => getComputedStyle(s).touchAction") != "none"

    def test_a_step_takes_a_value_the_slider_cannot_show(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        pick(page, row, 1)
        type_value(page, row, -2)
        assert native(page).split()[1].split(",")[0] == "-2"
        bar = row.locator('.lb-bar[data-step="1"]')
        # Under the zero line, and capped: it is past -1.
        assert "lb-bar-under" in bar.get_attribute("class")
        assert bar.locator(".lb-bar-value").inner_text() == "−2"
        assert bar.locator(".lb-bar-down i").evaluate("i => i.getBoundingClientRect().height") > 10
        # The slider stays 0..1; the number holds the truth and says so.
        assert row.locator(".lb-weight-steps input[type=range]").input_value() == "0"
        note = row.locator(".lb-range-note")
        assert note.is_visible() and "−2" in note.inner_text()

        type_value(page, row, 1.5)
        assert "lb-bar-over" in bar.get_attribute("class")
        type_value(page, row, 1)
        assert not row.locator(".lb-range-note").is_visible()
        assert "lb-bar-odd" not in bar.get_attribute("class")

    def test_one_strength_puts_the_steps_aside_and_per_step_brings_them_back(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        stepped = native(page).split()[1]
        set_kind(page, row, False)
        token = native(page).split()[1]
        assert "," not in token.split(";")[0]
        assert token.split(";")[1] == stepped.split(";")[1]
        assert row.locator(".lb-bars").count() == 0
        assert row.locator(".lb-weight-main input[type=range]").count() == 1
        assert "brings back" in row.locator(".lb-kind-seg").get_attribute("title")

        set_kind(page, row, True)
        assert native(page).split()[1] == stepped
        assert bars(row).count() == STEPS

    def test_the_bars_never_scroll(self, panel):
        """Every step is in view at whatever width the panel is given."""
        page, _, _ = panel
        for width in (1100, 700, 400):
            page.set_viewport_size({"width": width, "height": 1000})
            settle(page, 400)
            sizes = page.evaluate("""() => {
              const strip = document.querySelector('.lb-row[data-id="lora_02.safetensors"] .lb-bars');
              return {scroll: strip.scrollWidth, client: strip.clientWidth,
                      last: strip.lastElementChild.getBoundingClientRect().right,
                      edge: strip.getBoundingClientRect().right};
            }""")
            assert sizes["scroll"] <= sizes["client"], (width, sizes)
            assert sizes["last"] <= sizes["edge"] + 0.5, (width, sizes)
        page.set_viewport_size({"width": 1100, "height": 1000})
        settle(page, 400)

    def test_full_screen_is_the_same_editor_with_room(self, panel):
        page, _, _ = panel
        # The panel's row, not the sheet's copy of it.
        row = page.locator('.lb-rows .lb-row[data-id="lora_02.safetensors"]')
        before = native(page)
        inline = row.locator(".lb-bars").bounding_box()

        try:
            row.locator(".lb-row-top button.lb-full").click()
            settle(page, 600)
            sheet = page.locator(".lb-sheet")
            assert sheet.count() == 1
            assert sheet.get_attribute("aria-modal") == "true"
            assert native(page) == before        # opening it is a view change
            # The page behind keeps still while it is open.
            assert page.evaluate("document.documentElement.classList.contains('lb-scroll-locked')")
            # The panel keeps the LoRA's place, and says where it went.
            assert row.locator(".lb-full-note").count() == 1
            assert row.locator(".lb-bars").count() == 0

            # As wide as the row's, and taller.
            box = sheet.locator(".lb-bars").bounding_box()
            assert box["width"] >= inline["width"] - 8
            assert box["height"] > inline["height"]
            # The way back is in its header; the tools are the rest.
            assert sheet.locator(".lb-sheet-head button.lb-full").inner_text().strip() == "Exit full screen"
            assert sheet.locator(".lb-toolbar-row button").all_inner_texts() == ["Inspect", "Remove"]

            # It is live: an edit here reaches WanGP like any other.
            sheet.locator('.lb-bar[data-step="2"]').click()
            settle(page, 200)
            number = sheet.locator(".lb-weight-steps input.lb-number")
            number.fill("0.44")
            number.press("Enter")
            settle(page, 1500)
            assert native(page).split()[1].split(",")[1] == "0.44"
        finally:
            # A left-open sheet would swallow every later test's clicks.
            page.keyboard.press("Escape")
            settle(page, 400)

        assert page.locator(".lb-sheet").count() == 0
        assert not page.evaluate("document.documentElement.classList.contains('lb-scroll-locked')")
        # Back in the panel, with the edit, and the same step selected.
        assert bars(row).count() == STEPS
        assert bar_values(row)[1] == "0.44"
        assert picked(row) == ["2"]

    def test_an_advanced_token_is_preserved_and_explained(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_03.safetensors"]')
        assert row.locator("code.lb-advanced").inner_text() == "0.5:0.9"
        assert "branch" in row.locator(".lb-preserved-note").inner_text().lower()
        assert row.locator(".lb-kind-seg").count() == 0
        assert native(page).split()[2] == "0.5:0.9"

    def test_fast_taps_all_land(self, panel):
        """Each answer used to be built from state the previous tap had not
        written yet, so a burst sprang back to an older value."""
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_01.safetensors"]')
        select_phase(page, row, 0)
        number = row.locator(".lb-weight-main input[type=number]")
        number.fill("0.50")
        number.press("Enter")
        settle(page, 1200)

        plus = row.locator(".lb-weight-main button.lb-step").nth(1)
        for _ in range(6):
            plus.click(delay=0)
        settle(page, 2500)
        assert number.input_value() == "0.56"
        assert native(page).split()[0].startswith("0.56;")

        # And with no gap at all between them.
        page.evaluate("""() => {
          const row = document.querySelector('.lb-row[data-id="lora_01.safetensors"]');
          const minus = row.querySelectorAll('.lb-weight-main button.lb-step')[0];
          for (let i = 0; i < 8; i++) { minus.click(); }
        }""")
        settle(page, 2500)
        assert number.input_value() == "0.48"
        assert native(page).split()[0].startswith("0.48;")

    def test_a_typed_value_is_not_overwritten_by_an_earlier_answer(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_01.safetensors"]')
        select_phase(page, row, 0)
        number = row.locator(".lb-weight-main input[type=number]")
        row.locator(".lb-weight-main button.lb-step").nth(1).click()
        number.fill("0.37")
        number.press("Enter")
        settle(page, 2000)
        assert number.input_value() == "0.37"
        assert native(page).split()[0].startswith("0.37;")

    def test_per_step_starts_with_every_step_at_the_strength_it_had(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_01.safetensors"]')
        select_phase(page, row, 0)
        phase_two = native(page).split()[0].split(";")[1]
        set_kind(page, row, True)
        assert schedule_of(page, "lora_01.safetensors")["slots"] == STEPS
        assert bars(row).count() == STEPS
        # One value per step, every one what the phase was worth: nothing
        # WanGP applies has changed.
        token = native(page).split()[0]
        assert token.split(";")[0].split(",") == ["0.37"] * STEPS
        assert token.split(";")[1] == phase_two
        assert set(bar_values(row)) == {"0.37"}
        assert "goes back to 0.37" in row.locator(".lb-kind-seg").get_attribute("title")

    def test_the_keyboard_selects_one_step_at_a_time(self, panel):
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_01.safetensors"]')
        row.locator('.lb-bar[data-step="8"]').focus()
        page.keyboard.press("Space")
        settle(page, 300)
        assert picked(row) == ["8"]
        # The rebuilt bar has the focus back, so the keyboard can go on.
        assert page.evaluate("document.activeElement.dataset.step") == "8"
        page.keyboard.press("Tab")
        page.keyboard.press("Enter")
        settle(page, 300)
        assert picked(row) == ["9"]
        assert row.locator('.lb-bar[data-step="8"]').get_attribute("aria-pressed") == "false"
        assert row.locator('.lb-bar[data-step="9"]').get_attribute("aria-pressed") == "true"

        # Left and Right select the step beside; Up and Down set it.
        page.keyboard.press("ArrowLeft")
        settle(page, 300)
        assert picked(row) == ["8"]
        assert page.evaluate("document.activeElement.dataset.step") == "8"
        type_value(page, row, 0.5)
        before = native(page).split()[0].split(";")[0].split(",")
        row.locator('.lb-bar[data-step="8"]').focus()
        page.keyboard.press("ArrowDown")
        settle(page, 300)
        page.keyboard.press("Shift+ArrowDown")
        settle(page, 1300)
        after = native(page).split()[0].split(";")[0].split(",")
        assert after[7] == "0.39"
        # In Tap the others stay where they are.
        assert after[:7] + after[8:] == before[:7] + before[8:]
        assert page.evaluate("document.activeElement.dataset.step") == "8"

    def test_a_gradio_remount_rebuilds_the_panel(self, panel):
        """Gradio can wipe the HTML host; the panel must come back by itself."""
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        pick(page, row, 6)
        count = bars(row).count()
        before = native(page)
        assert count > 0

        page.evaluate("""() => {
          const root = document.querySelector('[id^=lb_root_]');
          root.innerHTML = '';   // what Gradio does when it re-renders the tab
        }""")
        page.wait_for_timeout(1600)   # the integrity check runs on a timer

        assert page.locator(".lb-tile").count() > 0
        assert page.locator(".lb-row").count() == 3
        assert native(page) == before
        # View state survives with it, because it never left the frontend.
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        assert bars(row).count() == count
        assert picked(row) == ["6"]

    def test_the_steps_follow_the_step_counter(self, panel):
        """The reported issue: change the steps in WanGP, live, and the
        schedule has to come with it -- with nothing on it moving."""
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')

        def phase_one():
            return native(page).split()[1].split(";")[0].split(",")

        try:
            # A value per step of a four-step run, the last step different so
            # a stretch or a lost step would show.
            set_steps(page, 4)
            set_token(page, 1, "0.5,0.5,0.3,0.8;0.7")
            drawn = schedule_of(page, "lora_02.safetensors")
            assert drawn["slots"] == 4
            assert phase_one() == ["0.5", "0.5", "0.3", "0.8"]
            assert bar_values(row) == phase_one()

            # Longer: everything stays where it was, the new step arrives empty.
            set_steps(page, 5)
            grown = schedule_of(page, "lora_02.safetensors")
            assert grown["slots"] == 5
            assert phase_one() == ["0.5", "0.5", "0.3", "0.8", "0"]
            assert bar_values(row) == phase_one()
            assert grown["regions"] == drawn["regions"]
            assert row.locator(".lb-kept").count() == 0

            # Shorter: the run stops sooner, and the step it no longer reaches
            # is kept -- and the steps say so.
            set_steps(page, 3)
            assert schedule_of(page, "lora_02.safetensors")["slots"] == 3
            assert phase_one() == ["0.5", "0.5", "0.3"]
            assert bars(row).count() == 3
            kept = row.locator(".lb-steps .lb-kept")
            assert kept.count() == 1
            assert kept.inner_text() == "+1 step kept past the end of the run"

            # Back up: exactly what was there at four steps.
            set_steps(page, 4)
            assert phase_one() == ["0.5", "0.5", "0.3", "0.8"]
            assert schedule_of(page, "lora_02.safetensors")["regions"] == drawn["regions"]
            assert row.locator(".lb-kept").count() == 0
        finally:
            set_steps(page, STEPS)

    def test_leaving_one_phase_keeps_a_schedule_it_cannot_show(self, panel):
        """This model's Two Phases cannot show a schedule truthfully, so it
        shows what the schedule does instead -- and changes nothing."""
        page, _, _ = panel
        row = page.locator('.lb-row[data-id="lora_01.safetensors"]')
        assert per_step(row)
        pick(page, row, 10)
        type_value(page, row, 0.9)
        drawn = native(page).split()[0]
        assert drawn.split(";")[0].split(",")[9] == "0.9"

        try:
            set_guidance(page, 2)
            settle(page, 900)
            assert native(page).split()[0] == drawn
            assert row.locator(".lb-kind-seg").count() == 0
            assert row.locator(".lb-bars").count() == 0
            assert "∿" in row.locator(".lb-kept-summary").inner_text()
            assert "One Phase" in row.locator(".lb-preserved-note").inner_text()
        finally:
            set_guidance(page, 1)
        assert native(page).split()[0] == drawn
        assert per_step(row)
        assert bars(row).count() == STEPS

    def test_the_panel_fits_a_phone(self, panel):
        page, _, _ = panel
        page.set_viewport_size({"width": 400, "height": 900})
        settle(page, 400)
        try:
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        finally:
            page.set_viewport_size({"width": 1100, "height": 1000})
            settle(page, 300)

    def test_full_screen_fits_a_phone(self, panel):
        page, _, _ = panel
        page.set_viewport_size({"width": 400, "height": 900})
        settle(page, 400)
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        try:
            row.locator(".lb-row-top button.lb-full").click()
            settle(page, 600)
            sheet = page.locator(".lb-sheet")
            assert sheet.bounding_box()["width"] <= 400.5
            assert page.evaluate("""() => {
              const body = document.querySelector('.lb-sheet-body');
              return body.scrollWidth <= body.clientWidth + 1;
            }""")
            # A narrow sheet gives the slider a line of its own, with the
            # number and -/+ under it.
            weight = sheet.locator(".lb-weight-steps")
            slider = weight.locator("input[type=range]").bounding_box()
            number = weight.locator("input.lb-number").bounding_box()
            assert number["y"] >= slider["y"] + slider["height"] - 1
            assert number["height"] >= 44
            # Exit full screen puts it back in the panel.
            sheet.locator(".lb-sheet-head button.lb-full").click()
            settle(page, 500)
            assert page.locator(".lb-sheet").count() == 0
            assert row.locator(".lb-bars").count() == 1
        finally:
            page.keyboard.press("Escape")
            page.set_viewport_size({"width": 1100, "height": 1000})
            settle(page, 300)

    def test_nothing_raised_in_the_browser(self, panel):
        page, _, problems = panel
        assert problems == []


class TestLtxInTheBrowser:
    """LTX-2 in the real frontend: its phases are stages, each its own steps."""

    def test_each_stage_runs_per_step_over_its_own_length(self, ltx_panel):
        page, _, problems = ltx_panel
        row = page.locator('.lb-row[data-id="lora_01.safetensors"]')
        assert row.locator(".lb-phase-strip .lb-chip").count() >= 2

        select_phase(page, row, 0)
        set_kind(page, row, True)
        first = schedule_of(page, "lora_01.safetensors", 0)
        assert (first["stage"], first["stage_steps"]) == (1, 8)
        assert bars(row).count() == 8
        assert native(page).split()[0] == "1,1,1,1,1,1,1,1;1"
        set_kind(page, row, False)
        assert native(page).split()[0] == "1;1"

        select_phase(page, row, 1)
        set_kind(page, row, True)
        second = schedule_of(page, "lora_01.safetensors", 1)
        assert (second["stage"], second["stage_steps"]) == (2, 3)
        assert bars(row).count() == 3

        # The refinement's first two steps off, in the token's second part.
        for step in (1, 2):
            pick(page, row, step)
            type_value(page, row, 0)
        assert native(page).split()[0] == "1;0,0,1"
        assert problems == []

    def test_one_phase_and_back_starts_the_refinement_empty(self, ltx_panel):
        page, _, problems = ltx_panel
        set_token(page, 1, "1,1,1,1,0,0,0,0;0,0.5,1")
        try:
            set_guidance(page, 1)
            settle(page, 900)
            # The only token WanGP accepts in One Phase: stage 1's schedule.
            assert native(page).split()[1] == "1,1,1,1,0,0,0,0"
            schedule = schedule_of(page, "lora_02.safetensors")
            assert (schedule["slots"], schedule["coordinate_mode"]) == (8, "global_exact")
        finally:
            set_guidance(page, 2)
            settle(page, 900)
        # Stage 1 kept, stage 2 empty -- not the old refinement schedule, and
        # not stage 1's list squeezed into three steps.
        assert native(page).split()[1] == "1,1,1,1,0,0,0,0;0"

        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        assert row.locator(".lb-chip-static").count() == 0     # no shared schedule
        select_phase(page, row, 1)
        # Empty: one strength, and it is 0.
        assert not per_step(row)
        assert row.locator(".lb-weight-main input[type=number]").input_value() == "0"

        # Per step starts every step there; the last one on, in the token's
        # second part.
        set_kind(page, row, True)
        assert schedule_of(page, "lora_02.safetensors", 1)["stage_steps"] == 3
        assert bar_values(row) == ["0", "0", "0"]
        pick(page, row, 3)
        type_value(page, row, 1)
        assert native(page).split()[1] == "1,1,1,1,0,0,0,0;0,0,1"
        assert problems == []

    def test_switching_to_two_phases_carries_the_last_steps_into_stage_2(self, ltx_panel):
        page, _, problems = ltx_panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        try:
            set_guidance(page, 1)
            settle(page, 900)
            # On for the second half of the run, so on at steps 6-8.
            set_token(page, 1, "0,0,0,0,1,1,1,1")
            assert native(page).split()[1] == "0,0,0,0,1,1,1,1"
        finally:
            set_guidance(page, 2)
            settle(page, 1200)
        assert native(page).split()[1] == "0,0,0,0,1,1,1,1;1,1,1"

        select_phase(page, row, 1)
        second = schedule_of(page, "lora_02.safetensors", 1)
        assert second["stage_steps"] == 3
        assert second["values"] == [1, 1, 1]
        assert per_step(row)
        assert bar_values(row) == ["1", "1", "1"]
        assert row.locator("button.lb-fill-stage-2").count() == 0
        assert problems == []

    def test_fill_from_stage_1_runs_the_refinement_per_step_once(self, ltx_panel):
        page, _, problems = ltx_panel
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')

        # Off where stage 2's noise levels are: the button says why, and is off.
        set_token(page, 1, "1,1,1,1,0,0,0,0;0")
        select_phase(page, row, 1)
        assert not per_step(row)
        button = row.locator("button.lb-fill-stage-2")
        assert button.count() == 1 and button.is_disabled()
        assert "nothing to carry" in button.get_attribute("title")

        set_token(page, 1, "1,1,1,1,0.8,0.6,0.4,0.2;0")
        assert button.is_enabled()
        assert button.get_attribute("title").endswith("0.6, 0.4, 0.2")
        button.click()
        settle(page, 1300)
        assert native(page).split()[1] == "1,1,1,1,0.8,0.6,0.4,0.2;0.6,0.4,0.2"
        # Filled once: stage 2 runs per step now, with nothing left to fill.
        assert per_step(row)
        assert bar_values(row) == ["0.6", "0.4", "0.2"]
        assert row.locator("button.lb-fill-stage-2").count() == 0
        assert problems == []


class TestH3InTheBrowser:
    """MiniMax H3: phase 1 is the same full run in One Phase and Two, so a
    switch between them leaves it -- steps and all -- exactly as it was."""

    def test_two_phases_keep_phase_1_and_its_steps(self, h3_panel):
        page, _, problems = h3_panel
        token = "0,-2,0,0;1 0.7;0.5"
        row = page.locator('.lb-row[data-id="lora_01.safetensors"]')
        assert per_step(row)
        assert bar_values(row) == ["0", "-2", "0", "0"]
        assert "lb-bar-under" in row.locator('.lb-bar[data-step="2"]').get_attribute("class")
        try:
            set_guidance(page, 2)
            settle(page, 900)
            assert native(page) == token
            assert row.locator(".lb-phase-strip .lb-chip").count() >= 2
            select_phase(page, row, 0)
            first = schedule_of(page, "lora_01.safetensors", 0)
            assert first["slots"] == 4
            assert first["values"] == [0, -2, 0, 0]
            assert bar_values(row) == ["0", "-2", "0", "0"]
            # Phase 2 is the enhancement pass, at one strength: three steps long.
            select_phase(page, row, 1)
            assert not per_step(row)
            assert page.evaluate(
                "() => window.wgpLoraBrowser['%s'].state.phaseSteps" % INSTANCE)[1] == 3
            assert native(page) == token
        finally:
            set_guidance(page, 1)
            settle(page, 900)
        assert native(page) == token
        assert schedule_of(page, "lora_01.safetensors", 0)["values"][1] == -2
        assert problems == []


class TestSwitchingOffInTheBrowser:
    """Off keeps a LoRA where it was, with everything it had, and applies none
    of it: it leaves WanGP's selection for a comment line WanGP never reads."""

    def test_a_switched_off_lora_keeps_its_place_and_its_settings(self, off_panel):
        page, _, problems = off_panel
        page.locator('.lb-row[data-id="lora_02.safetensors"] button.lb-switch').click()
        settle(page, 1200)
        assert native(page) == "0.7;0.7 0.4;0.4\n#lora_off 1 1,1,0,0;0.5 lora_02.safetensors"

        rows = page.evaluate("() => [...document.querySelectorAll('.lb-row')].map(r => r.dataset.id)")
        assert rows == ["lora_01.safetensors", "lora_02.safetensors", "lora_03.safetensors"]
        row = page.locator('.lb-row[data-id="lora_02.safetensors"]')
        assert "lb-row-off" in row.get_attribute("class")
        assert row.locator("button.lb-switch").get_attribute("aria-checked") == "false"
        # Nothing to edit while it is off -- only the way back, and out.
        assert row.locator("input, .lb-kind-seg, .lb-bars").count() == 0
        assert "\u223f 1 at steps 1\u20132" in row.locator(".lb-off-summary").inner_text()
        assert "1 off" in page.locator('[data-lb="active-title"]').inner_text()
        tile = page.locator('.lb-tile[data-id="lora_02.safetensors"]')
        assert tile.locator(".lb-check.lb-check-off").count() == 1

        # Its tile brings it back, exactly as it was.
        tile.click()
        settle(page, 1200)
        assert native(page) == "0.7;0.7 1,1,0,0;0.5 0.4;0.4"
        assert page.locator(".lb-row.lb-row-off").count() == 0
        assert problems == []

    def test_disable_all_and_enable_all(self, off_panel):
        page, _, problems = off_panel
        before = native(page)
        page.locator('[data-lb="disable-all"]').click()
        settle(page, 1200)
        assert native(page).count("#lora_off") == 3
        assert page.locator(".lb-row.lb-row-off").count() == 3
        assert page.locator('[data-lb="disable-all"]').is_disabled()

        page.locator('[data-lb="enable-all"]').click()
        settle(page, 1200)
        assert native(page) == before
        assert page.locator(".lb-row.lb-row-off").count() == 0
        assert page.locator('[data-lb="enable-all"]').is_disabled()
        assert problems == []


#: Three LoRAs as text, as two-phase LTX takes them: one scheduled in stage 1,
#: one in stage 2, one plain.
PASTED = "lora_05: x0,0,0,0,0.325,0.325,0,0;0\nlora_06: x0.8;0.375,0.25,0.25\nlora_07: x1;0.25"


@pytest.fixture(scope="module")
def paste_panel(chromium, tmp_path_factory):
    """LTX-2.3 Distilled in Two Phases, one LoRA on and one switched off."""
    host = _Host(tmp_path_factory.mktemp("browser-paste"))
    host.plugin.get_model_def = lambda model_type: LTX_MODEL_DEF
    host.steps, host.guidance = 8, 2
    host.selected = ["lora_01.safetensors"]
    host.multipliers = "1;0\n#lora_off 1 0.45;0.25 lora_02.safetensors"
    with _open_panel(chromium, host) as opened:
        yield opened


def open_paste(page):
    """The paste box, open, and its field."""
    if page.locator(".lb-paste").count() == 0:
        page.locator('[data-lb="paste"]').click()
        settle(page, 200)
    return page.locator(".lb-paste textarea")


def close_paste(page):
    if page.locator(".lb-paste").count():
        page.keyboard.press("Escape")
        settle(page, 200)


def row_ids(page):
    return page.evaluate("() => [...document.querySelectorAll('.lb-row')].map(r => r.dataset.id)")


class TestPastingInTheBrowser:
    """Open the box, paste a stack, press Enter: it is the stack."""

    def test_the_box_opens_ready_to_paste_into_and_enter_loads_it(self, paste_panel):
        page, _, problems = paste_panel
        open_paste(page)
        assert page.evaluate("document.activeElement.matches('.lb-paste textarea')")
        assert page.locator('[data-lb="paste"]').get_attribute("aria-expanded") == "true"
        page.keyboard.insert_text(PASTED)
        page.keyboard.press("Enter")
        settle(page, 1500)

        assert page.locator(".lb-paste").count() == 0
        assert native(page) == "0,0,0,0,0.325,0.325,0,0;0 0.8;0.375,0.25,0.25 1;0.25"
        # The LoRA that was on and the one that was off are both replaced.
        assert row_ids(page) == ["lora_05.safetensors", "lora_06.safetensors", "lora_07.safetensors"]
        assert page.locator('[data-lb="status"]').inner_text() == "Loaded 3 LoRAs from text."
        # Back to the button that opened it, with nothing left to type over.
        assert page.evaluate("document.activeElement.dataset.lb") == "paste"
        assert open_paste(page).input_value() == ""
        close_paste(page)
        assert problems == []

    def test_shift_enter_starts_a_line_and_escape_keeps_the_draft(self, paste_panel):
        page, _, _ = paste_panel
        before = native(page)
        field = open_paste(page)
        field.fill("lora_01: x1")
        page.keyboard.press("Shift+Enter")
        page.keyboard.insert_text("lora_02: x0.5")
        settle(page, 300)
        assert field.input_value() == "lora_01: x1\nlora_02: x0.5"
        assert native(page) == before

        page.keyboard.press("Escape")
        settle(page, 200)
        assert page.locator(".lb-paste").count() == 0
        assert native(page) == before
        # Selected when the box opens again, so a paste replaces it.
        field = open_paste(page)
        assert field.input_value() == "lora_01: x1\nlora_02: x0.5"
        assert page.evaluate(
            "() => { const f = document.activeElement; return f.selectionEnd - f.selectionStart; }"
        ) == len("lora_01: x1\nlora_02: x0.5")
        field.fill("")
        close_paste(page)

    def test_a_line_that_cannot_load_keeps_the_box_open_and_says_why(self, paste_panel):
        page, _, _ = paste_panel
        field = open_paste(page)
        field.fill("lora_08: x0.5\nnot_a_lora: x1")
        page.keyboard.press("Enter")
        settle(page, 1500)

        assert page.locator(".lb-paste").count() == 1
        report = page.locator(".lb-paste-report").inner_text()
        assert "Loaded 1 of 2 LoRAs." in report
        assert "Line 2" in report and "no LoRA named 'not_a_lora'" in report
        # The text stays to be fixed; what could load, did.
        assert field.input_value() == "lora_08: x0.5\nnot_a_lora: x1"
        assert native(page) == "0.5;0.5"
        field.fill("")
        close_paste(page)

    def test_load_with_nothing_pasted_says_so(self, paste_panel):
        page, _, _ = paste_panel
        before = native(page)
        open_paste(page).fill("   ")
        page.locator('[data-lb="paste-load"]').click()
        settle(page, 400)
        assert "Paste a stack first" in page.locator(".lb-paste-report").inner_text()
        assert native(page) == before
        close_paste(page)

    def test_a_click_elsewhere_closes_it(self, paste_panel):
        page, _, _ = paste_panel
        open_paste(page)
        page.locator('[data-lb="active-title"]').click()
        settle(page, 200)
        assert page.locator(".lb-paste").count() == 0
        assert page.locator('[data-lb="paste"]').get_attribute("aria-expanded") == "false"

    def test_the_current_stack_copies_as_text_that_pastes_back(self, paste_panel):
        page, _, problems = paste_panel
        page.context.grant_permissions(["clipboard-read", "clipboard-write"])
        open_paste(page).fill(PASTED)
        page.keyboard.press("Enter")
        settle(page, 1500)

        open_paste(page)
        page.locator('[data-lb="paste-copy"]').click()
        settle(page, 400)
        assert page.evaluate("navigator.clipboard.readText()") == PASTED
        assert page.locator('[data-lb="status"]').inner_text() == "Copied the current stack (3 LoRAs)"
        close_paste(page)
        assert problems == []


#: WanGP's dark theme, read off a screenshot of it: panel, fields and rows all
#: one colour, and a white accent.
WANGP_DARK = {
    "--background-fill-primary": "#171717", "--background-fill-secondary": "#282828",
    "--input-background-fill": "#282828", "--border-color-primary": "#424242",
    "--color-accent": "#ffffff", "--border-color-accent": "#ffffff",
    "--body-text-color": "#e6e6e6", "--button-secondary-background-fill": "#282828",
}


def contrast(first, second):
    """WCAG contrast ratio between two sRGB colours."""
    def luminance(rgb):
        channels = [value / 255 for value in rgb]
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    high, low = sorted((luminance(first), luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def colour(page, selector, prop="backgroundColor", pseudo=None):
    """A computed colour as [r, g, b], whatever syntax the browser reports it
    in -- color-mix() comes back as color(srgb ...)."""
    return page.evaluate(
        """(args) => {
          const node = document.querySelector(args.selector);
          const value = getComputedStyle(node, args.pseudo)[args.prop];
          const context = document.createElement('canvas').getContext('2d');
          context.fillStyle = value;
          context.fillRect(0, 0, 1, 1);
          return Array.from(context.getImageData(0, 0, 1, 1).data.slice(0, 3));
        }""",
        {"selector": selector, "prop": prop, "pseudo": pseudo},
    )


class TestRowsStandApart:
    """In a theme where the panel, its fields and its rows are one colour, a
    row was told apart from the next by a 1px line. Each is now a card on a
    tray of a different colour, with a band of it between every two."""

    @pytest.fixture
    def themed(self, off_panel):
        page, _, _ = off_panel
        page.evaluate(
            "(vars) => { for (const [k, v] of Object.entries(vars)) document.body.style.setProperty(k, v); }",
            WANGP_DARK,
        )
        settle(page, 100)
        yield page
        page.evaluate(
            "(vars) => { for (const k of Object.keys(vars)) document.body.style.removeProperty(k); }",
            WANGP_DARK,
        )

    def test_every_row_is_a_card_on_a_tray(self, themed):
        page = themed
        tray = colour(page, ".lb-rows")
        card = colour(page, ".lb-row")
        assert card != colour(page, "#lb_root_b")
        assert contrast(card, tray) >= 1.4

        boxes = page.evaluate(
            "() => [...document.querySelectorAll('.lb-row')].map(r => r.getBoundingClientRect().toJSON())"
        )
        assert len(boxes) == 3
        for upper, lower in zip(boxes, boxes[1:]):
            assert lower["top"] - upper["bottom"] >= 6
        rows = page.locator(".lb-rows").bounding_box()
        assert boxes[0]["top"] - rows["y"] >= 6
        assert boxes[0]["left"] - rows["x"] >= 6

    def test_a_switched_off_row_is_a_card_too(self, themed):
        page = themed
        page.locator('.lb-row[data-id="lora_02.safetensors"] button.lb-switch').click()
        settle(page, 1200)
        try:
            off = colour(page, '.lb-row[data-id="lora_02.safetensors"]')
            assert contrast(off, colour(page, ".lb-rows")) >= 1.3
        finally:
            page.locator('.lb-row[data-id="lora_02.safetensors"] button.lb-switch').click()
            settle(page, 1200)
        assert page.locator(".lb-row.lb-row-off").count() == 0

    def test_a_white_accent_hides_neither_the_switch_knob_nor_the_tile_tick(self, themed):
        page = themed
        switch = '.lb-row[data-id="lora_01.safetensors"] button.lb-switch'
        assert "lb-on" in page.locator(switch).get_attribute("class")
        knob = colour(page, switch, pseudo="::after")
        track = colour(page, switch, pseudo="::before")
        assert contrast(knob, track) >= 3

        tick = '.lb-tile[data-id="lora_01.safetensors"] .lb-check'
        assert contrast(colour(page, tick, "color"), colour(page, tick)) >= 3


@pytest.fixture(scope="module")
def pictures_panel(chromium, tmp_path_factory):
    """LTX-2.3 in Two Phases: two LoRAs with a picture, one whose preview is
    only a video, one with none; a phase 1 and a phase 2 scheduled."""
    pillow = pytest.importorskip("PIL.Image")
    root = tmp_path_factory.mktemp("browser-pictures")
    loras = root / "loras"
    loras.mkdir()
    for name in ("lora_01", "lora_02", "lora_03", "lora_04"):
        (loras / f"{name}.safetensors").write_bytes(b"")
    pillow.new("RGB", (64, 96), (200, 60, 40)).save(str(loras / "lora_01.png"))
    pillow.new("RGB", (64, 96), (40, 160, 90)).save(str(loras / "lora_03.png"))
    (loras / "lora_02.mp4").write_bytes(b"\x00")
    host = _Host(root)
    host.plugin.get_model_def = lambda model_type: LTX_MODEL_DEF
    host.steps, host.guidance = 8, 2
    host.selected = ["lora_01.safetensors", "lora_02.safetensors", "lora_03.safetensors"]
    host.multipliers = (
        "0,0,0,0,1,1,0,0;0 0.8;0.375,0.25,0.25 1;0.25\n#lora_off 3 0.5;0.5 lora_04.safetensors"
    )
    with _open_panel(chromium, host) as opened:
        settle(opened[0], 800)
        yield opened


def row_cells(page):
    """Each row's picture cell and where the rest of the row starts. ``inner``
    is the row's height above the band its editor adds under the picture."""
    return {cell["id"]: cell for cell in page.evaluate("""() =>
        [...document.querySelectorAll('.lb-row')].map(row => {
          const cell = row.firstElementChild;
          const box = cell.getBoundingClientRect();
          const band = row.querySelector(':scope > .lb-row-extra');
          return {
            id: row.dataset.id, first: cell.className, width: box.width, height: box.height,
            inner: row.clientHeight - (band ? band.offsetHeight : 0),
            main: row.querySelector('.lb-row-main').getBoundingClientRect().left,
            image: !!cell.querySelector('img.lb-thumb'),
            placeholder: !!cell.querySelector('.lb-placeholder'),
            play: !!cell.querySelector('.lb-play'),
          };
        })""")}


class TestRowPictures:
    """Every row starts with its LoRA's picture, in one column."""

    def test_every_row_starts_with_its_picture_and_the_rows_stay_aligned(self, pictures_panel):
        page, _, problems = pictures_panel
        cells = row_cells(page)
        assert list(cells) == [f"lora_0{index}.safetensors" for index in range(1, 5)]
        assert {cell["first"] for cell in cells.values()} == {"lb-row-thumb"}
        # One width for every row, so every row's controls start in one place...
        assert len({round(cell["width"]) for cell in cells.values()}) == 1
        assert len({round(cell["main"]) for cell in cells.values()}) == 1
        # ...and each picture is as tall as its own row, switched off or not.
        for cell in cells.values():
            assert abs(cell["height"] - cell["inner"]) <= 1
        # A row at rest, its strengths showing, is a square (the 1px is the
        # line between picture and controls).
        rest = cells["lora_03.safetensors"]
        assert abs((rest["width"] - 1) - rest["height"]) <= 2

        assert [(cells[f"lora_0{i}.safetensors"]["image"], cells[f"lora_0{i}.safetensors"]["play"])
                for i in range(1, 5)] == [(True, False), (False, True), (True, False), (False, False)]
        assert cells["lora_04.safetensors"]["placeholder"]
        assert problems == []

    def test_pressing_the_picture_opens_inspect(self, pictures_panel):
        page, host, _ = pictures_panel
        before = native(page)
        page.locator('.lb-row[data-id="lora_01.safetensors"] .lb-row-thumb-open').click()
        page.wait_for_selector(".lb-modal .lb-fetch-btn", timeout=5000)
        assert page.locator(".lb-modal-overlay").count() == 1
        assert native(page) == before
        page.keyboard.press("Escape")
        settle(page, 200)

    def test_a_per_step_phase_wears_a_badge_and_a_plain_one_its_number(self, pictures_panel):
        page, _, _ = pictures_panel
        chips = page.evaluate("""() => Object.fromEntries([...document.querySelectorAll('.lb-row')]
          .filter(row => row.querySelector('.lb-phase-strip'))
          .map(row => [row.dataset.id, [...row.querySelectorAll('.lb-phase-strip .lb-chip')].slice(0, 2)
            .map(chip => [chip.classList.contains('lb-chip-sched'),
                          chip.querySelector('.lb-sched-badge')?.textContent ?? null,
                          chip.querySelector('strong')?.textContent ?? null])]))""")
        assert chips["lora_01.safetensors"] == [[True, "∿Per step", None], [False, None, "0"]]
        assert chips["lora_02.safetensors"] == [[False, None, "0.8"], [True, "∿Per step", None]]
        assert chips["lora_03.safetensors"] == [[False, None, "1"], [False, None, "0.25"]]
        # The switch says the same of the phase each row shows.
        kinds = {lora: per_step(page.locator(f'.lb-row[data-id="{lora}"]'))
                 for lora in ("lora_01.safetensors", "lora_02.safetensors", "lora_03.safetensors")}
        assert kinds == {"lora_01.safetensors": True, "lora_02.safetensors": False,
                         "lora_03.safetensors": False}

    def test_the_badge_contrasts_with_its_pill_in_wangps_dark_theme(self, pictures_panel):
        page, _, _ = pictures_panel
        page.evaluate(
            "(vars) => { for (const [k, v] of Object.entries(vars)) document.body.style.setProperty(k, v); }",
            WANGP_DARK,
        )
        settle(page, 100)
        try:
            badge = '.lb-row[data-id="lora_02.safetensors"] .lb-chip-sched .lb-sched-badge'
            pill = '.lb-row[data-id="lora_02.safetensors"] .lb-chip-sched'
            plain = '.lb-row[data-id="lora_03.safetensors"] .lb-phase-strip .lb-chip:not(.lb-on)'
            # Text on the badge reads as text; the badge reads as a mark on
            # its pill, and on a plain pill's colour too.
            assert contrast(colour(page, badge, "color"), colour(page, badge)) >= 4.5
            assert contrast(colour(page, badge), colour(page, pill)) >= 3
            assert contrast(colour(page, badge), colour(page, plain)) >= 3
        finally:
            page.evaluate(
                "(vars) => { for (const k of Object.keys(vars)) document.body.style.removeProperty(k); }",
                WANGP_DARK,
            )

    def test_cards_have_nothing_to_collapse_and_full_screen_closes_alone(self, pictures_panel):
        page, _, problems = pictures_panel
        before = native(page)
        collapse = page.locator('[data-lb="collapse-all"]')
        # Every card's editor is open, by design: there is nothing to close.
        assert collapse.is_disabled()
        row = page.locator('.lb-row[data-id="lora_01.safetensors"]')
        row.locator(".lb-row-top button.lb-full").click()
        settle(page, 600)
        assert page.locator(".lb-sheet").count() == 1
        # The backdrop is the way out, as Escape is; neither changes anything.
        page.mouse.click(5, 5)
        settle(page, 500)
        assert page.locator(".lb-sheet").count() == 0
        assert native(page) == before
        assert collapse.is_disabled()
        assert problems == []

    def test_a_broken_video_preview_says_so_in_its_row(self, pictures_panel):
        """lora_02's preview is one byte: it plays in no browser and converts
        with no ffmpeg, so the row says so and shows its picture again. Real
        previews playing are TestVideosThatPlay's."""
        page, _, _ = pictures_panel
        cell = page.locator('.lb-row[data-id="lora_02.safetensors"] .lb-row-thumb')
        cell.locator(".lb-play").click()
        page.wait_for_function(
            "() => /can't play in your browser/.test(document.querySelector('.lb-status')?.textContent || '')",
            timeout=20000)
        assert cell.locator("video").count() == 0
        assert cell.locator(".lb-placeholder").count() == 1
        assert cell.locator(".lb-play").text_content() == "\u25B6"


# ------------------------------------------- videos a browser cannot play

from . import test_playable_video as pv_tests  # noqa: E402

#: The panel's row play button, and the video it swaps in.
PLAY = '.lb-row[data-id="{}"] .lb-row-thumb .lb-play'
ROW_VIDEO = '.lb-row[data-id="{}"] .lb-row-thumb video'


@pytest.fixture(scope="module")
def videos_panel(chromium, tmp_path_factory):
    """Previews as creators upload them. This Chromium plays H.264 but not
    HEVC, as Firefox does not on most PCs: lora_01's preview is H.264, lora_02's
    HEVC, lora_03's no video at all, and lora_01's Civitai example is HEVC."""
    if "libx265" not in pv_tests.ENCODERS or "libx264" not in pv_tests.ENCODERS:
        pytest.skip("needs ffmpeg with libx264 and libx265")
    root = tmp_path_factory.mktemp("browser-videos")
    loras = root / "loras"
    loras.mkdir()
    for name in ("lora_01", "lora_02", "lora_03"):
        (loras / f"{name}.safetensors").write_bytes(b"")
    shutil.copy(pv_tests.TINY_H264, loras / "lora_01.mp4")
    pv_tests.clip(loras / "lora_02.mp4", "libx265", size="64x64")
    (loras / "lora_03.mp4").write_bytes(b"\x00")
    media = loras / "lora_01" / "media"
    media.mkdir(parents=True)
    pv_tests.clip(media / "001.mp4", "libx265", size="96x64")

    host = _Host(root)
    host.selected = ["lora_01.safetensors", "lora_02.safetensors", "lora_03.safetensors"]
    host.multipliers = "1 1 1"
    serve = host.media
    host.requests = []

    def media_logged(body):
        host.requests.append(json.loads(body))
        return serve(body)

    host.media = media_logged
    with _open_panel(chromium, host) as opened:
        settle(opened[0], 600)
        yield opened


def playing(page, selector, timeout=20000):
    """The video at ``selector`` once it has a picture: its width, source and title."""
    page.wait_for_function(
        "(sel) => { const v = document.querySelector(sel); return !!v && v.videoWidth > 0; }",
        arg=selector, timeout=timeout)
    return page.evaluate(
        "(sel) => { const v = document.querySelector(sel); return [v.videoWidth, v.getAttribute('src'), v.title]; }",
        selector)


def stop(page, lora):
    if page.locator(ROW_VIDEO.format(lora)).count():
        page.locator(PLAY.format(lora)).click()
        settle(page, 200)


class TestVideosThatPlay:
    def test_an_h264_preview_plays_as_it_is_from_a_blob(self, videos_panel):
        page, host, problems = videos_panel
        host.requests.clear()
        page.locator(PLAY.format("lora_01.safetensors")).click()
        width, source, title = playing(page, ROW_VIDEO.format("lora_01.safetensors"))
        assert width == 64
        # Not a data: URI: Firefox refuses those over 32 MB.
        assert source.startswith("blob:")
        assert title == ""
        assert [request.get("convert") for request in host.requests if request["kind"] == "video"] == [None]
        stop(page, "lora_01.safetensors")
        assert problems == []

    def test_an_hevc_preview_arrives_converted_and_plays(self, videos_panel):
        page, host, problems = videos_panel
        host.requests.clear()
        page.locator(PLAY.format("lora_02.safetensors")).click()
        width, _, title = playing(page, ROW_VIDEO.format("lora_02.safetensors"))
        assert width == 64
        assert "HEVC" in title
        # One request: the server converted it before answering.
        assert len([request for request in host.requests if request["kind"] == "video"]) == 1
        stop(page, "lora_02.safetensors")
        assert problems == []

    def test_a_preview_the_browser_fails_to_play_is_asked_for_again_converted(self, videos_panel, monkeypatch):
        page, host, problems = videos_panel
        # The server takes it for playable; the browser finds it is not.
        monkeypatch.setattr(bridge.plugin_module.pv, "unplayable_reason", lambda info, container: "")
        host.requests.clear()
        page.locator(PLAY.format("lora_02.safetensors")).click()
        width, _, title = playing(page, ROW_VIDEO.format("lora_02.safetensors"))
        assert width == 64
        assert "your browser could not play" in title
        assert [request.get("convert") for request in host.requests if request["kind"] == "video"] == [None, True]
        stop(page, "lora_02.safetensors")
        assert problems == []

    def test_a_preview_that_is_no_video_says_so_and_goes_back(self, videos_panel):
        page, _, _ = videos_panel
        page.locator(PLAY.format("lora_03.safetensors")).click()
        page.wait_for_function(
            "() => /can't play in your browser/.test(document.querySelector('.lb-status')?.textContent || '')",
            timeout=20000)
        assert page.locator(ROW_VIDEO.format("lora_03.safetensors")).count() == 0
        assert page.locator(PLAY.format("lora_03.safetensors")).text_content() == "\u25B6"

    def test_an_hevc_example_in_inspect_plays_marked_converted(self, videos_panel):
        page, _, problems = videos_panel
        page.locator('.lb-row[data-id="lora_01.safetensors"] .lb-row-thumb-open').click()
        width, source, title = playing(page, ".lb-media-frame video")
        assert width == 96 and "HEVC" in title
        assert page.locator(".lb-media-frame .lb-media-badge").text_content() == "Converted"
        page.keyboard.press("Escape")
        settle(page, 200)
        # Closing let go of the video it held (and the probe's failed fetch is logged).
        assert page.evaluate("(url) => fetch(url).then(() => 'kept', () => 'released')", source) == "released"
        problems[:] = [problem for problem in problems if "ERR_FILE_NOT_FOUND" not in problem]
        assert problems == []

    def test_an_example_the_browser_fails_to_play_shows_converting_then_plays(self, videos_panel, monkeypatch):
        page, host, problems = videos_panel
        monkeypatch.setattr(bridge.plugin_module.pv, "unplayable_reason", lambda info, container: "")
        slow = host.plugin._playable.convert

        def slower(path):
            import time
            time.sleep(0.8)
            return slow(path)

        monkeypatch.setattr(host.plugin._playable, "convert", slower)
        host.requests.clear()
        page.locator('.lb-row[data-id="lora_01.safetensors"] .lb-row-thumb-open').click()
        page.wait_for_selector(".lb-media-frame .lb-media-loading:has-text('Converting')", timeout=20000)
        width, _, title = playing(page, ".lb-media-frame video")
        assert width == 96 and "your browser could not play" in title
        assert page.locator(".lb-media-frame .lb-media-loading").count() == 0
        assert [request.get("convert") for request in host.requests if request["kind"] == "media"] == [None, True]
        page.keyboard.press("Escape")
        settle(page, 200)
        assert problems == []


# ------------------------------------------- list view, modes, groups, bakes

from . import test_av_bridge as av  # noqa: E402

#: Real (tiny) LTX-2 LoRAs: one changes picture and sound, one only the
#: picture, one only the sound, and one runs a schedule in phase 1.
AV_LORAS = {
    "both.safetensors": (["attn1.to_q", "audio_attn1.to_q", "video_to_audio_attn.to_k"], 4),
    "picture.safetensors": (["attn1.to_q", "ff.net.2"], 8),
    "sound.safetensors": (["audio_attn1.to_q"], 2),
    "sched.safetensors": (["attn1.to_q", "audio_ff.net.2"], 4),
}
AV_SELECTED = list(AV_LORAS)
AV_MULTIPLIERS = "0.8;0.5 0.6;0.6 0.7;0.7 1,1,0.875,0.875,0.25,0.25,0,0;0"
#: Three at one strength, and one on a schedule no other runs.
SHRINK_MULTIPLIERS = "0.8;0.8 0.6;0.6 0.7;0.7 1,1,0.875,0.875,0.25,0.25,0,0;0"
#: Three whose strengths differ from phase to phase, and the scheduled one.
PHASE_SHRINK_MULTIPLIERS = "0.8;0.5 0.6;0.6 0.3;0.7 1,1,0.875,0.875,0.25,0.25,0,0;0"


@pytest.fixture(scope="module")
def av_panel(chromium, tmp_path_factory):
    """LTX-2.3 Distilled in Two Phases, in the list view, on real LoRA files.
    Builds wait in the queue until a test runs them."""
    root = tmp_path_factory.mktemp("browser-av")
    loras = root / "loras"
    loras.mkdir()
    for seed, (name, (modules, rank)) in enumerate(AV_LORAS.items(), 1):
        av._write(loras / name, modules, rank, seed)
    with pytest.MonkeyPatch.context() as patch:
        # Built files go under the plugin's folder: a temporary one here.
        patch.setattr(bridge.plugin_module, "PLUGIN_DIR", str(root / "plugin"))
        state = {"model_type": "ltx2_22B_distilled", "loras": list(AV_LORAS)}
        host = _Host(root, view="list", state=state)
        host.plugin.get_model_def = lambda model_type: LTX_MODEL_DEF
        host.plugin._builder = av.SyncBuilder()
        # Measured the moment a dialog asks: its levels are there at once.
        host.plugin._measurer = av.EagerBuilder()
        host.steps, host.guidance = 8, 2
        host.selected = list(AV_SELECTED)
        host.multipliers = AV_MULTIPLIERS
        with _open_panel(chromium, host) as opened:
            yield opened


def reset_av(page, host, multipliers=AV_MULTIPLIERS):
    """Each test starts from the same stack, in the list, nothing open."""
    host.plugin._builder.run_pending()
    host.plugin._metadata.set_stack_view("list")
    host.plugin._metadata.set_compression("low")
    host.selected = list(AV_SELECTED)
    host.multipliers = multipliers
    page.reload()
    page.wait_for_selector(".lb-li", timeout=15000)
    settle(page, 400)


def line(page, lora):
    return page.locator(f'.lb-li[data-key="{lora}"]')


def tokens_by_lora(host):
    return dict(zip(host.selected, host.multipliers.split("\n")[0].split()))


def wait_until_built(page, host):
    host.plugin._builder.run_pending()
    page.wait_for_selector(".lb-buildbar[hidden]", state="attached", timeout=8000)
    settle(page, 300)


class TestListView:
    """The active LoRAs one line each; a line opens the full editor."""

    def test_a_line_shows_each_phase_and_counts_scheduled_steps(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        assert page.locator(".lb-li").count() == 4
        assert page.locator(".lb-row").count() == 0
        assert "Phase 1 · 8 steps" in page.locator(".lb-li-head").inner_text()
        assert line(page, "both.safetensors").locator(".lb-li-ph code").all_inner_texts() == ["0.8", "0.5"]

        scheduled = line(page, "sched.safetensors")
        assert scheduled.locator(".lb-li-ph code").all_inner_texts() == ["6 steps", "0"]
        assert "steps 1–6 of 8" in scheduled.locator(".lb-li-ph").first.get_attribute("title")
        # How many steps, never each step's strength.
        assert "0.875" not in scheduled.inner_text() and "0.25" not in scheduled.inner_text()
        assert problems == []

    def test_only_one_line_is_open_at_a_time(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        line(page, "both.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        assert page.locator(".lb-li-editor .lb-row").count() == 1
        assert page.locator('.lb-li-editor .lb-row[data-id="both.safetensors"]').count() == 1
        assert line(page, "both.safetensors").locator(".lb-li-name").get_attribute("aria-expanded") == "true"

        line(page, "picture.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        assert page.locator(".lb-li-editor .lb-row").count() == 1
        assert page.locator('.lb-li-editor .lb-row[data-id="picture.safetensors"]').count() == 1

        page.locator(".lb-li-editor button.lb-done").click()
        settle(page, 300)
        assert page.locator(".lb-li-editor").count() == 0
        assert problems == []

    def test_the_switch_on_a_line_does_not_open_it(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        line(page, "picture.safetensors").locator("button.lb-switch").click()
        settle(page, 700)
        assert "#lora_off" in host.multipliers and "picture.safetensors" in host.multipliers
        assert page.locator(".lb-li-editor").count() == 0
        assert "lb-li-off" in line(page, "picture.safetensors").get_attribute("class")
        assert problems == []

    def test_visual_only_builds_a_copy_and_warns_until_it_is_ready(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        line(page, "both.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        page.locator(".lb-li-editor .lb-seg-visual").click()
        page.wait_for_selector(".lb-buildbar:not([hidden])", timeout=5000)
        bar = page.locator(".lb-buildbar").inner_text()
        assert "unexpected result" in bar and "missing" in bar
        assert host.selected[0] == "_lora_browser/both.visual.safetensors"
        assert "queued" in line(page, "both.safetensors").locator(".lb-mode-pill").inner_text()
        # The same LoRA's editor stays open through the rename.
        assert page.locator('.lb-li-editor .lb-seg-visual[aria-checked="true"]').count() == 1

        wait_until_built(page, host)
        assert line(page, "both.safetensors").locator(".lb-mode-pill").inner_text().strip() == "Visual only"
        assert "exact copy of its picture tensors" in page.locator(".lb-li-editor .lb-load").inner_text()
        assert problems == []

    def test_every_lora_audio_only_switches_off_those_with_no_sound(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        page.locator('[data-lb="av"]').click()
        page.locator(".lb-menu-portal button", has_text="audio only").click()
        settle(page, 800)
        assert "#lora_skip" in host.multipliers and "picture.audio.safetensors" in host.multipliers
        picture = line(page, "picture.safetensors")
        assert "lb-li-off" in picture.get_attribute("class")
        assert "nothing to apply" in picture.locator(".lb-mode-pill").inner_text()

        page.locator('[data-lb="av"]').click()
        page.locator(".lb-menu-portal button", has_text="normal").click()
        settle(page, 800)
        assert host.selected == AV_SELECTED and host.multipliers == AV_MULTIPLIERS
        assert page.locator(".lb-li.lb-li-off").count() == 0
        assert problems == []

    def test_grouping_lines_that_differ_asks_whose_settings_to_keep(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        page.locator('[data-lb="select"]').click()
        line(page, "picture.safetensors").click()
        line(page, "sound.safetensors").click()
        assert "2 rows selected" in page.locator(".lb-bulk").inner_text()
        page.locator(".lb-bulk button", has_text="Group").click()
        page.wait_for_selector(".lb-dialog .lb-opt")
        page.locator(".lb-dialog .lb-opt").nth(1).click()          # sound's 0.7;0.7
        page.locator(".lb-dialog button.lb-primary").click()
        settle(page, 800)

        assert "#lora_group A picture.safetensors" in host.multipliers
        assert "#lora_group A sound.safetensors" in host.multipliers
        tokens = tokens_by_lora(host)
        assert tokens["picture.safetensors"] == tokens["sound.safetensors"] == "0.7;0.7"
        group = page.locator(".lb-li-group")
        assert group.count() == 1 and group.locator(".lb-li-member").count() == 2
        assert page.locator(".lb-li").count() == 5             # 3 lines + 2 members
        assert problems == []

    def test_a_group_bakes_at_a_compression_level_and_unbakes(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host, "0.8;0.5 0.6;0.6 0.6;0.6 1,1,0.875,0.875,0.25,0.25,0,0;0"
                             "\n#lora_group A picture.safetensors\n#lora_group A sound.safetensors")
        page.locator(".lb-li-ghead .lb-li-name").click()
        settle(page, 300)
        page.locator(".lb-li-editor button", has_text="Bake to save memory").click()
        page.wait_for_selector(".lb-dialog .lb-opt .lb-opt-title:has-text('keeps')", timeout=5000)
        dialog = page.locator(".lb-dialog")
        titles = dialog.locator(".lb-opt .lb-opt-title").all_text_contents()
        assert [title.split(" · ")[0] for title in titles] == [
            "Low compression", "Medium compression", "High compression", "Exact"]
        # Each level measured: what it keeps and weighs, before anything is built.
        assert all(" · keeps " in title for title in titles[:3])
        assert dialog.locator('.lb-opt[data-level="low"] input').is_checked()
        assert dialog.locator(".lb-opt[data-level='low'] .lb-opt-big").inner_text().endswith("KB")
        # Beside how a bake was sized before: the highest-rank LoRA, picture's 8.
        assert "Matching the highest rank (8)" in dialog.locator(".lb-matched").inner_text()
        dialog.locator('.lb-opt[data-level="medium"]').click()
        page.locator(".lb-dialog button.lb-primary").click()
        settle(page, 800)
        assert any(value.startswith("_lora_browser/_bakes/") and value.endswith(".q990.safetensors")
                   for value in host.selected)
        assert "picture.safetensors" not in host.selected
        # The level picked is the one Shrink and Bake use from now on.
        assert host.plugin._metadata.compression == "medium"

        wait_until_built(page, host)
        assert page.locator(".lb-li-ghead .lb-bake-pill").inner_text().startswith("Baked 99%")
        assert page.locator(".lb-li-editor .lb-load").inner_text().startswith("Medium compression (99%): ")

        # Exact keeps every LoRA as it is: here they share no layer, rank 8.
        page.locator(".lb-li-editor button", has_text="Change size").click()
        page.wait_for_selector(".lb-dialog .lb-opt .lb-opt-title:has-text('keeps')", timeout=5000)
        assert page.locator('.lb-dialog .lb-opt[data-level="medium"] .lb-opt-title').inner_text().endswith("· now")
        page.locator('.lb-dialog .lb-opt[data-level="exact"]').click()
        page.locator(".lb-dialog button.lb-primary", has_text="Rebuild").click()
        settle(page, 800)
        assert any(value.endswith(".r8.safetensors") for value in host.selected)

        page.locator(".lb-li-editor button", has_text="Unbake").click()
        settle(page, 800)
        assert "picture.safetensors" in host.selected and "sound.safetensors" in host.selected
        assert page.locator(".lb-li-ghead .lb-bake-pill").count() == 0
        assert problems == []

    def test_built_files_lists_them_and_deletes_what_nothing_uses(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        line(page, "both.safetensors").locator(".lb-li-name").click()
        page.locator(".lb-li-editor .lb-seg-visual").click()
        settle(page, 600)
        wait_until_built(page, host)
        page.locator(".lb-li-editor .lb-seg-normal").click()
        settle(page, 800)

        link = page.locator('[data-lb="built"]')
        assert link.is_visible() and link.inner_text().startswith("Built files:")
        link.click()
        page.wait_for_selector(".lb-dialog .lb-table")
        table = page.locator(".lb-dialog .lb-table").inner_text()
        assert "both.visual.safetensors" in table and "nothing" in table
        page.locator(".lb-dialog button.lb-left", has_text="Delete unused").click()
        page.wait_for_selector(".lb-dialog :text('Nothing is built')", timeout=5000)
        page.locator(".lb-dialog button.lb-primary").click()
        assert page.locator(".lb-dialog").count() == 0
        settle(page, 800)
        assert not page.locator('[data-lb="built"]').is_visible()
        assert problems == []

    def test_shrink_shows_its_plan_then_bakes_the_stack_down(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host, SHRINK_MULTIPLIERS)
        page.locator('[data-lb="shrink"]').click()
        page.wait_for_selector(".lb-dialog .lb-shrink-file", timeout=5000)
        dialog = page.locator(".lb-dialog")
        assert dialog.locator(".lb-shrink-lead").inner_text().startswith("3 LoRAs into 1 file")
        assert "WanGP loads 2 files instead of 4" in dialog.locator(".lb-shrink-lead").inner_text()
        assert dialog.locator(".lb-shrink-head strong").inner_text() == "At one strength"
        # Compression: each level measured, the one last picked chosen.
        levels = dialog.locator(".lb-shrink-levels .lb-opt")
        assert levels.count() == 3 and dialog.locator('.lb-opt[data-level="low"] input').is_checked()
        assert " · keeps " in dialog.locator(".lb-shrink-head .lb-shrink-size").inner_text()
        low = dialog.locator(".lb-shrink-head .lb-shrink-size").inner_text()
        dialog.locator('.lb-opt[data-level="high"]').click()
        high = dialog.locator(".lb-shrink-head .lb-shrink-size").inner_text()
        assert high != low and high.startswith("3 LoRAs → 1 file · keeps ")
        assert "as Shrink did before" in dialog.locator(".lb-matched").inner_text()
        details = dialog.locator(".lb-shrink-file .lb-shrink-detail").all_inner_texts()
        assert details == ["at 0.8", "at 0.6", "at 0.7"]
        # What stays, and why, a tap away.
        kept = dialog.locator(".lb-shrink-kept")
        assert kept.locator("summary").inner_text() == "1 LoRA stays as it is"
        kept.locator("summary").click()
        assert kept.locator(".lb-shrink-detail").inner_text() == "No other LoRA runs this schedule."
        # Asking changed nothing.
        assert host.multipliers == SHRINK_MULTIPLIERS

        dialog.locator("button.lb-primary", has_text="Shrink 3 LoRAs").click()
        settle(page, 800)
        assert len(host.selected) == 2 and host.selected[1] == "sched.safetensors"
        assert host.selected[0].startswith("_lora_browser/_bakes/") and host.selected[0].endswith(".q950.safetensors")
        assert host.plugin._metadata.compression == "high"
        assert "#lora_weight A 0.8 both.safetensors" in host.multipliers
        head = page.locator(".lb-li-ghead")
        assert head.locator(".lb-li-label").inner_text() == "Shrunk A"
        assert "3 LoRAs in one file" in head.inner_text()
        assert head.locator(".lb-bake-pill").inner_text() == "Shrink queued"
        assert page.locator(".lb-li-member .lb-li-shared").all_inner_texts() == [
            "baked in at 0.8", "baked in at 0.6", "baked in at 0.7"]

        wait_until_built(page, host)
        assert head.locator(".lb-bake-pill").inner_text().startswith("Shrunk 95%")
        assert problems == []

    def test_a_shrunk_row_unshrinks_each_lora_back_to_its_strength(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host, SHRINK_MULTIPLIERS)
        page.locator('[data-lb="shrink"]').click()
        page.wait_for_selector(".lb-dialog .lb-shrink-file", timeout=5000)
        page.locator(".lb-dialog button.lb-primary").click()
        settle(page, 800)
        page.locator(".lb-li-ghead .lb-li-name").click()
        settle(page, 300)
        editor = page.locator(".lb-li-editor")
        # A shrunk group's LoRAs keep the modes they were baked in; there is
        # no group to add to, and Unshrink stands where Ungroup would.
        assert editor.locator(".lb-member .lb-seg").count() == 0
        assert editor.locator(".lb-ungroup").count() == 0
        assert "baked in at 0.8" in editor.locator(".lb-member-note").first.inner_text()
        editor.locator("button.lb-unshrink").first.click()
        settle(page, 800)
        assert host.selected == list(AV_SELECTED)
        assert host.multipliers.split("\n")[0] == SHRINK_MULTIPLIERS
        assert page.locator(".lb-li-ghead").count() == 0
        assert problems == []

    def test_shrink_bakes_a_file_per_phase_where_strengths_differ(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host, PHASE_SHRINK_MULTIPLIERS)
        page.locator('[data-lb="shrink"]').click()
        page.wait_for_selector(".lb-dialog .lb-shrink-file", timeout=5000)
        dialog = page.locator(".lb-dialog")
        lead = dialog.locator(".lb-shrink-lead").inner_text()
        assert lead.startswith("3 LoRAs into 2 files") and "WanGP loads 3 files instead of 4" in lead
        assert dialog.locator(".lb-shrink-head strong").inner_text() == "One strength in each phase"
        assert "3 LoRAs → 2 files, one per phase · keeps " in dialog.locator(".lb-shrink-head").inner_text()
        assert dialog.locator(".lb-shrink-phase").all_text_contents() == [
            "Phase 1's file runs 1;0 · phase 1 only", "Phase 2's file runs 0;1 · phase 2 only"]
        assert dialog.locator(".lb-shrink-file .lb-shrink-detail").all_text_contents() == [
            "phase 1 0.8, phase 2 0.5", "phase 1 0.6, phase 2 0.6", "phase 1 0.3, phase 2 0.7"]
        # These tiny LoRAs share few layers: two files at rank 8 outweigh them.
        assert "once per phase" in dialog.locator(".lb-shrink-more").inner_text()
        assert host.multipliers == PHASE_SHRINK_MULTIPLIERS

        dialog.locator("button.lb-primary", has_text="Shrink 3 LoRAs").click()
        settle(page, 800)
        first, second, rest = host.selected
        assert first.endswith(".q999.p1.safetensors") and second.endswith(".q999.p2.safetensors")
        assert rest == "sched.safetensors"
        tokens = tokens_by_lora(host)
        assert (tokens[first], tokens[second]) == ("1;0", "0;1")
        assert "#lora_weight A 0.8;0.5 both.safetensors" in host.multipliers
        head = page.locator(".lb-li-ghead")
        assert "3 LoRAs in a file per phase" in head.inner_text()
        # Each phase's cell shows what that phase's own file runs.
        assert head.locator(".lb-li-ph").all_text_contents() == ["1", "1"]
        assert page.locator(".lb-li-member .lb-li-shared").all_text_contents() == [
            "baked in at P1 0.8, P2 0.5", "baked in at P1 0.6, P2 0.6", "baked in at P1 0.3, P2 0.7"]
        wait_until_built(page, host)
        assert head.locator(".lb-bake-pill").inner_text().startswith("Shrunk 99.9%")

        page.locator(".lb-li-ghead .lb-li-name").click()
        settle(page, 300)
        editor = page.locator(".lb-li-editor")
        sections = editor.locator(".lb-track-phase")
        assert sections.locator(".lb-track-name").all_text_contents() == ["Phase 1 file", "Phase 2 file"]
        # A phase's file is edited in its own phase; the other is locked at 0.
        own = sections.nth(0).locator(".lb-phase-strip .lb-chip")
        assert "lb-on" in own.nth(0).get_attribute("class") and own.nth(1).is_disabled()
        other = sections.nth(1).locator(".lb-phase-strip .lb-chip")
        assert other.nth(0).is_disabled() and "lb-on" in other.nth(1).get_attribute("class")
        assert "WanGP loads a file per phase" in editor.locator(".lb-load").inner_text()

        # Phase 1's file takes a pasted schedule in phase 1 only.
        line(page, "sched.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        page.locator(".lb-li-editor button.lb-clip-copy").click()
        page.locator(".lb-li-ghead .lb-li-name").click()
        settle(page, 300)
        page.locator(".lb-li-editor .lb-track-phase").nth(0).locator("button.lb-clip-paste").click()
        settle(page, 800)
        tokens = tokens_by_lora(host)
        assert (tokens[first], tokens[second]) == ("1,1,0.875,0.875,0.25,0.25,0,0;0", "0;1")
        assert "stays 0 in the others" in page.locator('[data-lb="status"]').inner_text()

        # Unshrunk, each LoRA runs phase 1's schedule at its phase 1 weight,
        # and phase 2 as it did.
        page.locator(".lb-li-editor button.lb-unshrink").first.click()
        settle(page, 800)
        assert host.selected == list(AV_SELECTED)
        assert tokens_by_lora(host)["both.safetensors"] == "0.8,0.8,0.7,0.7,0.2,0.2,0,0;0.5"
        assert tokens_by_lora(host)["sound.safetensors"].endswith(";0.7")
        assert problems == []

    def test_a_lora_beside_its_shrunk_file_and_then_its_double(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host, SHRINK_MULTIPLIERS)
        page.locator('[data-lb="shrink"]').click()
        page.wait_for_selector(".lb-dialog .lb-shrink-file", timeout=5000)
        page.locator(".lb-dialog button.lb-primary").click()
        settle(page, 800)
        bake = host.selected[0]
        # Shrinking again waits for the shrunk stack to be taken apart.
        assert page.locator('[data-lb="shrink"]').is_disabled()
        # Its tile shows it inside Shrunk A; a click adds it on its own as well.
        tile = page.locator('.lb-tile[data-id="both.safetensors"]')
        assert tile.locator(".lb-inside").inner_text() == "A"
        tile.click()
        settle(page, 800)
        assert host.selected == [bake, "sched.safetensors", "both.safetensors"]
        assert "applies twice now" in page.locator('[data-lb="status"]').inner_text()
        assert line(page, "both.safetensors").count() == 1

        # Unshrunk, both comes back at what it brought; the copy beside it is
        # a double: off, its switch locked, Remove its only way out.
        page.locator(".lb-li-ghead .lb-li-name").click()
        settle(page, 300)
        page.locator(".lb-li-editor button.lb-unshrink").first.click()
        settle(page, 800)
        assert host.selected[:3] == ["both.safetensors", "picture.safetensors", "sound.safetensors"]
        assert "#lora_double" in host.multipliers
        double = page.locator('.lb-li[data-key="d:both.safetensors"]')
        assert double.count() == 1 and double.locator(".lb-switch").is_disabled()
        assert double.locator(".lb-double-pill").text_content() == "Double · not applied"
        assert not page.locator('[data-lb="shrink"]').is_disabled()
        double.locator(".lb-li-name").click()
        settle(page, 300)
        assert "already in the stack" in page.locator(".lb-li-editor .lb-off-double").inner_text()
        page.locator(".lb-li-editor button.lb-remove").click()
        settle(page, 800)
        assert "#lora_double" not in host.multipliers and "both.safetensors" in host.selected
        assert problems == []

    def test_a_phase_file_applies_audio_only_as_a_copy_of_itself(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host, PHASE_SHRINK_MULTIPLIERS)
        page.locator('[data-lb="shrink"]').click()
        page.wait_for_selector(".lb-dialog .lb-shrink-file", timeout=5000)
        page.locator(".lb-dialog button.lb-primary").click()
        settle(page, 800)
        wait_until_built(page, host)
        first = host.selected[0]
        page.locator(".lb-li-ghead .lb-li-name").click()
        settle(page, 300)
        section = page.locator(".lb-li-editor .lb-track-phase").nth(0)
        assert section.locator(".lb-file-mode .lb-seg-normal").get_attribute("aria-checked") == "true"
        section.locator(".lb-file-mode .lb-seg-audio").click()
        settle(page, 800)
        audio = host.selected[0]
        assert audio == first.replace(".p1.safetensors", ".p1.audio.safetensors")
        assert f"#lora_group A {audio}" in host.multipliers
        assert "applies audio only now" in page.locator('[data-lb="status"]').inner_text()
        section = page.locator(".lb-li-editor .lb-track-phase").nth(0)
        assert section.locator(".lb-file-mode .lb-seg-audio").get_attribute("aria-checked") == "true"
        assert "P1 audio only" in page.locator(".lb-li-ghead").text_content()
        # Only the copy is built: the phase file is there already.
        assert [job["key"] for job in host.plugin._builder.status()["queued"]] == [audio]
        wait_until_built(page, host)
        assert page.locator(".lb-li-ghead .lb-bake-pill").inner_text().startswith("Shrunk 99.9%")
        # Normal brings the phase file back as it is.
        section.locator(".lb-file-mode .lb-seg-normal").click()
        settle(page, 800)
        assert host.selected[0] == first
        assert problems == []

    def test_a_deleted_built_file_leaves_its_recipe(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host, SHRINK_MULTIPLIERS)
        page.locator('[data-lb="shrink"]').click()
        page.wait_for_selector(".lb-dialog .lb-shrink-file", timeout=5000)
        page.locator(".lb-dialog button.lb-primary").click()
        settle(page, 800)
        wait_until_built(page, host)
        baked = host.selected[0]
        page.locator(".lb-li-ghead .lb-li-name").click()
        settle(page, 300)
        page.locator(".lb-li-editor button.lb-unshrink").first.click()
        settle(page, 800)

        page.locator('[data-lb="built"]').click()
        page.wait_for_selector(".lb-dialog .lb-table")
        row = page.locator(".lb-dialog .lb-table tbody tr", has=page.locator(f'td[title="{baked}"]'))
        assert "Shrunk file, low compression (99.9%)" in row.inner_text()
        row.locator("button.lb-built-delete").click()
        page.wait_for_selector(".lb-dialog .lb-built-recipes", timeout=5000)
        recipes = page.locator(".lb-dialog .lb-built-recipes")
        # Recipes outlive their files, so earlier tests' are listed too.
        assert recipes.locator("summary").inner_text().startswith("Recipes kept for ")
        recipes.locator("summary").click()
        assert baked.split("/")[-1] in recipes.inner_text()
        page.locator(".lb-dialog button.lb-primary").click()
        assert problems == []

    def test_a_schedule_is_copied_and_pasted_onto_others(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        sched = AV_MULTIPLIERS.split()[3]
        line(page, "sched.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        editor = page.locator(".lb-li-editor")
        assert editor.locator(".lb-clip-label").inner_text() == "Strength and schedule"
        editor.locator("button.lb-clip-copy").click()
        assert page.locator('[data-lb="status"]').inner_text().startswith(
            f"Copied sched.safetensors's strength and schedule, x{sched}")
        # Its own Paste has nothing new to give it.
        assert editor.locator("button.lb-clip-paste").is_disabled()

        line(page, "picture.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        paste = page.locator(".lb-li-editor button.lb-clip-paste")
        assert paste.get_attribute("title") == f"Paste x{sched} from sched.safetensors"
        paste.click()
        settle(page, 800)
        assert tokens_by_lora(host)["picture.safetensors"] == sched
        assert page.locator('[data-lb="status"]').inner_text() == f"Pasted x{sched} from sched.safetensors onto 1 LoRA."
        # Now the same: nothing more to paste there.
        assert page.locator(".lb-li-editor button.lb-clip-paste").is_disabled()

        # Several at once, from Select.
        page.locator(".lb-li-editor button.lb-done").click()
        settle(page, 300)
        page.locator('[data-lb="select"]').click()
        line(page, "both.safetensors").click()
        line(page, "sound.safetensors").click()
        bulk = page.locator(".lb-bulk button.lb-bulk-paste")
        assert bulk.inner_text().startswith("Paste x1,1,0.875")
        bulk.click()
        settle(page, 800)
        tokens = tokens_by_lora(host)
        assert tokens["both.safetensors"] == tokens["sound.safetensors"] == sched
        assert page.locator('[data-lb="status"]').inner_text().endswith("onto 2 LoRAs.")
        page.locator(".lb-bulk button", has_text="Done").click()
        assert problems == []

    def test_cards_copy_and_paste_from_their_top_line(self, av_panel):
        """A card at rest is as tall as its picture: its Copy and Paste are
        icons in its top line, not a line of their own."""
        page, host, problems = av_panel
        reset_av(page, host)
        page.locator('[data-lb="viewsw"] button[data-view="cards"]').click()
        settle(page, 600)
        sched = page.locator('.lb-row[data-id="sched.safetensors"]')
        assert sched.locator(".lb-clip-label").count() == 0
        sched.locator(".lb-row-top button.lb-clip-copy").click()
        picture = page.locator('.lb-row[data-id="picture.safetensors"]')
        picture.locator(".lb-row-top button.lb-clip-paste").click()
        settle(page, 800)
        assert tokens_by_lora(host)["picture.safetensors"] == AV_MULTIPLIERS.split()[3]
        assert problems == []

    def test_the_view_is_remembered(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        page.locator('[data-lb="viewsw"] button[data-view="cards"]').click()
        settle(page, 700)
        assert page.locator(".lb-row").count() == 4 and page.locator(".lb-li").count() == 0
        assert host.plugin._metadata.stack_view == "cards"
        page.reload()
        page.wait_for_selector(".lb-row", timeout=15000)
        settle(page, 300)
        assert page.locator('[data-lb="viewsw"] button[data-view="cards"]').get_attribute("aria-checked") == "true"
        assert problems == []

    def test_the_list_fits_a_phone(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        page.set_viewport_size({"width": 390, "height": 900})
        try:
            settle(page, 400)
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            assert not page.locator(".lb-li-head").is_visible()
            # Each phase carries its own label once the columns are gone.
            label = page.evaluate("""() => getComputedStyle(
                document.querySelector('.lb-li[data-key="both.safetensors"] .lb-li-ph'), '::before').content""")
            assert "P1" in label
        finally:
            page.set_viewport_size({"width": 1100, "height": 1000})
            settle(page, 300)
        assert problems == []

    def test_changing_side_keeps_the_editor_as_it_was(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        line(page, "sched.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        editor = page.locator(".lb-li-editor")
        assert per_step(editor)
        pick(page, editor, 3)
        # The file it loads is renamed; the row, and the step selected on it,
        # are not.
        page.locator(".lb-li-editor .lb-seg-visual").click()
        settle(page, 900)
        assert host.selected[3] == "_lora_browser/sched.visual.safetensors"
        assert per_step(editor)
        assert picked(editor) == ["3"]
        assert problems == []

    def test_an_open_line_edits_on_its_own_tools_and_done_closes_it(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        line(page, "both.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        editor = page.locator(".lb-li-editor")
        # The line above has the picture, name and switch; the editor opens on
        # its tools, and has a section for the strength.
        assert editor.locator(".lb-row-thumb, .lb-row-top, button.lb-switch").count() == 0
        tools = [text.strip() for text in editor.locator(".lb-toolbar-row button").all_inner_texts()]
        assert tools == ["Full screen", "Inspect", "Remove"]
        assert editor.locator(".lb-ed-title").first.inner_text().lower() == "strength"
        # Collapse all closes it, as Done does; neither changes anything.
        before = native(page)
        collapse = page.locator('[data-lb="collapse-all"]')
        assert not collapse.is_disabled()
        collapse.click()
        settle(page, 300)
        assert page.locator(".lb-li-editor").count() == 0
        assert collapse.is_disabled()
        assert native(page) == before
        assert problems == []

    def test_full_screen_from_the_list_comes_back_to_the_open_line(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        line(page, "sched.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        before = native(page)
        page.locator(".lb-li-editor .lb-toolbar-row button.lb-full").click()
        settle(page, 600)
        sheet = page.locator(".lb-sheet")
        assert sheet.count() == 1
        assert sheet.locator(".lb-sheet-name").inner_text() == "sched.safetensors"
        assert page.locator(".lb-li-editor .lb-full-note").count() == 1
        # Focus starts on the way out.
        assert "lb-full" in page.evaluate("document.activeElement.className")
        sheet.locator(".lb-sheet-head button.lb-full").click()
        settle(page, 500)
        assert page.locator(".lb-sheet").count() == 0
        assert page.locator('.lb-li-editor .lb-row[data-id="sched.safetensors"] .lb-bars').count() == 1

        # Done in full screen closes the LoRA altogether.
        page.locator(".lb-li-editor .lb-toolbar-row button.lb-full").click()
        settle(page, 600)
        page.locator(".lb-sheet .lb-sheet-head button.lb-done").click()
        settle(page, 500)
        assert page.locator(".lb-sheet").count() == 0
        assert page.locator(".lb-li-editor").count() == 0
        assert native(page) == before
        assert problems == []

    def test_an_open_line_fits_a_phone(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        page.set_viewport_size({"width": 390, "height": 900})
        try:
            settle(page, 300)
            line(page, "sched.safetensors").locator(".lb-li-name").click()
            settle(page, 400)
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            editor = page.locator(".lb-li-editor")
            # Big targets, and the slider on a line of its own above the number.
            for button in editor.locator(".lb-toolbar-row button").all():
                assert button.bounding_box()["height"] >= 44
            weight = editor.locator(".lb-weight-steps")
            slider = weight.locator("input[type=range]").bounding_box()
            number = weight.locator("input.lb-number").bounding_box()
            assert number["y"] >= slider["y"] + slider["height"] - 1
            # One strength and Per step share the width.
            seg = editor.locator(".lb-kind-seg").bounding_box()
            assert seg["width"] >= editor.locator(".lb-strength").bounding_box()["width"] - 24
        finally:
            page.set_viewport_size({"width": 1100, "height": 1000})
            settle(page, 300)
        assert problems == []

    def test_separate_strengths_edit_picture_and_sound_apart(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host)
        line(page, "both.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        page.locator(".lb-li-editor .lb-seg-separate").click()
        settle(page, 900)
        visual, sound = "_lora_browser/both.visual.safetensors", "_lora_browser/both.sound.safetensors"
        assert host.selected[:2] == [visual, sound]
        # One line in the list, one editor with a section per side.
        assert page.locator(".lb-li").count() == 4
        sections = page.locator(".lb-li-editor .lb-track")
        assert sections.count() == 2
        assert sections.nth(0).locator(".lb-track-name").inner_text().lower() == "picture"
        assert sections.nth(1).locator(".lb-track-name").inner_text().lower() == "sound"
        # The sound side's own strength moves only the sound half.
        number = sections.nth(1).locator(".lb-weight-main input[type=number]")
        number.fill("0.3")
        number.press("Enter")
        settle(page, 900)
        tokens = tokens_by_lora(host)
        assert tokens[visual] == "0.8;0.5" and tokens[sound].startswith("0.3")
        cells = line(page, "both.safetensors").locator(".lb-li-pair").first.locator(".lb-li-side code")
        assert cells.all_inner_texts() == ["0.8", "0.3"]
        host.plugin._builder.run_pending()
        assert problems == []

    def test_a_group_takes_picture_and_sound_strengths(self, av_panel):
        page, host, problems = av_panel
        reset_av(page, host, "0.8;0.5 0.6;0.6 0.6;0.6 1,1,0.875,0.875,0.25,0.25,0,0;0"
                             "\n#lora_group A both.safetensors\n#lora_group A sound.safetensors")
        page.locator(".lb-li-ghead .lb-li-name").click()
        settle(page, 300)
        page.locator(".lb-li-editor .lb-seg-separate").click()
        settle(page, 900)
        assert "#lora_group A _lora_browser/both.sound.safetensors" in host.multipliers
        assert page.locator(".lb-li-editor .lb-track").count() == 2
        assert "picture and sound" in page.locator(".lb-li-ghead .lb-li-sub").inner_text()
        strengths = page.locator(".lb-li-editor .lb-extra-line", has_text="Strengths")
        strengths.locator(".lb-seg-normal").click()
        settle(page, 900)
        assert "sound.safetensors" in host.selected and ".sound.safetensors" not in host.multipliers
        host.plugin._builder.run_pending()
        assert problems == []


# ------------------------------------------------------------------ compare


def _box(kind, payload):
    import struct
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def mp4_with_settings(settings):
    """A file shaped like WanGP's MP4s: the settings in the comment tag, after
    the video, the way an encoder that does not move its index leaves it."""
    import struct
    text = json.dumps(settings).encode("utf-8") + b" " * 64    # a reserved slot's padding
    data = _box(b"data", struct.pack(">II", 1, 0) + text)
    ilst = _box(b"ilst", _box(b"\xa9cmt", data))
    meta = _box(b"meta", b"\0\0\0\0" + _box(b"hdlr", b"\0" * 8 + b"mdirappl" + b"\0" * 9) + ilst)
    moov = _box(b"moov", _box(b"udta", meta))
    return _box(b"ftyp", b"isom\0\0\2\0isomiso2mp41") + _box(b"mdat", b"\0" * 4096) + moov


def mkv_with_settings(settings):
    text = json.dumps(settings).encode("utf-8")
    size = bytes([0x40 | (len(text) >> 8), len(text) & 0xFF])
    tag = b"\x45\xa3\x87COMMENT" + b"\x44\x87" + size + text
    return b"\x1a\x45\xdf\xa3" + b"\0" * 2048 + b"\x12\x54\xc3\x67" + tag


#: A gallery of three: the one selected first, an older one, the newest.
COMPARE_GALLERY = [
    ("one.webm", ["lora_01", "lora_02", "lora_03", "lora_04", "lora_05", "lora_06"],
     "0.7 1,1,0.875,0.875,0.25,0.25,0,0 0.5 0.6 -1 0.4"),
    ("two.webm", ["lora_01"], "1"),
    ("three.webm", ["lora_01", "lora_02", "lora_03", "lora_04", "lora_05", "lora_07"],
     "0.85 1,1,0.95,0.95,0.4,0.25,0,0 0.8,0.8,0.6,0.5,0.5,0.3,0.2,0.2 0.6 -2 0.5"),
]
#: The prompt each was made with: the newest reworded, the second none.
COMPARE_PROMPTS = {
    "one.webm": "a red fox runs through the snow",
    "two.webm": "",
    "three.webm": "a grey fox runs through the snow at dusk",
}


def _video(path):
    """A real second of video where ffmpeg can make one; else bytes."""
    import shutil
    import subprocess
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg"):
        made = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=8",
             "-t", "1", "-c:v", "libvpx", "-b:v", "200k", str(path)],
            check=False,
        )
        if made.returncode == 0:
            return True
    path.write_bytes(b"\0" * 512)
    return False


def _settings(names, multipliers, prompt=""):
    return {"activated_loras": [name + ".safetensors" for name in names], "loras_multipliers": multipliers,
            "num_inference_steps": 8, "guidance_phases": 1, "model_type": "browser_model", "prompt": prompt}


@pytest.fixture(scope="module")
def compare_panel(chromium, tmp_path_factory):
    root = tmp_path_factory.mktemp("browser-compare")
    state = dict(STATE)
    state["gen"] = {
        "file_list": [str(root / "out" / name) for name, _, _ in COMPARE_GALLERY],
        "file_settings_list": [_settings(names, text, COMPARE_PROMPTS[name]) for name, names, text in COMPARE_GALLERY],
        "selected": 0,
        "last_selected": False,
    }
    host = _Host(root, view="list", state=state)
    host.steps = 8
    host.served_root = str(root)
    # This WanGP gave the panel its prompt box.
    host.plugin._instance(INSTANCE).prompt_writable = True
    host.real_videos = all([_video(root / "out" / name) for name, _, _ in COMPARE_GALLERY])
    with _open_panel(chromium, host) as opened:
        yield opened + (root,)


def open_compare(page):
    page.locator('[data-lb="compare"]').click()
    page.wait_for_selector(".lb-cmp .lb-cmp-row", timeout=5000)
    settle(page, 300)
    return page.locator(".lb-cmp")


def close_compare(page):
    # The first Escape may only put Apply's choice away.
    for _ in range(3):
        if not page.locator(".lb-cmp").count():
            return
        page.keyboard.press("Escape")
        settle(page, 400)


def cmp_row(page, name):
    return page.locator(".lb-cmp-row", has=page.locator(".lb-cmp-name", has_text=name))


def cmp_sub(page, side, text):
    """Wait for a side to show the video its caption starts with."""
    page.wait_for_function(
        "([side, text]) => (document.querySelector('.lb-cmp-' + side + ' .lb-cmp-sub') || {}).textContent"
        "?.startsWith(text)", arg=[side, text], timeout=5000)


def cmp_apply(page, what):
    """Apply, then which part of the right side: LoRA values, Prompt or Both."""
    page.locator(".lb-cmp-apply").click()
    page.locator(".lb-cmp-choices button", has_text=what).click()


def drop_on(page, side, name, data, kind):
    """A file dropped on a side, the way a desktop drag delivers it."""
    page.evaluate("""([side, name, bytes, kind]) => {
      const transfer = new DataTransfer();
      transfer.items.add(new File([new Uint8Array(bytes)], name, { type: kind }));
      const column = document.querySelector('.lb-cmp-' + side);
      for (const type of ['dragover', 'drop']) {
        column.dispatchEvent(new DragEvent(type, { dataTransfer: transfer, bubbles: true, cancelable: true }));
      }
    }""", [side, name, list(data), kind])


def cell_class(row, side):
    classes = row.locator(f".lb-cmp-cell-{side}").get_attribute("class").split()
    return next((c for c in classes if c in ("lb-c-more", "lb-c-less", "lb-c-same")), "")


def bar_classes(row, side):
    return row.locator(f".lb-cmp-cell-{side} .lb-cmp-bar").evaluate_all(
        "bars => bars.map(bar => ['lb-c-more', 'lb-c-less', 'lb-c-same'].find(c => bar.classList.contains(c)))")


class TestCompareInTheBrowser:
    """Two videos' recipes side by side, coloured by which applies more."""

    def test_it_opens_over_wangp_with_both_videos_and_every_lora(self, compare_panel):
        page, host, problems, _ = compare_panel
        before = native(page)
        try:
            dialog = open_compare(page)
            assert dialog.get_attribute("role") == "dialog"
            # A pop-up with WanGP still showing round it.
            box = dialog.bounding_box()
            assert box["x"] >= 15 and box["y"] >= 15
            assert page.locator(".lb-cmp-left .lb-cmp-sub").inner_text() == "1 of 3 · one.webm"
            assert page.locator(".lb-cmp-right .lb-cmp-sub").inner_text() == "3 of 3 · three.webm"
            assert page.locator(".lb-cmp-left video").get_attribute("src").endswith("/out/one.webm")
            names = page.locator(".lb-cmp-row .lb-cmp-name").all_inner_texts()
            # What differs first; lora_04, the same on both sides, last.
            assert names == ["Prompt"] + [f"lora_0{i}.safetensors" for i in (1, 2, 3, 5, 6, 7, 4)]
            # Looking changes nothing.
            assert native(page) == before
        finally:
            close_compare(page)
        assert problems == []

    def test_each_side_says_whether_it_applies_more_or_less(self, compare_panel):
        page, _, _, _ = compare_panel
        try:
            open_compare(page)
            one = cmp_row(page, "lora_01")
            assert (cell_class(one, "left"), cell_class(one, "right")) == ("lb-c-less", "lb-c-more")
            assert one.locator(".lb-cmp-cell-left .lb-cmp-val").inner_text().startswith("0.7")
            # The same is neutral, and says so.
            four = cmp_row(page, "lora_04")
            assert (cell_class(four, "left"), cell_class(four, "right")) == ("lb-c-same", "lb-c-same")
            assert "same" in four.locator(".lb-cmp-note").inner_text()
            # More is the higher number: -1 is more than -2.
            five = cmp_row(page, "lora_05")
            assert (cell_class(five, "left"), cell_class(five, "right")) == ("lb-c-more", "lb-c-less")
            # Per step, step by step.
            two = cmp_row(page, "lora_02")
            assert bar_classes(two, "right") == ["lb-c-same"] * 2 + ["lb-c-more"] * 3 + ["lb-c-same"] * 3
            assert bar_classes(two, "left") == ["lb-c-same"] * 2 + ["lb-c-less"] * 3 + ["lb-c-same"] * 3
            # One strength against per step: that strength at every step.
            three = cmp_row(page, "lora_03")
            assert bar_classes(three, "right") == ["lb-c-more"] * 3 + ["lb-c-same"] * 2 + ["lb-c-less"] * 3
            assert "One strength vs per step" in three.locator(".lb-cmp-note").inner_text()
            # A LoRA one side does not have counts as 0 there.
            six = cmp_row(page, "lora_06")
            assert (cell_class(six, "left"), cell_class(six, "right")) == ("lb-c-more", "lb-c-less")
            assert six.locator(".lb-cmp-cell-right").inner_text() == "Not in this video"
            seven = cmp_row(page, "lora_07")
            assert seven.locator(".lb-cmp-cell-left").inner_text() == "Not in this video"
            assert cell_class(seven, "right") == "lb-c-more"
        finally:
            close_compare(page)

    def test_what_differs_comes_first_in_gold_and_stays_put(self, compare_panel):
        page, _, _, _ = compare_panel
        try:
            open_compare(page)
            divider = page.locator(".lb-cmp-divider")
            assert divider.locator("span").first.text_content() == "The same on both sides"
            assert divider.locator(".lb-cmp-divider-count").inner_text() == "1"
            # The divider stands between the two: lora_04 is after it.
            assert page.evaluate("""() => {
              const divider = document.querySelector('.lb-cmp-divider');
              const four = [...document.querySelectorAll('.lb-cmp-row')].find(row =>
                row.querySelector('.lb-cmp-name').textContent === 'lora_04.safetensors');
              return !!(divider.compareDocumentPosition(four) & Node.DOCUMENT_POSITION_FOLLOWING);
            }""")
            # Gold on the right side of everything that differs, whichever way.
            gold = page.locator(".lb-cmp-row:has(.lb-cmp-cell-right.lb-cmp-changed) .lb-cmp-name").all_inner_texts()
            assert gold == ["Prompt"] + [f"lora_0{i}.safetensors" for i in (1, 2, 3, 5, 6, 7)]
            assert page.evaluate("""() => getComputedStyle(document.querySelector(
              '.lb-cmp-row .lb-cmp-cell-right.lb-cmp-changed')).backgroundImage""").startswith("linear-gradient")
            # Over the green or red: lora_01's right side is both.
            one_right = cmp_row(page, "lora_01").locator(".lb-cmp-cell-right").get_attribute("class").split()
            assert "lb-c-more" in one_right and "lb-cmp-changed" in one_right
            four = cmp_row(page, "lora_04")
            assert "lb-cmp-changed" not in four.locator(".lb-cmp-cell-right").get_attribute("class")
            # Edits recolour at once, but no row moves under the finger.
            four.locator(".lb-cmp-cell-right button.lb-cmp-nudge").nth(1).click()
            settle(page, 200)
            assert "lb-cmp-changed" in four.locator(".lb-cmp-cell-right").get_attribute("class")
            assert page.locator(".lb-cmp-row .lb-cmp-name").all_inner_texts()[-1] == "lora_04.safetensors"
            one = cmp_row(page, "lora_01")
            one.locator(".lb-cmp-cell-left button.lb-cmp-use").click()
            settle(page, 200)
            assert "lb-cmp-changed" not in one.locator(".lb-cmp-cell-right").get_attribute("class")
            assert page.locator(".lb-cmp-row .lb-cmp-name").all_inner_texts()[1] == "lora_01.safetensors"
        finally:
            close_compare(page)

    def test_both_sides_values_sit_on_one_line(self, compare_panel):
        page, _, _, _ = compare_panel

        def centre(box):
            return box["y"] + box["height"] / 2

        try:
            open_compare(page)
            for name in ("lora_01", "lora_05"):
                row = cmp_row(page, name)
                left = row.locator(".lb-cmp-cell-left .lb-cmp-val").bounding_box()
                right = row.locator(".lb-cmp-cell-right .lb-cmp-val").bounding_box()
                switch = row.locator(".lb-cmp-cell-right button.lb-switch").bounding_box()
                assert abs(centre(left) - centre(right)) <= 3
                # The switch beside the values, not on a line of its own.
                assert abs(centre(switch) - centre(right)) <= 3 and switch["x"] < right["x"]
            # A one-strength row: its name, then one line of 44px controls.
            assert cmp_row(page, "lora_01").bounding_box()["height"] <= 96
            # Per step too: the switch beside the bars.
            two = cmp_row(page, "lora_02")
            bars = two.locator(".lb-cmp-cell-right .lb-cmp-bars").bounding_box()
            switch = two.locator(".lb-cmp-cell-right button.lb-switch").bounding_box()
            assert switch["y"] >= bars["y"] - 1 and switch["x"] < bars["x"]
            assert abs(two.locator(".lb-cmp-cell-left .lb-cmp-bars").bounding_box()["y"] - bars["y"]) <= 3
        finally:
            close_compare(page)

    def test_editing_the_right_recolours_as_it_goes(self, compare_panel):
        page, _, _, _ = compare_panel
        try:
            open_compare(page)
            four = cmp_row(page, "lora_04")
            four.locator(".lb-cmp-cell-right button.lb-cmp-nudge").nth(1).click()
            settle(page, 200)
            assert (cell_class(four, "left"), cell_class(four, "right")) == ("lb-c-less", "lb-c-more")
            assert page.locator(".lb-cmp-right .lb-cmp-badge").inner_text() == "Edited"
            # Off counts as 0.
            one = cmp_row(page, "lora_01")
            one.locator(".lb-cmp-cell-right button.lb-switch").click()
            settle(page, 200)
            assert cell_class(one, "right") == "lb-c-less"
            assert "counts as 0" in one.locator(".lb-cmp-cell-right").inner_text()
            # Use this value: the left's, on the right -- added where missing.
            six = cmp_row(page, "lora_06")
            six.locator(".lb-cmp-cell-left button.lb-cmp-use").click()
            settle(page, 200)
            assert (cell_class(six, "left"), cell_class(six, "right")) == ("lb-c-same", "lb-c-same")
            assert "Added" in six.locator(".lb-cmp-cell-right").inner_text()
            assert page.locator(".lb-cmp-status").inner_text() == "3 LoRAs edited"
            page.locator(".lb-cmp-foot button", has_text="Reset").click()
            settle(page, 200)
            assert cell_class(four, "right") == "lb-c-same"
            assert six.locator(".lb-cmp-cell-right").inner_text() == "Not in this video"
            assert page.locator(".lb-cmp-right .lb-cmp-badge").count() == 0
        finally:
            close_compare(page)

    def test_the_tray_sets_selected_steps_to_any_value(self, compare_panel):
        page, _, _, _ = compare_panel
        try:
            open_compare(page)
            two = cmp_row(page, "lora_02")
            bars = two.locator(".lb-cmp-cell-right .lb-cmp-bar")
            first, last = bars.nth(5).bounding_box(), bars.nth(7).bounding_box()
            page.mouse.move(first["x"] + first["width"] / 2, first["y"] + first["height"] / 2)
            page.mouse.down()
            page.mouse.move(last["x"] + last["width"] / 2, last["y"] + last["height"] / 2, steps=8)
            page.mouse.up()
            settle(page, 300)
            assert "3 steps" in page.locator(".lb-cmp-tray").inner_text()
            number = page.locator(".lb-cmp-tray input.lb-number")
            number.fill("-2")
            number.press("Enter")
            settle(page, 300)
            assert bar_classes(two, "right")[5:] == ["lb-c-less"] * 3
            assert "outside the slider" in page.locator(".lb-cmp-tray .lb-range-note").inner_text()
            page.locator(".lb-cmp-tray button", has_text="Done").click()
            assert page.locator(".lb-cmp-tray").is_hidden()
        finally:
            close_compare(page)

    def test_apply_makes_the_right_side_s_lora_values_the_settings(self, compare_panel):
        page, host, _, _ = compare_panel
        prompt = host.prompt
        try:
            open_compare(page)
            cmp_row(page, "lora_01").locator(".lb-cmp-cell-right button.lb-cmp-nudge").first.click()
            settle(page, 200)
            assert page.locator(".lb-cmp-choices").is_hidden()
            cmp_apply(page, "LoRA values")
            page.wait_for_function("() => document.querySelector('.lb-cmp-status').textContent.startsWith('Applied')")
            assert page.locator(".lb-cmp-status").inner_text() == "Applied the right side's LoRA values to your settings."
            assert page.locator(".lb-cmp-choices").is_hidden()
            assert host.selected[:2] == ["lora_01.safetensors", "lora_02.safetensors"]
            assert native(page).split()[0].startswith("0.84")
            # LoRA values only.
            assert host.prompt == prompt
        finally:
            close_compare(page)

    def test_apply_takes_the_prompt_the_loras_or_both(self, compare_panel):
        page, host, _, _ = compare_panel
        selected, multipliers = list(host.selected), host.multipliers
        try:
            open_compare(page)
            # Escape puts the choice away before it closes anything.
            page.locator(".lb-cmp-apply").click()
            assert page.locator(".lb-cmp-choices").is_visible()
            assert page.locator(".lb-cmp-apply").get_attribute("aria-expanded") == "true"
            page.keyboard.press("Escape")
            assert page.locator(".lb-cmp-choices").is_hidden()
            assert page.locator(".lb-cmp").count() == 1
            cmp_apply(page, "Prompt")
            page.wait_for_function("() => document.querySelector('.lb-cmp-status').textContent.startsWith('Applied')")
            assert page.locator(".lb-cmp-status").inner_text() == "Applied the right side's prompt to your settings."
            assert host.prompt == COMPARE_PROMPTS["three.webm"]
            assert host.state.get("apply_success") == 1
            # The prompt alone: the LoRAs are as they were.
            assert (host.selected, host.multipliers) == (selected, multipliers)
            # A right side with no prompt has none to give.
            page.locator('.lb-cmp-right button[aria-label="Previous video in the gallery"]').click()
            cmp_sub(page, "right", "2 of 3")
            page.locator(".lb-cmp-apply").click()
            buttons = page.locator(".lb-cmp-choices button")
            assert [button.is_disabled() for button in buttons.all()] == [False, True, True]
            assert page.locator(".lb-cmp-choices button", has_text="Prompt").get_attribute("title") == \
                "The right side has no prompt"
            page.locator(".lb-cmp-apply").click()
            # Both, from a side that has a prompt.
            page.locator('.lb-cmp-right button[aria-label="Next video in the gallery"]').click()
            cmp_sub(page, "right", "3 of 3")
            host.prompt = ""
            cmp_apply(page, "Both")
            page.wait_for_function("() => document.querySelector('.lb-cmp-status').textContent.startsWith('Applied')")
            assert page.locator(".lb-cmp-status").inner_text() == \
                "Applied the right side's prompt and LoRA values to your settings."
            assert host.prompt == COMPARE_PROMPTS["three.webm"]
            assert host.selected[:2] == ["lora_01.safetensors", "lora_02.safetensors"]
        finally:
            close_compare(page)

    def test_the_prompts_show_side_by_side_with_their_differences_marked(self, compare_panel):
        page, _, _, _ = compare_panel
        try:
            open_compare(page)
            row = page.locator(".lb-cmp-prompt-row")
            assert row.locator(".lb-cmp-name").inner_text() == "Prompt"
            assert row.locator(".lb-cmp-note").inner_text() == "Differs"
            assert row.locator(".lb-cmp-cell-left").inner_text() == COMPARE_PROMPTS["one.webm"]
            assert row.locator(".lb-cmp-cell-right").inner_text() == COMPARE_PROMPTS["three.webm"]
            assert row.locator(".lb-cmp-cell-left mark").all_inner_texts() == ["red"]
            assert row.locator(".lb-cmp-cell-right mark").all_inner_texts() == ["grey", "at", "dusk"]
            # Short prompts are shown whole: nothing to open.
            assert row.locator("button.lb-cmp-more").is_hidden()
            # The same prompt on both sides: from the first, back round to the newest.
            page.locator('.lb-cmp-left button[aria-label="Previous video in the gallery"]').click()
            cmp_sub(page, "left", "3 of 3")
            assert row.locator(".lb-cmp-note").inner_text() == "The same"
            assert row.locator("mark").count() == 0
            # No prompt on one side.
            page.locator('.lb-cmp-left button[aria-label="Previous video in the gallery"]').click()
            cmp_sub(page, "left", "2 of 3")
            assert row.locator(".lb-cmp-note").inner_text() == "Only on the right"
            assert row.locator(".lb-cmp-cell-left").inner_text() == "No prompt"
        finally:
            close_compare(page)

    def test_a_long_prompt_opens_and_closes(self, compare_panel):
        page, host, _, _ = compare_panel
        settings = host.state["gen"]["file_settings_list"]
        original = settings[2]["prompt"]
        settings[2]["prompt"] = " ".join(["a grey fox runs through the snow at dusk, slow and careful."] * 20)
        try:
            open_compare(page)
            row = page.locator(".lb-cmp-prompt-row")
            text = row.locator(".lb-cmp-cell-right .lb-cmp-prompt-text")
            closed = text.bounding_box()["height"]
            more = row.locator("button.lb-cmp-more")
            assert more.is_visible() and more.inner_text() == "Show all"
            more.click()
            assert text.bounding_box()["height"] > closed * 2
            assert row.locator("button.lb-cmp-more").inner_text() == "Show less"
            assert row.locator("button.lb-cmp-more").get_attribute("aria-expanded") == "true"
            # A tap on the text closes it again.
            text.click()
            assert text.bounding_box()["height"] == closed
        finally:
            close_compare(page)
            settings[2]["prompt"] = original

    def test_either_side_steps_through_the_gallery(self, compare_panel):
        page, _, _, _ = compare_panel
        try:
            open_compare(page)
            page.locator('.lb-cmp-left button[aria-label="Next video in the gallery"]').click()
            cmp_sub(page, "left", "2 of 3")
            assert page.locator(".lb-cmp-left video").get_attribute("src").endswith("/out/two.webm")
            assert cmp_row(page, "lora_02").locator(".lb-cmp-cell-left").inner_text() == "Not in this video"
            # The right too: from the newest, round to the first.
            cmp_row(page, "lora_01").locator(".lb-cmp-cell-right button.lb-cmp-nudge").first.click()
            settle(page, 200)
            assert page.locator(".lb-cmp-right .lb-cmp-badge").inner_text() == "Edited"
            page.locator('.lb-cmp-right button[aria-label="Next video in the gallery"]').click()
            cmp_sub(page, "right", "1 of 3")
            assert page.locator(".lb-cmp-right .lb-cmp-words strong").inner_text() == "Gallery video"
            assert page.locator(".lb-cmp-right video").get_attribute("src").endswith("/out/one.webm")
            # Another video on the right is another recipe: the edits were the other one's.
            assert page.locator(".lb-cmp-right .lb-cmp-badge").count() == 0
            assert page.locator(".lb-cmp-status").inner_text() == "Edit the right side, then apply it"
            assert cmp_row(page, "lora_01").locator(".lb-cmp-cell-right .lb-cmp-val").inner_text().startswith("0.7")
        finally:
            close_compare(page)

    def test_a_dropped_file_s_settings_are_read_in_the_browser(self, compare_panel):
        page, _, _, root = compare_panel
        files = {
            "clip.mp4": mp4_with_settings(_settings(["lora_01"], "0.3")),
            "clip.mkv": mkv_with_settings(_settings(["lora_01"], "0.9")),
            "recipe.json": json.dumps(_settings(["lora_01"], "0.85")).encode("utf-8"),
            "blank.mp4": _box(b"ftyp", b"isom\0\0\2\0isom") + _box(b"mdat", b"\0" * 512),
        }
        for name, data in files.items():
            (root / name).write_bytes(data)
        try:
            open_compare(page)
            page.locator(".lb-cmp-left button.lb-cmp-clear").click()
            page.wait_for_selector(".lb-cmp-drop", timeout=3000)
            assert page.locator(".lb-cmp-left .lb-cmp-file").get_attribute("accept") == ".mp4,.mov,.m4v,.mkv,.webm,.json"

            def drop(name):
                page.locator(".lb-cmp-left .lb-cmp-file").set_input_files(str(root / name))

            drop("clip.mp4")
            page.wait_for_function(
                "() => document.querySelector('.lb-cmp-left .lb-cmp-sub').textContent === 'clip.mp4'")
            settle(page, 300)
            one = cmp_row(page, "lora_01")
            assert one.locator(".lb-cmp-cell-left .lb-cmp-val").inner_text().startswith("0.3")
            assert cell_class(one, "left") == "lb-c-less"
            assert page.locator(".lb-cmp-left video").get_attribute("src").startswith("blob:")

            page.locator(".lb-cmp-left button.lb-cmp-clear").click()
            page.wait_for_selector(".lb-cmp-drop", timeout=3000)
            drop("clip.mkv")
            page.wait_for_function(
                "() => document.querySelector('.lb-cmp-left .lb-cmp-sub').textContent === 'clip.mkv'")
            settle(page, 300)
            assert cell_class(cmp_row(page, "lora_01"), "left") == "lb-c-more"

            page.locator(".lb-cmp-left button.lb-cmp-clear").click()
            page.wait_for_selector(".lb-cmp-drop", timeout=3000)
            drop("recipe.json")
            page.wait_for_function(
                "() => document.querySelector('.lb-cmp-left .lb-cmp-sub').textContent === 'recipe.json'")
            settle(page, 300)
            assert cell_class(cmp_row(page, "lora_01"), "left") == "lb-c-same"

            page.locator(".lb-cmp-left button.lb-cmp-clear").click()
            page.wait_for_selector(".lb-cmp-drop", timeout=3000)
            drop("blank.mp4")
            page.wait_for_function(
                "() => document.querySelector('.lb-cmp-drop-note').textContent.includes('No saved settings')")
            # Back to the gallery's video.
            page.locator('.lb-cmp-left button[aria-label="Back to the video selected in the gallery"]').click()
            cmp_sub(page, "left", "1 of 3")
        finally:
            close_compare(page)

    def test_the_right_takes_a_dropped_file_and_applies_it(self, compare_panel):
        page, host, _, _ = compare_panel
        dropped = _settings(["lora_01", "lora_06"], "0.3 0.4", "a fox from a file")
        try:
            open_compare(page)
            # A file with no recipe in it leaves the side as it was, and says so.
            blank = _box(b"ftyp", b"isom\0\0\2\0isom") + _box(b"mdat", b"\0" * 512)
            drop_on(page, "right", "blank.mp4", blank, "video/mp4")
            cmp_sub(page, "right", "No saved settings found in blank.mp4")
            assert page.locator(".lb-cmp-right .lb-cmp-words strong").inner_text() == "Newest video"
            assert page.locator(".lb-cmp-right video").get_attribute("src").endswith("/out/three.webm")
            # A drop lands on a side showing a video too: it takes its place.
            drop_on(page, "right", "mine.mp4", mp4_with_settings(dropped), "video/mp4")
            cmp_sub(page, "right", "mine.mp4")
            settle(page, 300)
            assert page.locator(".lb-cmp-right .lb-cmp-words strong").inner_text() == "Your file"
            assert page.locator(".lb-cmp-right video").get_attribute("src").startswith("blob:")
            assert cmp_row(page, "lora_01").locator(".lb-cmp-cell-right .lb-cmp-val").inner_text().startswith("0.3")
            assert page.locator(".lb-cmp-prompt-row .lb-cmp-cell-right").inner_text() == "a fox from a file"
            # From a file, back to the gallery's newest.
            assert page.locator('.lb-cmp-right button[aria-label="Back to the newest video"]').is_visible()
            # A recipe on its own, on the cleared left.
            page.locator(".lb-cmp-left button.lb-cmp-clear").click()
            page.wait_for_selector(".lb-cmp-left .lb-cmp-drop", timeout=3000)
            assert cmp_row(page, "lora_01").locator(".lb-cmp-cell-left").inner_text() == "No video yet"
            assert page.locator(".lb-cmp-prompt-row .lb-cmp-cell-left").inner_text() == "No settings"
            assert page.locator(".lb-cmp-prompt-row .lb-cmp-note").inner_text() == "Only on the right"
            drop_on(page, "left", "recipe.json", json.dumps(_settings(["lora_01"], "0.3")).encode("utf-8"),
                    "application/json")
            cmp_sub(page, "left", "recipe.json")
            settle(page, 300)
            assert page.locator(".lb-cmp-left .lb-cmp-blank").inner_text() == "Settings only, no video"
            assert cell_class(cmp_row(page, "lora_01"), "right") == "lb-c-same"
            # What Apply takes is the file's.
            cmp_apply(page, "Both")
            page.wait_for_function("() => document.querySelector('.lb-cmp-status').textContent.startsWith('Applied')")
            assert host.selected == ["lora_01.safetensors", "lora_06.safetensors"]
            # Every phase the file's: nothing of the recipe applied before it.
            assert host.multipliers == "0.3;0.3 0.4;0.4"
            assert host.prompt == "a fox from a file"
            page.locator('.lb-cmp-right button[aria-label="Back to the newest video"]').click()
            cmp_sub(page, "right", "3 of 3")
        finally:
            close_compare(page)

    def test_escape_closes_it_and_the_plugin_forgets_it(self, compare_panel):
        page, host, problems, _ = compare_panel
        open_compare(page)
        page.keyboard.press("Escape")
        settle(page, 600)
        assert page.locator(".lb-cmp").count() == 0
        assert host.plugin._instance(INSTANCE).compare is None
        assert problems == []

    def test_videos_play_from_the_links_wangp_s_gallery_shows(self, compare_panel):
        """WanGP's gallery plays Gradio's cached copy of each file: that link
        works wherever the gallery does, so it comes first."""
        page, host, _, root = compare_panel
        cache = root / "cache" / "0123abcd"
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "one.webm").write_bytes((root / "out" / "one.webm").read_bytes())
        cached = "/gradio_api/file=" + str(cache / "one.webm")
        page.evaluate("""(src) => {
          const gallery = document.createElement('div');
          gallery.id = 'gallery';
          gallery.innerHTML = '<video src="' + src + '"></video><video src="/gradio_api/file=/elsewhere/missing.webm"></video>';
          document.body.appendChild(gallery);
        }""", cached)
        try:
            open_compare(page)
            assert page.locator(".lb-cmp-left video").get_attribute("src").endswith(cached)
            # Not in WanGP's gallery: the plugin's own link to the file.
            assert page.locator(".lb-cmp-right video").get_attribute("src").endswith("/out/three.webm")
            if host.real_videos:
                page.wait_for_function("""() => [...document.querySelectorAll('.lb-cmp video')]
                    .every(video => video.readyState >= 2)""", timeout=8000)
                # A frame in, so there is a picture before anything plays.
                assert page.evaluate("document.querySelector('.lb-cmp-left video').currentTime") > 0
                assert page.evaluate("document.querySelector('.lb-cmp-left video').videoWidth") == 160
        finally:
            close_compare(page)
            page.evaluate("() => document.getElementById('gallery').remove()")

    def test_a_video_that_cannot_load_says_so_after_trying_both_links(self, compare_panel):
        page, host, _, root = compare_panel
        # Addresses the page has never loaded: a browser reuses what it has.
        files = host.state["gen"]["file_list"]
        original = files[0]
        files[0] = str(root / "out" / "gone.webm")
        page.evaluate("""() => {
          const gallery = document.createElement('div');
          gallery.id = 'gallery';
          gallery.innerHTML = '<video src="/gradio_api/file=/nowhere/gone.webm"></video>';
          document.body.appendChild(gallery);
        }""")
        try:
            open_compare(page)
            page.wait_for_selector(".lb-cmp-left .lb-cmp-failed", timeout=8000)
            assert "could not be loaded" in page.locator(".lb-cmp-left .lb-cmp-failed").inner_text()
            # It tried WanGP's link first, then the plugin's own.
            assert page.locator(".lb-cmp-left video").get_attribute("src").endswith("/out/gone.webm")
            assert page.locator(".lb-cmp-right .lb-cmp-failed").count() == 0
        finally:
            close_compare(page)
            files[0] = original
            page.evaluate("() => document.getElementById('gallery').remove()")

    def test_the_page_behind_stays_put(self, compare_panel):
        page, _, _, _ = compare_panel
        locked = "() => document.documentElement.classList.contains('lb-scroll-locked')"
        assert not page.evaluate(locked)
        try:
            open_compare(page)
            assert page.evaluate(locked)
            assert page.evaluate("getComputedStyle(document.documentElement).overflow") == "hidden"
            # One finger moves nothing behind; pinching still zooms.
            assert page.evaluate("getComputedStyle(document.querySelector('.lb-cmp-overlay')).touchAction") == "pinch-zoom"
            assert page.evaluate("getComputedStyle(document.querySelector('.lb-cmp-rows')).touchAction") == "pan-y pinch-zoom"
        finally:
            close_compare(page)
        assert not page.evaluate(locked)

    def test_it_fits_a_phone(self, compare_panel):
        page, _, _, _ = compare_panel
        page.set_viewport_size({"width": 400, "height": 900})
        try:
            settle(page, 300)
            dialog = open_compare(page)
            box = dialog.bounding_box()
            assert box["x"] >= 15 and box["x"] + box["width"] <= 385
            assert page.evaluate("""() => {
              const rows = document.querySelector('.lb-cmp-rows');
              return rows.scrollWidth <= rows.clientWidth + 1;
            }""")
            # A narrow cell's value is its target, and its tray has -/+.
            assert page.locator(".lb-cmp-nudge").evaluate_all(
                "buttons => buttons.every(button => getComputedStyle(button).display === 'none')")
            value = cmp_row(page, "lora_01").locator(".lb-cmp-cell-right button.lb-cmp-val")
            assert value.bounding_box()["width"] >= 60 and value.inner_text().startswith("0.85")
            page.locator(".lb-cmp-apply").click()
            for button in page.locator(".lb-cmp-controls button, .lb-cmp-foot button, .lb-cmp-head button, "
                                       ".lb-cmp-cell-right button.lb-cmp-val, .lb-cmp-choices button").all():
                assert button.bounding_box()["height"] >= 44
            # The title still says what this is.
            assert page.evaluate("(() => { const h = document.querySelector('.lb-cmp-head h2'); "
                                 "return h.scrollWidth <= h.clientWidth; })()")
            choices = page.locator(".lb-cmp-choices").bounding_box()
            assert choices["x"] + choices["width"] <= 385
        finally:
            close_compare(page)
            page.set_viewport_size({"width": 1100, "height": 1000})
            settle(page, 300)


# ------------------------------------------------------------------ groups in compare

#: lora_02 to lora_04 a group on both sides; lora_05 joins it on the right.
COMPARE_GROUP = "\n#lora_group A lora_02.safetensors\n#lora_group A lora_03.safetensors\n#lora_group A lora_04.safetensors"
COMPARE_GROUP_GALLERY = [
    ("one.webm", ["lora_01", "lora_02", "lora_03", "lora_04", "lora_05", "lora_06"],
     "0.7 0.5 0.5 0.5 0.6 0.3" + COMPARE_GROUP),
    ("two.webm", ["lora_01", "lora_02", "lora_03", "lora_04", "lora_05", "lora_06"],
     "0.7 0.8 0.8 0.8 0.6 0.4" + COMPARE_GROUP),
]


@pytest.fixture(scope="module")
def compare_groups_panel(chromium, tmp_path_factory):
    root = tmp_path_factory.mktemp("browser-compare-groups")
    state = dict(STATE)
    state["gen"] = {
        "file_list": [str(root / "out" / name) for name, _, _ in COMPARE_GROUP_GALLERY],
        "file_settings_list": [_settings(names, text, "a fox") for _, names, text in COMPARE_GROUP_GALLERY],
        "selected": 0,
        "last_selected": False,
    }
    host = _Host(root, view="list", state=state)
    host.steps = 8
    host.served_root = str(root)
    for name, _, _ in COMPARE_GROUP_GALLERY:
        _video(root / "out" / name)
    with _open_panel(chromium, host) as opened:
        yield opened


class TestGroupsInCompare:
    """A group's LoRAs sit together in a frame that says it is a group."""

    def test_a_group_is_framed_with_its_letter_and_what_it_is(self, compare_groups_panel):
        page, _, problems = compare_groups_panel
        try:
            open_compare(page)
            frames = page.locator(".lb-cmp-group")
            assert frames.count() == 1
            frame = page.locator('.lb-cmp-group[data-group="A"]')
            assert frame.get_attribute("role") == "group"
            assert frame.locator(".lb-cmp-group-letter").inner_text() == "A"
            assert frame.locator(".lb-cmp-group-title").inner_text() == "Group A"
            detail = frame.locator(".lb-cmp-group-detail").inner_text()
            assert "3 LoRAs" in detail and "one strength for all" in detail
            assert frame.get_attribute("aria-label").startswith("Group A: 3 LoRAs")
            # Its members, and nothing else, inside it, one after another.
            assert frame.locator(".lb-cmp-name").all_inner_texts() == [
                "lora_02.safetensors", "lora_03.safetensors", "lora_04.safetensors"]
            for name in ("lora_01", "lora_05", "lora_06"):
                assert cmp_row(page, name).evaluate("row => !row.closest('.lb-cmp-group')")
            # Every member changed, so the group is with what differs, ahead
            # of lora_01, which did not; lora_06 did too.
            names = page.locator(".lb-cmp-rows .lb-cmp-name").all_inner_texts()
            assert names.index("lora_04.safetensors") < names.index("lora_01.safetensors")
            # The frame stands out from a plain row, and its tag is the
            # group's colour.
            edge = frame.evaluate("node => parseFloat(getComputedStyle(node).borderLeftWidth)")
            assert edge >= 3
            tags = frame.locator(".lb-cmp-tag-group")
            if tags.count():
                assert tags.first.inner_text().startswith(("Group", "Shrunk"))
            assert problems == []
        finally:
            close_compare(page)

    def test_the_frame_fits_a_phone(self, compare_groups_panel):
        page, _, problems = compare_groups_panel
        page.set_viewport_size({"width": 400, "height": 900})
        try:
            settle(page, 300)
            open_compare(page)
            frame = page.locator(".lb-cmp-group").bounding_box()
            rows = page.locator(".lb-cmp-rows").bounding_box()
            assert frame["x"] >= rows["x"] and frame["x"] + frame["width"] <= rows["x"] + rows["width"] + 1
            assert page.evaluate("""() => {
              const rows = document.querySelector('.lb-cmp-rows');
              return rows.scrollWidth <= rows.clientWidth + 1;
            }""")
            assert problems == []
        finally:
            close_compare(page)
            page.set_viewport_size({"width": 1100, "height": 1000})
            settle(page, 300)


# ------------------------------------------------------------------ reordering

#: One LoRA WanGP manages, left of the bar, then the user's: a group of two
#: among three others, one of them scheduled.
REORDER_SELECTED = ["lora_09.safetensors", "lora_01.safetensors", "lora_02.safetensors",
                    "lora_03.safetensors", "lora_04.safetensors", "lora_05.safetensors"]
REORDER_MULTIPLIERS = ("1;1|0.71;0.71 0.5;0.5 0.6;0.6 0.6;0.6 1,0.8,0.4,0"
                       "\n#lora_group A lora_03.safetensors\n#lora_group A lora_04.safetensors")


@pytest.fixture(scope="module")
def reorder_panel(chromium, tmp_path_factory):
    host = _Host(tmp_path_factory.mktemp("browser-reorder"), view="list")
    host.steps = 4
    host.selected = list(REORDER_SELECTED)
    host.multipliers = REORDER_MULTIPLIERS
    with _open_panel(chromium, host) as opened:
        yield opened


def reset_reorder(page, host, view="list"):
    host.plugin._metadata.set_stack_view(view)
    host.selected = list(REORDER_SELECTED)
    host.multipliers = REORDER_MULTIPLIERS
    page.reload()
    page.wait_for_selector(".lb-row, .lb-li", timeout=15000)
    settle(page, 500)


def units(page):
    return page.evaluate("() => [...document.querySelectorAll('.lb-li-unit')].map(unit => unit.dataset.key)")


def tokens_of(host):
    """Each of the user's LoRAs and its multiplier, as WanGP has them."""
    first = host.multipliers.split("\n")[0]
    user = first.split("|", 1)[1].split()
    return list(zip(host.selected[1:], user))


def drag_unit(page, key, onto, below=False):
    """Drag ``key``'s line by its handle to just above ``onto``'s, or to
    just past its bottom."""
    page.locator(".lb-list").evaluate("list => list.scrollIntoView({ block: 'start' })")
    settle(page, 100)
    source = page.locator(f'.lb-li-grip[data-key="{key}"]').bounding_box()
    target = page.locator(f'.lb-li-unit[data-key="{onto}"]').bounding_box()
    x, y = source["x"] + source["width"] / 2, source["y"] + source["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    end = target["y"] + 6
    if below:
        line_box = page.locator(f'.lb-li-unit[data-key="{key}"]').bounding_box()
        end = y + (target["y"] + target["height"]) - (line_box["y"] + line_box["height"])
    for step in range(1, 21):
        page.mouse.move(x, y + (end - y) * step / 20)
        page.wait_for_timeout(16)
    page.mouse.up()
    settle(page, 900)


def grips(page):
    return page.locator("button.lb-li-grip")


class TestReorderingInTheBrowser:
    """While every line of the list is closed, each has a handle to drag it
    by; open one and the handles go, close it and they are back."""

    def test_handles_show_only_while_every_line_is_closed(self, reorder_panel):
        page, host, problems = reorder_panel
        reset_reorder(page, host)
        # No button and no mode: the handles are simply there.
        assert page.locator('[data-lb="reorder"]').count() == 0
        assert grips(page).count() == 4
        assert page.locator(".lb-list-reorder").count() == 1
        name_x = line(page, "lora_02.safetensors").locator(".lb-li-name").bounding_box()["x"]

        line(page, "lora_01.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        assert page.locator(".lb-li-editor").count() == 1
        assert grips(page).count() == 0
        assert page.locator(".lb-list-reorder").count() == 0
        # Their column stays, empty: nothing moves sideways.
        assert line(page, "lora_02.safetensors").locator(".lb-li-name").bounding_box()["x"] == name_x

        page.locator(".lb-li-editor button.lb-done").click()
        settle(page, 300)
        assert grips(page).count() == 4
        assert problems == []

    def test_full_screen_select_and_cards_have_no_handles(self, reorder_panel):
        page, host, problems = reorder_panel
        reset_reorder(page, host)
        line(page, "lora_01.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        page.locator(".lb-li-editor .lb-toolbar-row button.lb-full").click()
        settle(page, 500)
        assert page.locator(".lb-sheet").count() == 1 and grips(page).count() == 0
        page.keyboard.press("Escape")
        settle(page, 400)
        page.locator('[data-lb="collapse-all"]').click()
        settle(page, 300)
        assert grips(page).count() == 4

        page.locator('[data-lb="select"]').click()
        settle(page, 300)
        assert grips(page).count() == 0
        page.locator('[data-lb="select"]').click()
        settle(page, 300)
        assert grips(page).count() == 4

        reset_reorder(page, host, view="cards")
        try:
            assert page.locator(".lb-row").count() > 0 and grips(page).count() == 0
        finally:
            reset_reorder(page, host)
        assert problems == []

    def test_one_handle_per_line_and_none_for_wangps_own(self, reorder_panel):
        page, host, problems = reorder_panel
        reset_reorder(page, host)
        assert units(page) == ["lora_09.safetensors", "lora_01.safetensors", "lora_02.safetensors",
                               "g:A", "lora_05.safetensors"]
        # The group is one block: its LoRAs listed under it, moving with it.
        group = page.locator('.lb-li-unit[data-key="g:A"]')
        assert group.locator(".lb-li-member").count() == 2
        assert group.locator("button.lb-li-grip").count() == 1
        # WanGP's own stays where it is: no handle.
        fixed = page.locator('.lb-li-unit[data-key="lora_09.safetensors"]')
        assert "lb-li-fixed" in fixed.get_attribute("class")
        assert fixed.locator("button.lb-li-grip").count() == 0
        assert problems == []

    def test_a_click_on_a_handle_opens_nothing_and_on_the_line_opens_it(self, reorder_panel):
        page, host, problems = reorder_panel
        reset_reorder(page, host)
        page.locator('.lb-li-grip[data-key="lora_02.safetensors"]').click()
        settle(page, 300)
        assert page.locator(".lb-li-editor").count() == 0
        assert host.selected == REORDER_SELECTED
        line(page, "lora_02.safetensors").locator(".lb-li-name").click()
        settle(page, 300)
        assert page.locator('.lb-li-editor .lb-row[data-id="lora_02.safetensors"]').count() == 1
        assert problems == []

    def test_a_drag_puts_the_lora_where_it_is_dropped_with_its_multiplier(self, reorder_panel):
        page, host, problems = reorder_panel
        reset_reorder(page, host)
        before = dict(tokens_of(host))
        drag_unit(page, "lora_05.safetensors", "lora_01.safetensors")
        assert units(page) == ["lora_09.safetensors", "lora_05.safetensors", "lora_01.safetensors",
                               "lora_02.safetensors", "g:A"]
        assert host.selected == ["lora_09.safetensors", "lora_05.safetensors", "lora_01.safetensors",
                                 "lora_02.safetensors", "lora_03.safetensors", "lora_04.safetensors"]
        # Every LoRA kept its multiplier, the group its lines, WanGP's own
        # its place left of the bar.
        assert dict(tokens_of(host)) == before
        assert host.multipliers.split("|")[0] == "1;1"
        assert "#lora_group A lora_03.safetensors\n#lora_group A lora_04.safetensors" in host.multipliers
        # Letting go opened nothing; the handles are ready for the next.
        assert page.locator(".lb-li-editor").count() == 0
        assert grips(page).count() == 4
        # A group dragged moves its LoRAs with it.
        drag_unit(page, "g:A", "lora_05.safetensors")
        assert host.selected[1:3] == ["lora_03.safetensors", "lora_04.safetensors"]
        assert page.locator(".lb-li-editor").count() == 0
        # And down: lora_05 past lora_01.
        drag_unit(page, "lora_05.safetensors", "lora_01.safetensors", below=True)
        assert units(page)[1:] == ["g:A", "lora_01.safetensors", "lora_05.safetensors", "lora_02.safetensors"]
        assert problems == []

    def test_the_arrow_keys_move_the_focused_lora(self, reorder_panel):
        page, host, problems = reorder_panel
        reset_reorder(page, host)
        page.locator('.lb-li-grip[data-key="lora_01.safetensors"]').focus()
        page.keyboard.press("ArrowDown")
        settle(page, 700)
        assert units(page)[1:3] == ["lora_02.safetensors", "lora_01.safetensors"]
        assert host.selected[1:3] == ["lora_02.safetensors", "lora_01.safetensors"]
        assert page.evaluate("() => document.activeElement.dataset.key") == "lora_01.safetensors"
        # The group moves whole, and past the end it goes nowhere.
        page.locator('.lb-li-grip[data-key="g:A"]').focus()
        page.keyboard.press("ArrowUp")
        settle(page, 700)
        assert host.selected[1:] == ["lora_02.safetensors", "lora_03.safetensors", "lora_04.safetensors",
                                     "lora_01.safetensors", "lora_05.safetensors"]
        page.locator('.lb-li-grip[data-key="lora_05.safetensors"]').focus()
        before = host.multipliers
        page.keyboard.press("ArrowDown")
        settle(page, 500)
        assert host.multipliers == before
        assert problems == []

    def test_handles_fit_a_phone(self, reorder_panel):
        page, host, problems = reorder_panel
        page.set_viewport_size({"width": 400, "height": 900})
        try:
            reset_reorder(page, host)
            assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth")
            for grip in grips(page).all():
                box = grip.bounding_box()
                assert box["width"] >= 28 and box["height"] >= 40
            # A finger on a handle drags; anywhere else on a line it scrolls.
            assert grips(page).first.evaluate("node => getComputedStyle(node).touchAction") == "none"
            assert line(page, "lora_02.safetensors").evaluate("node => getComputedStyle(node).touchAction") != "none"
            assert problems == []
        finally:
            page.set_viewport_size({"width": 1100, "height": 1000})
            reset_reorder(page, host)


# ------------------------------------------------------------------ queue history

from . import test_queue_history as qh_tests  # noqa: E402

qh = qh_tests.qh

#: A stand-in for WanGP's page: the form in one column, the queue and its
#: history in the other.  Load settings refills the form, which is gone for a
#: moment -- the page as short as the other column -- and comes back.
HISTORY_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<style>body { margin: 0; font: 14px sans-serif; } main { display: flex; align-items: flex-start; }
#form { flex: 1; height: 3000px; background: #eee; } #side { flex: 1; }
#gallery { height: 500px; background: #ddd; } .lbh tbody.lbh-entry td { padding: 18px 4px; }</style></head>
<body><main><div id="form">the form</div>
<div id="side"><div id="gallery">output</div><div id="lbh_list_t">__LIST__</div></div></main>
<div id="lbh_action_t" hidden><textarea></textarea></div>
<div id="lbh_action_btn_t" hidden><button>go</button></div>
<div id="lbh_setup_btn_t" hidden><button>setup</button></div>
<script>
window.sent = [];
document.querySelector('#lbh_action_btn_t button').addEventListener('click', () => {
  const request = JSON.parse(document.querySelector('#lbh_action_t textarea').value);
  window.sent.push(request.action);
  if (request.action !== 'load') { return; }
  // The form is rebuilt: away for a moment, then back; the list redrawn.
  setTimeout(() => {
    const form = document.getElementById('form');
    form.style.height = '0px';
    const list = document.getElementById('lbh_list_t');
    list.innerHTML = list.innerHTML;
    setTimeout(() => { form.style.height = '3000px'; }, 300);
  }, 120);
});
</script>
<script>__SCRIPT__</script></body></html>"""


@pytest.fixture(scope="module")
def history_page(chromium, tmp_path_factory):
    history = qh.QueueHistory(str(tmp_path_factory.mktemp("history")), describe=lambda model_type: "LTX-2")
    history.observe({"queue": [qh_tests.make_task(index, f"task {index}") for index in range(1, 7)],
                     "file_list": [], "in_progress": False})
    script = _asset("queue_history.js")
    for placeholder, value in {"__NS__": "ns", "__LIST_ID__": "lbh_list_t", "__ACTION_ID__": "lbh_action_t",
                               "__ACTION_BTN__": "lbh_action_btn_t", "__SETUP_BTN__": "lbh_setup_btn_t"}.items():
        script = script.replace(placeholder, value)
    html = HISTORY_PAGE.replace("__LIST__", qh.render(history.entries(), "ns")).replace("__SCRIPT__", script)
    page = chromium.new_page(viewport={"width": 1100, "height": 700})
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.set_content(html)
    try:
        yield page, history, problems
    finally:
        page.close()


def row_top_during(page, uid, ms):
    """The lowest and highest the row's top went, frame by frame, for ``ms``."""
    return page.evaluate("""([uid, ms]) => new Promise(done => {
      const seen = [];
      const end = performance.now() + ms;
      const look = () => {
        const row = document.querySelector(`tbody.lbh-entry[data-uid="${uid}"]`);
        if (row) { seen.push(row.getBoundingClientRect().top); }
        if (performance.now() < end) { requestAnimationFrame(look); } else { done([Math.min(...seen), Math.max(...seen)]); }
      };
      requestAnimationFrame(look);
    })""", [uid, ms])


class TestQueueHistoryKeepsItsPlace:
    def test_load_settings_leaves_the_row_where_it_was(self, history_page):
        page, history, problems = history_page
        uids = [entry["uid"] for entry in history.entries()]
        # The list is long enough to scroll on its own, and is scrolled: a
        # redraw starts it at its top.
        assert page.evaluate("() => { const list = document.querySelector('.lbh'); "
                             "return list.scrollHeight > list.clientHeight; }")
        page.evaluate("() => { window.scrollTo(0, 300); document.querySelector('.lbh').scrollTop = 90; }")
        for uid in uids[1:4]:
            row = page.locator(f'tbody.lbh-entry[data-uid="{uid}"]')
            row.locator("button.lbh-load").scroll_into_view_if_needed()
            top = row.bounding_box()["y"]
            row.locator("button.lbh-load").click()
            low, high = row_top_during(page, uid, 1200)
            assert abs(low - top) <= 1 and abs(high - top) <= 1
        assert page.evaluate("() => window.sent.filter(action => action === 'load').length") == 3
        assert problems == []

    def test_scrolling_yourself_lets_go(self, history_page):
        page, history, problems = history_page
        uid = history.entries()[2]["uid"]
        page.evaluate("() => window.scrollTo(0, 300)")
        page.locator(f'tbody.lbh-entry[data-uid="{uid}"] button.lbh-load').click()
        settle(page, 600)
        assert page.evaluate("() => document.body.style.minHeight") != ""
        page.mouse.move(500, 300)
        page.mouse.wheel(0, -400)
        settle(page, 200)
        assert page.evaluate("() => document.body.style.minHeight") == ""
        # Nothing pulls the page back any more.
        page.evaluate("() => window.scrollTo(0, 120)")
        settle(page, 400)
        assert page.evaluate("() => window.scrollY") == 120
        assert problems == []


# ------------------------------------------------------------------ LTX releases

from tests.lora_fixtures import write_lora as _write_lora  # noqa: E402

#: An LTX checkpoint's folder: LoRAs for 2.3 and 2.5, by Civitai, by name and
#: by their file's metadata, and two nothing places.
LTX_RELEASE_LORAS = ["camera.safetensors", "Petite.LD.LTX2.3.safetensors", "ltx25/zoom.safetensors",
                     "meta.safetensors", "plain.safetensors", "other.safetensors"]


@pytest.fixture(scope="module")
def ltx_release_panel(chromium, tmp_path_factory):
    root = tmp_path_factory.mktemp("browser-ltx-releases")
    loras = root / "loras"
    (loras / "ltx25").mkdir(parents=True)
    (loras / "camera").mkdir()
    (loras / "camera" / "summary.txt").write_text(
        "Civitai model name: Camera Orbit\nBase model: LTXV 2.5\n", encoding="utf-8")
    for name in LTX_RELEASE_LORAS:
        _write_lora(loras / name, [("diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight", "F32", [[0.0]])],
                    {"modelspec.architecture": "ltx-2.3-22b"} if name == "meta.safetensors" else None)
    state = {"model_type": "ltx2_22B_distilled", "loras": list(LTX_RELEASE_LORAS)}
    host = _Host(root, state=state)
    host.plugin.get_model_def = lambda model_type: LTX_MODEL_DEF
    host.steps, host.guidance = 8, 2
    host.selected = ["other.safetensors"]
    host.multipliers = "1;1"
    with _open_panel(chromium, host) as opened:
        yield opened


def tile_ids(page):
    return page.evaluate("() => [...document.querySelectorAll('.lb-tile')].map(tile => tile.dataset.id)")


def ltx_button(page, value):
    return page.locator(f'[data-lb="ltx"] button[data-ltx="{value}"]')


def pick_ltx(page, value):
    ltx_button(page, value).click()
    settle(page, 500)


class TestLtxReleaseFilter:
    """On an LTX checkpoint the grid shows the LoRAs of one release, or of
    every one, or those whose release is not known."""

    def test_the_filter_shows_on_ltx_with_counts_and_the_checkpoint_marked(self, ltx_release_panel):
        page, host, problems = ltx_release_panel
        control = page.locator('[data-lb="ltx"]')
        assert control.is_visible()
        texts = [button.inner_text().split() for button in control.locator("button").all()]
        assert texts == [["All", "6"], ["2.3", "2"], ["2.5", "2"], ["Unknown", "2"]]
        assert ltx_button(page, "all").get_attribute("aria-checked") == "true"
        # LTX-2.3 Distilled is loaded: its release wears the dot.
        assert "lb-ltx-here" in ltx_button(page, "2.3").get_attribute("class")
        assert "this checkpoint is LTX 2.3" in ltx_button(page, "2.3").get_attribute("title")
        assert problems == []

    def test_each_release_and_unknown(self, ltx_release_panel):
        page, host, problems = ltx_release_panel
        try:
            pick_ltx(page, "2.3")
            assert sorted(tile_ids(page)) == ["Petite.LD.LTX2.3.safetensors", "meta.safetensors"]
            assert ltx_button(page, "2.3").get_attribute("aria-checked") == "true"
            pick_ltx(page, "2.5")
            assert sorted(tile_ids(page)) == ["camera.safetensors", "ltx25/zoom.safetensors"]
            pick_ltx(page, "unknown")
            assert sorted(tile_ids(page)) == ["other.safetensors", "plain.safetensors"]
            # The search narrows within it.
            page.locator('[data-lb="search"]').fill("plain")
            settle(page, 500)
            assert tile_ids(page) == ["plain.safetensors"]
            page.locator('[data-lb="search"]').fill("")
            settle(page, 500)
            # Remembered by the plugin.
            assert host.plugin._metadata.ltx_filter == "unknown"
        finally:
            pick_ltx(page, "all")
        assert len(tile_ids(page)) == 6
        assert problems == []

    def test_a_tile_shows_its_release_and_another_than_the_checkpoint_s_is_muted(self, ltx_release_panel):
        page, host, problems = ltx_release_panel
        own = page.locator('.lb-tile[data-id="meta.safetensors"] .lb-ltxv')
        other = page.locator('.lb-tile[data-id="camera.safetensors"] .lb-ltxv')
        assert own.inner_text() == "2.3" and "lb-ltxv-other" not in own.get_attribute("class")
        assert other.inner_text() == "2.5" and "lb-ltxv-other" in other.get_attribute("class")
        assert "from its Civitai base model" in other.get_attribute("title")
        assert page.locator('.lb-tile[data-id="plain.safetensors"] .lb-ltxv').count() == 0
        assert "LTX release not known" in page.locator('.lb-tile[data-id="plain.safetensors"]').get_attribute("title")
        assert problems == []

    def test_a_release_set_by_hand_and_given_back(self, ltx_release_panel):
        page, host, problems = ltx_release_panel
        tile = page.locator('.lb-tile[data-id="plain.safetensors"]')
        before = (list(host.selected), host.multipliers)
        tile.click(button="right")
        menu = page.locator(".lb-menu-portal")
        assert menu.locator("button", has_text="LTX release not known").is_disabled()
        menu.locator("button", has_text="Mark as LTX 2.5").click()
        settle(page, 700)
        assert host.plugin._metadata.ltx_version("plain.safetensors") == "2.5"
        assert page.locator('.lb-tile[data-id="plain.safetensors"] .lb-ltxv').inner_text() == "2.5"
        assert ltx_button(page, "2.5").inner_text().split() == ["2.5", "3"]

        page.locator('.lb-tile[data-id="plain.safetensors"]').click(button="right")
        assert menu.locator("button", has_text="LTX 2.5 · set by you").count() == 1
        assert menu.locator("button", has_text="Mark as LTX 2.5").count() == 0
        menu.locator("button", has_text="Work out its LTX release again").click()
        settle(page, 700)
        assert host.plugin._metadata.ltx_version("plain.safetensors") == ""
        assert page.locator('.lb-tile[data-id="plain.safetensors"] .lb-ltxv').count() == 0
        # Nothing about the stack changed.
        assert (host.selected, host.multipliers) == before
        assert problems == []

    def test_an_empty_release_says_why(self, ltx_release_panel):
        page, host, problems = ltx_release_panel
        host.plugin._metadata.set_ltx_version("plain.safetensors", "2.3")
        host.plugin._metadata.set_ltx_version("other.safetensors", "2.3")
        page.reload()
        page.wait_for_selector(".lb-tile", timeout=15000)
        settle(page, 500)
        try:
            pick_ltx(page, "unknown")
            assert tile_ids(page) == []
            assert page.locator(".lb-grid .lb-empty").inner_text() == "Every LoRA's LTX release is known."
        finally:
            host.plugin._metadata.set_ltx_version("plain.safetensors", "")
            host.plugin._metadata.set_ltx_version("other.safetensors", "")
            pick_ltx(page, "all")
        assert problems == []

    def test_the_toolbar_fits_a_phone(self, ltx_release_panel):
        page, host, problems = ltx_release_panel
        page.set_viewport_size({"width": 390, "height": 900})
        try:
            settle(page, 300)
            assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth")
            box = page.locator('[data-lb="ltx"]').bounding_box()
            assert box["x"] >= 0 and box["x"] + box["width"] <= 390
            for button in page.locator('[data-lb="ltx"] button').all():
                assert button.bounding_box()["height"] >= 34
        finally:
            page.set_viewport_size({"width": 1100, "height": 1000})
            settle(page, 300)
        assert problems == []

    def test_other_models_have_no_filter(self, panel):
        page, _, problems = panel
        assert page.locator('[data-lb="ltx"]').is_hidden()
        assert page.locator(".lb-ltxv").count() == 0
        assert problems == []


@pytest.fixture(scope="module")
def trigger_panel(chromium, tmp_path_factory):
    """Three LoRAs on: two whose catalogue lists trigger words, one with none."""
    root = tmp_path_factory.mktemp("browser-triggers")
    loras = root / "loras"
    words = {"lora_01": ["rainslick"], "lora_02": ["neonnoir", "neon city"], "lora_03": []}
    for name, listed in words.items():
        (loras / name).mkdir(parents=True)
        (loras / f"{name}.safetensors").write_bytes(b"")
        bullets = "".join(f"- {word}\n" for word in listed)
        (loras / name / "summary.txt").write_text(
            f"Civitai model name: {name}\n\nTrained words:\n{bullets}\n", encoding="utf-8")
    host = _Host(root)
    with _open_panel(chromium, host) as opened:
        settle(opened[0], 600)
        yield opened


#: The prompt boxes of the panel's own form.
PLAIN = ".bridge #wangp-prompt-advanced textarea"
WIZARD = ".bridge #wangp-prompt-wizard textarea"


def set_prompt(page, value, box=PLAIN, event=True):
    """Put text in a prompt box, typed (an input event) or set by Gradio (none)."""
    page.evaluate(
        """(a) => { const box = document.querySelector(a.box); box.value = a.value;
                    if (a.event) box.dispatchEvent(new Event('input', {bubbles: true})); }""",
        {"box": box, "value": value, "event": event},
    )


def prompt_of(page, box=PLAIN):
    return page.evaluate("(box) => document.querySelector(box).value", box)


def chips(page):
    """Each chip of the Triggers bar: its word, its state, and whether it is a button."""
    return page.evaluate("""() => [...document.querySelectorAll('.lb-triggers .lb-trig')].map(chip => ({
        word: chip.dataset.word, state: chip.dataset.state, button: chip.tagName === 'BUTTON',
        lora: chip.dataset.lora }))""")


def state_of(page, word):
    return next(chip["state"] for chip in chips(page) if chip["word"] == word)


def press(page, word):
    page.locator(f'.lb-triggers button.lb-trig[data-word="{word}"]').click()
    settle(page, 150)


class TestTriggersInTheBrowser:
    """Each trigger word of the LoRAs that run, marked by whether WanGP's
    prompt has it; a press on a missing one puts it at the prompt's start."""

    @pytest.fixture(autouse=True)
    def plain_prompt(self, trigger_panel):
        page = trigger_panel[0]
        page.evaluate("""() => {
            const plain = document.querySelector('.bridge #wangp-prompt-advanced');
            const wizard = document.querySelector('.bridge #wangp-prompt-wizard');
            plain.classList.remove('hidden'); plain.parentElement.classList.remove('hidden');
            wizard.classList.add('hidden'); wizard.parentElement.classList.add('hidden');
        }""")
        set_prompt(page, "")
        set_prompt(page, "", WIZARD)
        settle(page, 100)
        yield

    def test_the_bar_lists_the_words_of_the_loras_that_run(self, trigger_panel):
        page, _, problems = trigger_panel
        found = chips(page)
        assert [(chip["word"], chip["lora"]) for chip in found] == [
            ("rainslick", "lora_01.safetensors"),
            ("neonnoir", "lora_02.safetensors"),
            ("neon city", "lora_02.safetensors"),
        ]
        # An empty prompt has none of them: each one a button that adds it.
        assert all(chip["state"] == "missing" and chip["button"] for chip in found)
        assert page.locator(".lb-triggers").is_visible()
        assert problems == []

    def test_a_press_puts_the_word_at_the_start_of_every_prompt_line(self, trigger_panel):
        page, _, problems = trigger_panel
        set_prompt(page, "a harbour at night\n# a comment stays as it is\n  second shot")
        settle(page, 100)
        page.evaluate("""() => { window.__inputs = 0;
            document.querySelector('.bridge #wangp-prompt-advanced textarea')
              .addEventListener('input', () => { window.__inputs += 1; }); }""")
        press(page, "rainslick")
        assert prompt_of(page) == "rainslick, a harbour at night\n# a comment stays as it is\nrainslick, second shot"
        # Written as typing is, so Gradio's component takes the new value.
        assert page.evaluate("() => window.__inputs") >= 1
        assert state_of(page, "rainslick") == "present"
        tick = page.locator('.lb-triggers .lb-trig[data-word="rainslick"]')
        assert tick.evaluate("chip => chip.tagName") == "SPAN"
        assert page.locator('[data-lb="status"]').inner_text().startswith("Put \u201Crainslick\u201D")
        # The words already there are not added again.
        press(page, "neonnoir")
        assert prompt_of(page).splitlines()[0] == "neonnoir, rainslick, a harbour at night"
        assert problems == []

    def test_an_empty_prompt_becomes_the_word(self, trigger_panel):
        page, _, problems = trigger_panel
        press(page, "neon city")
        assert prompt_of(page) == "neon city"
        assert state_of(page, "neon city") == "present"
        assert problems == []

    def test_typing_the_word_marks_it_at_once(self, trigger_panel):
        page, _, problems = trigger_panel
        assert state_of(page, "neonnoir") == "missing"
        set_prompt(page, "a street, NeonNoir lights")
        settle(page, 100)
        assert state_of(page, "neonnoir") == "present"
        # A word inside another is not the word.
        set_prompt(page, "neonnoirish lights")
        settle(page, 100)
        assert state_of(page, "neonnoir") == "missing"
        assert problems == []

    def test_a_prompt_set_without_an_event_is_seen_within_a_second(self, trigger_panel):
        page, _, problems = trigger_panel
        # A settings file or a preset sets the box as Gradio does: no event.
        set_prompt(page, "rainslick, rain on glass", event=False)
        settle(page, 1300)
        assert state_of(page, "rainslick") == "present"
        assert problems == []

    def test_a_word_some_lines_have_is_added_to_the_others(self, trigger_panel):
        page, _, problems = trigger_panel
        set_prompt(page, "rainslick, first\nsecond")
        settle(page, 100)
        assert state_of(page, "rainslick") == "partial"
        press(page, "rainslick")
        assert prompt_of(page) == "rainslick, first\nrainslick, second"
        assert state_of(page, "rainslick") == "present"
        assert problems == []

    def test_while_the_wizard_is_on_its_box_is_the_one_written(self, trigger_panel):
        page, _, problems = trigger_panel
        page.evaluate("""() => {
            const plain = document.querySelector('.bridge #wangp-prompt-advanced');
            const wizard = document.querySelector('.bridge #wangp-prompt-wizard');
            plain.classList.add('hidden'); plain.parentElement.classList.add('hidden');
            wizard.classList.remove('hidden'); wizard.parentElement.classList.remove('hidden');
        }""")
        set_prompt(page, "!{mood}=calm\nthe full template", event=False)
        set_prompt(page, "a quiet {mood} street", WIZARD)
        settle(page, 100)
        press(page, "rainslick")
        assert prompt_of(page, WIZARD) == "rainslick, a quiet {mood} street"
        assert prompt_of(page) == "!{mood}=calm\nthe full template"
        assert problems == []

    def test_another_forms_prompt_is_left_alone(self, trigger_panel):
        page, _, problems = trigger_panel
        # WanGP builds a second form whose boxes have the same ids.
        page.evaluate("""() => {
            const other = document.createElement('div');
            other.id = 'other-form';
            other.innerHTML = '<div id="wangp-prompt-advanced" class="block"><textarea>the other form</textarea></div>';
            document.body.insertBefore(other, document.body.firstChild);
        }""")
        try:
            set_prompt(page, "mine")
            press(page, "rainslick")
            assert prompt_of(page) == "rainslick, mine"
            assert page.evaluate("() => document.querySelector('#other-form textarea').value") == "the other form"
        finally:
            page.evaluate("() => document.getElementById('other-form').remove()")
        assert problems == []

    def test_a_switched_off_loras_words_leave_the_bar(self, trigger_panel):
        page, _, problems = trigger_panel
        switch = '.lb-row[data-id="lora_02.safetensors"] button.lb-switch'
        page.locator(switch).click()
        settle(page, 1200)
        try:
            assert [chip["word"] for chip in chips(page)] == ["rainslick"]
        finally:
            page.locator(switch).click()
            settle(page, 1200)
        assert [chip["word"] for chip in chips(page)] == ["rainslick", "neonnoir", "neon city"]
        assert problems == []

    def test_the_bar_fits_a_phone(self, trigger_panel):
        page, _, problems = trigger_panel
        page.set_viewport_size({"width": 390, "height": 900})
        try:
            settle(page, 300)
            assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth")
            for chip in page.locator(".lb-triggers .lb-trig").all():
                box = chip.bounding_box()
                assert box["x"] >= 0 and box["x"] + box["width"] <= 390
                assert box["height"] >= 24
        finally:
            page.set_viewport_size({"width": 1100, "height": 1000})
            settle(page, 300)
        assert problems == []

    def test_a_stack_with_no_words_shows_no_bar(self, panel):
        page, _, problems = panel
        assert page.locator(".lb-triggers").is_hidden()
        assert page.locator(".lb-triggers .lb-trig").count() == 0
        assert problems == []
