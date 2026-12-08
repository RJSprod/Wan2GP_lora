/* WanGP LoRA Browser -- frontend.
 *
 * Contract with plugin.py:
 *   - Python pushes a JSON payload into a hidden textbox; its change event
 *     calls apply().
 *   - The frontend sends typed action messages back through a second hidden
 *     textbox plus a hidden button click.
 *   - Thumbnails are requested lazily in batches for tiles that scroll into
 *     view, so a library of hundreds does not block first render.
 *
 * Placeholders (__NS__, __INST__, ...) are substituted per media-generator tab,
 * because WanGP can build the tab more than once.
 */
(function () {
  "use strict";

  var INSTANCE = "__INST__";
  var NS = "__NS__";
  var IDS = {
    root: "__ROOT__",
    payload: "__PAYLOAD_ID__",
    action: "__ACTION_ID__",
    actionBtn: "__ACTION_BTN__",
    thumbReq: "__THUMB_REQ_ID__",
    thumbBtn: "__THUMB_BTN__",
    thumbRes: "__THUMB_RES_ID__",
    refreshBtn: "__REFRESH_BTN__",
    nativeChoices: "__NATIVE_CHOICES__",
    nativeMultipliers: "__NATIVE_MULTIPLIERS__"
  };

  var MAX_VISIBLE_ROWS = 3;
  var SYNC_DEBOUNCE_MS = 110;

  window.wgpLoraBrowser = window.wgpLoraBrowser || {};
  if (window.wgpLoraBrowser[INSTANCE]) { return; }

  var S = {
    revision: 0,
    //: The trigger words of the LoRAs that run ({id, name, label,
    //: civitai_name, words}), and what the Triggers bar last drew from.
    triggers: [],
    triggersKey: "",
    modelKey: "",
    phases: { capacity: 1, effective: 1 },
    phaseLabels: ["Strength"],
    //: The compression levels Shrink and Bake offer, and the one last picked.
    levels: [],
    compression: "low",
    items: [],
    rows: [],
    byId: {},
    search: "",
    sortMode: "name",
    //: On an LTX checkpoint: its release and the filter ({checkpoint, filter}).
    ltx: null,
    ltxFilter: "all",
    //: The filter just chosen, until a payload says so too.
    ltxPending: "",
    nameMode: "civitai",
    defaultProfile: "",
    autoDefaultApplied: {},
    zoomPx: 104,
    sliderMin: 0,
    sliderMax: 1,
    sliderStep: 0.05,
    nudgeStep: 0.01,
    valueMin: -10,
    valueMax: 10,
    valueDecimals: 4,
    steps: 0,
    //: Steps each LoRA phase runs, where the model's phases are stages of
    //  known length (LTX-2, MiniMax H3); empty elsewhere.
    phaseSteps: [],
    //: Step schedules only mean what they show in One Phase guidance, or where
    //  every phase is a stage of known length (LTX-2, MiniMax H3).
    schedulingEnabled: true,
    schedulingDisabledReason: "",
    profiles: [],
    profilesIncomplete: [],
    civitaiKeySet: false,
    bulkFetch: null,
    activeProfile: "",
    status: "",
    statusWarn: false,
    //: Whether "Disable all" / "Enable all" would change anything right now.
    canDisableAll: false,
    canEnableAll: false,
    thumbs: {},
    requested: {},
    pendingThumbs: [],
    linked: {},
    // View state, not data: which phase chip is selected, and which steps of
    // a phase are selected to be set. Losing any of it costs a click; it
    // never costs a value.
    selectedPhaseById: {},
    //: Selected steps, by "id#phase", 1-based.
    pickedSteps: {},
    //: The LoRA edited full screen, by row key, and the sheet it is in.
    fullKey: "",
    sheet: null,
    ready: false,
    mounted: false,
    forceNative: false,
    layoutBroken: false,
    remountQueued: false,
    dragging: false,
    //: The user's latest intent per control, held until the exchange settles.
    //  Without it, the answer to an earlier tap repaints over a later one.
    localValues: {},
    //: One batch of edits is in flight at a time; see flushSync.
    inFlight: false,
    inFlightTimer: null,
    signature: "",
    rowsKey: "",
    syncTimer: null,
    thumbTimer: null,
    mediaQueue: [],
    mediaSeq: 0,
    mediaInFlight: null,
    mediaTimer: null,
    bulkTimer: null,
    playingTile: null,
    //: The handle that keeps the keyboard after its line moved.
    reorderFocus: "",
    //: When a drag last ended: the click that ends it opens nothing.
    draggedAt: 0,
    searchTerms: [],
    modal: null,
    pendingValues: {},
    //: The LoRAs that run, as text the paste box reads back.
    stackText: "",
    //: The paste box, while it is open, and what was typed into it -- kept
    //  when it closes so a click elsewhere does not cost the text.
    paste: null,
    pasteDraft: "",
    pasteSeq: 0,
    //: The active LoRAs as a read-only list ("list") or as every row's
    //  editor ("cards"); in the list, at most one row is open.
    view: "list",
    openRow: "",
    //: Select mode: rows picked for a bulk change, by row key.
    selecting: false,
    selected: {},
    //: LTX-2: LoRAs have a picture side and a sound side to choose between.
    avSupported: false,
    //: What is building for this stack, from the payload and the poll.
    builds: null,
    buildTimer: null,
    built: { count: 0, bytes: 0 },
    dialog: null,
    dialogReturn: null,
    //: The compare view while it is open (see openCompare), and the two
    //  recipes it shows, from the payload.
    cmp: null,
    compareView: null
  };

  var el = {};
  var observer = null;
  var resizeObserver = null;
  var anchorObserver = null;
  var integrityTimer = null;
  var menu = null;

  /* ------------------------------------------------------------ helpers */

  function byId(id) { return document.getElementById(id); }

  function text(value) { return value === undefined || value === null ? "" : String(value); }

  function fmt(value) {
    var number = Math.round(Number(value) * 10000) / 10000;
    if (!isFinite(number)) { return "1"; }
    return String(number);
  }

  /* Gradio owns these inputs; writing the value alone is not enough, the
     framework only notices after a bubbling input event. */
  function setHidden(id, value) {
    var host = byId(id);
    if (!host) { return false; }
    var field = host.querySelector("textarea, input");
    if (!field) { return false; }
    var setter = Object.getOwnPropertyDescriptor(field.__proto__, "value");
    if (setter && setter.set) { setter.set.call(field, value); } else { field.value = value; }
    field.dispatchEvent(new Event("input", { bubbles: true }));
    return true;
  }

  function clickHidden(id) {
    var host = byId(id);
    var button = host && (host.tagName === "BUTTON" ? host : host.querySelector("button"));
    if (button) { button.click(); return true; }
    return false;
  }

  function send(action) {
    if (!setHidden(IDS.action, JSON.stringify(action))) { return; }
    clickHidden(IDS.actionBtn);
  }

  function setStatus(message, warn) {
    S.status = text(message);
    S.statusWarn = !!warn;
    if (el.status) {
      el.status.textContent = S.status;
      el.status.classList.toggle("lb-warn", S.statusWarn);
    }
  }

  /* --------------------------------------------------------- native UI */

  /* Locate the two native controls the panel stands in for.
     Preferred route is the elem_id the plugin assigns them.  The fallback uses
     position: the panel is injected directly after the multiplier textbox, so
     the two blocks preceding our host are the native controls. */
  /* Pick the element to hide for one native control.
     Climbing to the component's wrapper is what makes it disappear cleanly,
     but the wrapper must never be an ancestor of our own panel: WanGP groups
     loras_choices and loras_multipliers into a Gradio <div class="form">, and
     the panel is injected INSIDE that same form. Hiding the form would hide
     the panel with it. When the wrapper is unsafe, hide just the element that
     carries the elem_id. */
  function hideTargetFor(id) {
    var node = byId(id);
    if (!node) { return null; }
    var root = byId(IDS.root);
    var candidate = node.closest(".block, .form") || node;
    if (root && candidate.contains(root)) { candidate = node; }
    if (root && candidate.contains(root)) { return null; }
    return candidate;
  }

  function nativeBlocks() {
    var blocks = [];
    [IDS.nativeChoices, IDS.nativeMultipliers].forEach(function (id) {
      var target = hideTargetFor(id);
      if (target) { blocks.push(target); }
    });
    if (blocks.length === 2) { return blocks; }

    var host = byId(IDS.root);
    var panel = host && host.closest(".wgp-lora-browser-host");
    var sibling = panel && panel.previousElementSibling;
    var found = [];
    while (sibling && found.length < 2) {
      // Only take blocks that actually hold a control, so a stray label or
      // markdown block is never hidden by mistake.
      if (sibling.querySelector("textarea, input, select")) { found.push(sibling); }
      sibling = sibling.previousElementSibling;
    }
    return found.length === 2 ? found : blocks;
  }

  /* Has the panel actually drawn something a user can work with?  Layout box
     size is deliberately not part of this: the LoRAs tab may not be the
     selected tab, and a hidden tab legitimately measures zero. */
  function panelHasContent() {
    var root = byId(IDS.root);
    if (!root) { return false; }
    return !!(root.querySelector(".lb-tile") || root.querySelector(".lb-row") || root.querySelector(".lb-empty"));
  }

  /* Fail open: the native selector and multiplier box are only ever hidden
     while the panel is genuinely standing in for them. */
  function hideNative(hide) {
    var conceal = !!hide && panelHasContent() && !S.forceNative && !S.layoutBroken;
    var root = byId(IDS.root);
    var heightBefore = root ? root.getBoundingClientRect().height : 0;
    var targets = nativeBlocks();

    targets.forEach(function (block) {
      block.style.display = conceal ? "none" : "";
    });

    // Backstop for any DOM shape we did not anticipate: if concealing the
    // native controls just collapsed the panel, we hid one of our own
    // ancestors. Put it back rather than leaving an empty tab.
    if (conceal && root && heightBefore > 0 && root.getBoundingClientRect().height === 0) {
      targets.forEach(function (block) { block.style.display = ""; });
      console.warn("[LoRA Browser] hiding the native controls collapsed the panel; leaving them visible.");
    }
  }

  /* ------------------------------------------------------------- mount */

  /* The panel lives inside a gr.HTML component, and Gradio renders that with
     Svelte's {@html value}: any re-render of the component reassigns its
     innerHTML and destroys everything mounted into it.  So "mounted" can never
     be a one-shot flag -- the skeleton has to be rebuildable at any time. */
  function panelIntact() {
    var root = byId(IDS.root);
    return !!(root && el.root === root && root.querySelector('[data-lb="grid"]'));
  }

  function mount(force) {
    var root = byId(IDS.root);
    if (!root) { return false; }
    if (!force && panelIntact()) { return true; }

    // Tear down observers bound to the previous, now-detached skeleton.
    if (observer) { observer.disconnect(); observer = null; }
    if (resizeObserver) { resizeObserver.disconnect(); resizeObserver = null; }

    root.classList.add(NS);
    root.innerHTML =
      '<div class="lb-header">' +
        '<div class="lb-title"><span>LoRAs</span>' +
          '<span class="lb-pill" data-lb="count">0 active</span>' +
          '<span class="lb-pill" data-lb="phase"></span>' +
        '</div>' +
        '<div class="lb-actions">' +
          '<select class="lb-select" data-lb="sort" aria-label="Sort LoRAs" title="Sort order">' +
            '<option value="name">Name A-Z</option>' +
            '<option value="civitai">Civitai name</option>' +
            '<option value="recent">Recently added</option>' +
            '<option value="active">Active first</option>' +
            '<option value="favorite">Favourites first</option>' +
          '</select>' +
          '<button type="button" class="lb-btn lb-icon" data-lb="naming" ' +
            'title="Switch between Civitai names and filenames">Aa</button>' +
          '<select class="lb-select" data-lb="profiles" aria-label="Stack profiles"></select>' +
          '<button type="button" class="lb-btn" data-lb="save">Save as...</button>' +
          '<button type="button" class="lb-btn lb-icon" data-lb="manage" title="Manage profiles" aria-label="Manage profiles">\u22EF</button>' +
          '<button type="button" class="lb-btn" data-lb="refresh">Refresh</button>' +
        '</div>' +
      '</div>' +
      '<div class="lb-toolbar">' +
        '<input class="lb-input lb-search" type="search" data-lb="search" ' +
          'placeholder="Filter - or kw:trigger, name:civitai, file:name, tag:x" ' +
          'title="Free text searches names, trigger words and tags. Prefix a term with kw:, name:, file: or tag: to target one field." ' +
          'aria-label="Filter LoRAs">' +
        '<span class="lb-viewsw lb-ltxsw" data-lb="ltx" role="radiogroup" ' +
          'aria-label="Show the LoRAs made for which LTX release" hidden>' +
          '<span class="lb-ltxsw-label" aria-hidden="true">LTX</span>' +
          '<button type="button" role="radio" data-ltx="all" title="LoRAs for every LTX release">All</button>' +
          '<button type="button" role="radio" data-ltx="2.3" title="LoRAs made for LTX 2.3">2.3</button>' +
          '<button type="button" role="radio" data-ltx="2.5" title="LoRAs made for LTX 2.5">2.5</button>' +
          '<button type="button" role="radio" data-ltx="unknown" ' +
            'title="LoRAs whose LTX release is not known - right-click one to set it">Unknown</button>' +
        '</span>' +
        '<div class="lb-zoom">' +
          '<button type="button" class="lb-btn lb-icon" data-lb="zoom-out" aria-label="Smaller thumbnails">-</button>' +
          '<input type="range" data-lb="zoom" min="72" max="176" step="1" aria-label="Thumbnail size">' +
          '<button type="button" class="lb-btn lb-icon" data-lb="zoom-in" aria-label="Larger thumbnails">+</button>' +
          '<span class="lb-zoom-value" data-lb="zoom-value">100%</span>' +
        '</div>' +
      '</div>' +
      '<div class="lb-grid-wrap" data-lb="grid-wrap"><div class="lb-grid" data-lb="grid" role="listbox" aria-multiselectable="true"></div></div>' +
      '<div class="lb-active-head"><span data-lb="active-title">Active LoRAs (0)</span>' +
        '<span class="lb-actions">' +
          '<span class="lb-viewsw" data-lb="viewsw" role="radiogroup" aria-label="Show the active LoRAs as">' +
            '<button type="button" role="radio" data-view="list" title="One row per LoRA; open one to edit it">List</button>' +
            '<button type="button" role="radio" data-view="cards" title="Every LoRA\'s editor, open">Cards</button>' +
          '</span>' +
          '<button type="button" class="lb-btn" data-lb="select" aria-pressed="false" ' +
            'title="Pick several LoRAs to change or group together">Select</button>' +
          '<button type="button" class="lb-btn" data-lb="av" aria-haspopup="menu" hidden ' +
            'title="Make every LoRA visual only, audio only, or normal again">Audio / visual \u25BE</button>' +
          '<button type="button" class="lb-btn" data-lb="compare" aria-haspopup="dialog" ' +
            'title="Compare the LoRAs of the video selected in the gallery with the newest video\'s">Compare</button>' +
          '<button type="button" class="lb-btn" data-lb="shrink" aria-haspopup="dialog" ' +
            'title="Bake the stack down into as few files as run the same, so it takes less memory">Shrink</button>' +
          '<button type="button" class="lb-btn" data-lb="collapse-all" disabled ' +
            'title="Close the open LoRA - nothing in it changes">Collapse all</button>' +
          '<button type="button" class="lb-btn" data-lb="paste" aria-haspopup="dialog" aria-expanded="false" ' +
            'title="Load a LoRA stack from text - one name: x multiplier per line">Paste stack</button>' +
          '<button type="button" class="lb-btn" data-lb="disable-all" ' +
            'title="Switch every LoRA off - each keeps its strength and schedule">Disable all</button>' +
          '<button type="button" class="lb-btn" data-lb="enable-all" disabled ' +
            'title="Switch every LoRA back on">Enable all</button>' +
        '</span>' +
      '</div>' +
      '<div class="lb-buildbar" data-lb="buildbar" role="status" hidden></div>' +
      '<div class="lb-bulk" data-lb="bulk" hidden></div>' +
      '<div class="lb-rows" data-lb="rows"></div>' +
      '<div class="lb-triggers" data-lb="triggers" role="group" aria-label="Trigger words" hidden></div>' +
      '<div class="lb-statusbar">' +
        '<span class="lb-status" data-lb="status"></span>' +
        '<button type="button" class="lb-built-link" data-lb="built" hidden ' +
          'title="The visual-only and audio-only copies and the baked groups this folder holds">Built files</button>' +
        '<button type="button" class="lb-native-toggle" data-lb="native" ' +
          'title="Show or hide WanGP\'s built-in LoRA controls">native controls</button>' +
      '</div>';

    var pick = function (name) { return root.querySelector('[data-lb="' + name + '"]'); };
    el = {
      root: root, count: pick("count"), phase: pick("phase"), profiles: pick("profiles"),
      sort: pick("sort"), naming: pick("naming"), ltx: pick("ltx"),
      save: pick("save"), manage: pick("manage"), refresh: pick("refresh"),
      search: pick("search"), zoom: pick("zoom"), zoomValue: pick("zoom-value"),
      zoomIn: pick("zoom-in"), zoomOut: pick("zoom-out"),
      gridWrap: pick("grid-wrap"), grid: pick("grid"),
      activeTitle: pick("active-title"), collapseAll: pick("collapse-all"), compare: pick("compare"), shrink: pick("shrink"),
      paste: pick("paste"), disableAll: pick("disable-all"),
      enableAll: pick("enable-all"), rows: pick("rows"), status: pick("status"),
      nativeToggle: pick("native"),
      viewSwitch: pick("viewsw"), select: pick("select"), av: pick("av"),
      buildBar: pick("buildbar"), bulk: pick("bulk"), built: pick("built"),
      triggers: pick("triggers")
    };

    var sharedForm = root.parentElement && root.closest(".form");
    if (sharedForm) { sharedForm.classList.add("wgp-lora-browser-form-host"); }

    wireHeader();
    wireGrid();
    observeVisibility();
    observeResize();
    watchAnchor();
    S.mounted = true;
    return true;
  }

  /* Recover from a wipe as soon as it happens, rather than waiting for the
     next native change event to push a payload. */
  function watchAnchor() {
    var root = byId(IDS.root);
    var holder = root && root.parentElement;
    if (!holder) { return; }
    if (anchorObserver) { anchorObserver.disconnect(); }
    if (typeof MutationObserver !== "function") { return; }
    anchorObserver = new MutationObserver(function () { scheduleRemount(); });
    anchorObserver.observe(holder, { childList: true, subtree: true });
  }

  function scheduleRemount() {
    if (S.remountQueued) { return; }
    S.remountQueued = true;
    requestAnimationFrame(function () {
      S.remountQueued = false;
      checkIntegrity();
    });
  }

  /* If the skeleton is gone, rebuild it and repaint from cached state.  If it
     cannot be rebuilt, give the native controls back rather than leaving the
     user with no LoRA UI at all. */
  function checkIntegrity() {
    if (panelIntact()) { return; }
    if (!mount(true)) {
      hideNative(false);
      return;
    }
    try {
      S.applyZoom(S.zoomPx, false);
      renderHeader();
      renderGrid();
      renderRows(true);
      setStatus(S.status, S.statusWarn);
      hideNative(S.ready && panelHasContent());
    } catch (error) {
      console.error("[LoRA Browser] remount failed", error);
      hideNative(false);
    }
  }

  function wireHeader() {
    el.search.addEventListener("input", function () {
      S.search = el.search.value;
      S.searchTerms = parseSearch(S.search);
      renderGrid();
    });

    var applyZoom = function (value, persist) {
      S.zoomPx = Math.max(72, Math.min(176, Math.round(Number(value) || 104)));
      el.zoom.value = String(S.zoomPx);
      el.zoomValue.textContent = Math.round((S.zoomPx / 104) * 100) + "%";
      el.root.style.setProperty("--lb-tile", S.zoomPx + "px");
      // Zoom is pure CSS reflow: never round-trip to the backend for it.
      requestAnimationFrame(capHeight);
      if (persist) { send({ type: "zoom", value: S.zoomPx }); }
    };
    S.applyZoom = applyZoom;

    el.zoom.addEventListener("input", function () { applyZoom(el.zoom.value, false); });
    el.zoom.addEventListener("change", function () { applyZoom(el.zoom.value, true); });
    el.zoomIn.addEventListener("click", function () { applyZoom(S.zoomPx + 8, true); });
    el.zoomOut.addEventListener("click", function () { applyZoom(S.zoomPx - 8, true); });

    el.sort.addEventListener("change", function () {
      S.sortMode = el.sort.value;
      renderGrid();                       // reorder locally, no backend call
      send({ type: "sort", value: S.sortMode });
    });

    el.ltx.addEventListener("click", function (event) {
      var button = event.target.closest("button[data-ltx]");
      if (button) { setLtxFilter(button.dataset.ltx); }
    });

    el.naming.addEventListener("click", function () {
      S.nameMode = S.nameMode === "civitai" ? "file" : "civitai";
      renderHeader();
      renderGrid();
      renderRows(true);
      send({ type: "name_mode", value: S.nameMode });
    });

    el.refresh.addEventListener("click", function () {
      el.refresh.disabled = true;
      setStatus("Refreshing...");
      // Reuse WanGP's own refresh so newly copied files become selectable.
      if (!clickHidden(IDS.refreshBtn)) {
        el.refresh.disabled = false;
        setStatus("Refresh is unavailable in this WanGP build.", true);
      }
      setTimeout(function () { el.refresh.disabled = false; }, 4000);
    });

    el.profiles.addEventListener("change", function () {
      var name = el.profiles.value;
      if (!name) { return; }
      send({ type: "profile_recall", name: name });
    });

    el.save.addEventListener("click", function () {
      var name = window.prompt("Save the current LoRA stack as:", S.activeProfile || "");
      if (name === null) { return; }
      send({ type: "profile_save", name: name });
    });

    el.manage.addEventListener("click", function (event) {
      openMenu(event.clientX, event.clientY, profileMenuItems());
    });

    el.collapseAll.addEventListener("click", collapseAll);
    el.compare.addEventListener("click", openCompare);
    el.shrink.addEventListener("click", openShrinkDialog);
    el.paste.addEventListener("click", togglePaste);
    el.disableAll.addEventListener("click", function () { send({ type: "disable_all" }); });
    el.enableAll.addEventListener("click", function () { send({ type: "enable_all" }); });

    el.viewSwitch.querySelectorAll("button").forEach(function (button) {
      button.addEventListener("click", function () { setView(button.dataset.view, true); });
    });
    el.select.addEventListener("click", function () { setSelecting(!S.selecting); });
    el.av.addEventListener("click", function (event) {
      var rect = el.av.getBoundingClientRect();
      openMenu(rect.left, rect.bottom + 4, avMenuItems());
    });
    el.built.addEventListener("click", openBuiltDialog);

    // Last-resort escape hatch. Automatic fail-open covers the failures we can
    // detect; this covers the ones we cannot.
    el.nativeToggle.addEventListener("click", function () {
      S.forceNative = !S.forceNative;
      el.nativeToggle.setAttribute("aria-pressed", S.forceNative ? "true" : "false");
      hideNative(S.ready);
    });
  }

  function profileMenuItems() {
    var selected = el.profiles.value;
    var isDefault = selected && selected === S.defaultProfile;
    return [
      { label: "Save as new profile...", run: function () {
          var name = window.prompt("Save the current LoRA stack as:", "");
          if (name === null) { return; }
          send({ type: "profile_save", name: name });
        } },
      { label: "Update to current stack", disabled: !selected, run: function () {
          send({ type: "profile_update", name: selected });
        } },
      { label: "Recall", disabled: !selected, run: function () {
          send({ type: "profile_recall", name: selected });
        } },
      { separator: true },
      { label: isDefault ? "Clear default for this model" : "Set as default for this model",
        disabled: !selected,
        run: function () { send({ type: "profile_default", name: selected }); } },
      { separator: true },
      { label: "Rename...", disabled: !selected, run: function () {
          var name = window.prompt("Rename profile:", selected);
          if (name === null) { return; }
          send({ type: "profile_rename", name: selected, new_name: name });
        } },
      { label: "Delete", disabled: !selected, run: function () {
          if (!window.confirm("Delete profile '" + selected + "'?")) { return; }
          send({ type: "profile_delete", name: selected });
        } },
      { separator: true },
      { label: S.civitaiKeySet ? "Civitai API key (set)..." : "Set Civitai API key...",
        run: function () {
          var key = window.prompt(
            "Civitai API key, used when fetching LoRA info.\n" +
            "Leave empty to clear it. Public models do not need one.\n" +
            "It is stored in the plugin's settings file in plain text; " +
            "export CIVITAI_API_KEY instead to keep it out of that file.",
            ""
          );
          if (key === null) { return; }
          send({ type: "civitai_key", value: key });
        } },
      { separator: true },
      bulkFetchMenuItem()
    ];
  }

  /* One item, two jobs: start a run, or stop the one already going. The label
     carries the progress so the menu is also where you check on it. */
  function bulkFetchMenuItem() {
    var bulk = S.bulkFetch;
    if (bulk && bulk.running) {
      return { label: "Stop fetching (" + bulk.done + "/" + bulk.total + ")...",
        run: function () { requestBulkFetch("stop"); } };
    }
    return { label: "Fetch all missing info...",
      run: function () { requestBulkFetch("start"); } };
  }

  /* Fetching every missing catalogue is minutes of hashing and downloading, so
     the server runs it on a worker thread and we poll for progress. The status
     line is the progress bar. */
  function requestBulkFetch(action) {
    if (action === "start") { setStatus("Looking for LoRAs with no catalogue..."); }
    requestMedia({ kind: "fetch_all", action: action }, function (response) {
      if (!response) { return; }
      S.bulkFetch = response;
      if (response.running) {
        showBulkProgress(response);
        if (!S.bulkTimer) { S.bulkTimer = setTimeout(pollBulkFetch, 1500); }
        return;
      }
      finishBulkFetch(response);
    });
  }

  function pollBulkFetch() {
    S.bulkTimer = null;
    requestMedia({ kind: "fetch_all", action: "status" }, function (response) {
      if (!response) { return; }
      S.bulkFetch = response;
      if (response.running) {
        showBulkProgress(response);
        S.bulkTimer = setTimeout(pollBulkFetch, 1500);
        return;
      }
      finishBulkFetch(response);
    });
  }

  function showBulkProgress(bulk) {
    // Cancelling is cooperative: the LoRA in flight is allowed to finish so it
    // never leaves a half-written folder behind.
    if (bulk.cancelled) { setStatus("Stopping after the current LoRA..."); return; }
    setStatus("Fetching catalogues " + bulk.done + "/" + bulk.total +
      (bulk.current ? " - " + bulk.current : "") + "...");
  }

  function finishBulkFetch() {
    if (S.bulkTimer) { clearTimeout(S.bulkTimer); S.bulkTimer = null; }
    // New previews and Civitai names only reach the grid on the next payload,
    // and tiles that had no preview were cached as having none.
    S.thumbs = {};
    S.requested = {};
    // The server left the outcome as this instance's status, and a fresh
    // payload is what both collects it and redraws the enriched tiles.
    send({ type: "ready" });
  }

  /* ------------------------------------------------------------- grid */

  function wireGrid() {
    el.grid.addEventListener("click", function (event) {
      var tile = event.target.closest(".lb-tile");
      if (!tile || !el.grid.contains(tile)) { return; }
      toggle(tile.dataset.id);
    });

    el.grid.addEventListener("keydown", function (event) {
      if (event.key !== "Enter" && event.key !== " ") { return; }
      // A tile's own buttons (Inspect, play) handle their own keys; reaching
      // them with the keyboard must not also toggle the LoRA.
      if (event.target.closest("button")) { return; }
      var tile = event.target.closest(".lb-tile");
      if (!tile) { return; }
      event.preventDefault();
      toggle(tile.dataset.id);
    });

    el.grid.addEventListener("contextmenu", function (event) {
      var tile = event.target.closest(".lb-tile");
      if (!tile) { return; }
      event.preventDefault();
      openMenu(event.clientX, event.clientY, tileMenuItems(tile.dataset.id));
    });

    var pressTimer = null;
    el.grid.addEventListener("touchstart", function (event) {
      var tile = event.target.closest(".lb-tile");
      if (!tile) { return; }
      var touch = event.touches[0];
      pressTimer = setTimeout(function () {
        pressTimer = null;
        openMenu(touch.clientX, touch.clientY, tileMenuItems(tile.dataset.id));
      }, 550);
    }, { passive: true });
    var cancelPress = function () { if (pressTimer) { clearTimeout(pressTimer); pressTimer = null; } };
    el.grid.addEventListener("touchend", cancelPress);
    el.grid.addEventListener("touchmove", cancelPress);

    el.gridWrap.addEventListener("scroll", closeMenu, { passive: true });
  }

  function toggle(id) {
    var item = S.byId[id];
    if (!item) { return; }
    if (item.inside) {
      // Only inside a baked file: it goes in again on its own, beside it.
      send({ type: "toggle", id: id, enabled: true });
      return;
    }
    send({ type: "toggle", id: id, enabled: !item.active });
  }

  function tileMenuItems(id) {
    var item = S.byId[id] || {};
    return [
      // Never disabled: with no catalogue yet, Inspect is where you fetch one.
      { label: item.has_catalogue ? "Inspect" : "Inspect / fetch info...",
        run: function () { openInspect(id); } },
      { separator: true },
      { label: item.favorite ? "Unfavorite" : "Favorite", run: function () { send({ type: "favorite", id: id, value: !item.favorite }); } },
      { label: item.tag ? "Edit tag..." : "Add tag...", run: function () {
          var value = window.prompt("Tag for " + item.name + ":", item.tag || "");
          if (value === null) { return; }
          send({ type: "tag", id: id, value: value });
        } },
      { separator: true }
    ].concat(ltxMenuItems(id, item)).concat([
      { label: "Copy filename", run: function () { copyText(item.name || ""); } },
      item.disabled
        ? { label: "Switch on", run: function () { send({ type: "set_enabled", id: id, value: true }); } }
        : item.inside
          ? { label: "Add on its own too", run: function () { send({ type: "toggle", id: id, enabled: true }); } }
          : { label: item.active ? "Exclude LoRA" : "Include LoRA", run: function () { send({ type: "toggle", id: id, enabled: !item.active }); } }
    ]);
  }

  /* On an LTX checkpoint: the LoRA's release, and marking it by hand. */
  function ltxMenuItems(id, item) {
    if (!ltxOn()) { return []; }
    var mine = item.ltx_source === "you";
    var items = [{ label: ltxSays(item), note: true }];
    ["2.3", "2.5"].forEach(function (release) {
      if (mine && item.ltx_version === release) { return; }
      items.push({ label: "Mark as LTX " + release, run: function () {
        send({ type: "ltx_version", id: id, value: release });
      } });
    });
    if (mine) {
      items.push({ label: "Work out its LTX release again", run: function () {
        send({ type: "ltx_version", id: id, value: "" });
      } });
    }
    items.push({ separator: true });
    return items;
  }

  /* ``label`` names what was copied in the status line, for text too long to
     repeat there. */
  function copyText(value, label) {
    // Only the basename is ever copied; absolute paths stay on the Python side.
    var done = function () { setStatus("Copied " + (label || value)); };
    var fallback = function () {
      var field = document.createElement("textarea");
      field.value = value;
      document.body.appendChild(field);
      field.select();
      try { document.execCommand("copy"); done(); } catch (error) { /* ignore */ }
      document.body.removeChild(field);
    };
    // Plain http on a LAN address has no async clipboard, and a refusal is
    // still worth one more try the old way.
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(value).then(done, fallback);
      return;
    }
    fallback();
  }

  /* Civitai names are usually more coherent than the downloaded filename, so
     they win when the enrichment script supplied one. */
  function displayName(item) {
    if (S.nameMode === "civitai" && item.civitai_name) { return item.civitai_name; }
    return item.label || item.name;
  }

  function searchFields(item) {
    return {
      file: (item.name || "") + " " + (item.parent || ""),
      name: item.civitai_name || "",
      kw: (item.words || []).join(" "),
      tag: item.tag || ""
    };
  }

  /* Free text matches every field. A "field:term" prefix restricts the term to
     one field, so `kw:zoom` finds trigger words without matching filenames that
     merely contain "zoom". Terms are ANDed. */
  function matchesSearch(item) {
    if (!S.searchTerms || !S.searchTerms.length) { return true; }
    var fields = searchFields(item);
    var all = (fields.file + " " + fields.name + " " + fields.kw + " " + fields.tag).toLowerCase();

    return S.searchTerms.every(function (term) {
      if (term.field) {
        return (fields[term.field] || "").toLowerCase().indexOf(term.text) >= 0;
      }
      return all.indexOf(term.text) >= 0;
    });
  }

  /* ------------------------------------------------- LTX releases

     An LTX checkpoint lists the LoRAs of every LTX release: WanGP keeps them
     in one folder. The grid can show those of one release -- 2.3, 2.5 -- or
     those whose release is not known. */
  var LTX_SOURCES = {
    you: "set by you",
    civitai: "from its Civitai base model",
    name: "from its name",
    file: "from its file's metadata"
  };

  function ltxOn() {
    return !!S.ltx;
  }

  function matchesLtx(item) {
    if (!ltxOn() || S.ltxFilter === "all") { return true; }
    if (S.ltxFilter === "unknown") { return !item.ltx_version; }
    return item.ltx_version === S.ltxFilter;
  }

  function shownItems() {
    return S.items.filter(function (item) { return matchesSearch(item) && matchesLtx(item); });
  }

  function ltxSays(item) {
    if (!item.ltx_version) { return "LTX release not known"; }
    return "LTX " + item.ltx_version + " \u00B7 " + (LTX_SOURCES[item.ltx_source] || "");
  }

  function setLtxFilter(value) {
    if (["all", "2.3", "2.5", "unknown"].indexOf(value) < 0 || value === S.ltxFilter) { return; }
    S.ltxFilter = value;
    S.ltxPending = value;
    paintLtx();
    renderGrid();
    send({ type: "ltx_filter", value: value });
  }

  function paintLtx() {
    if (!el.ltx) { return; }
    el.ltx.hidden = !ltxOn();
    if (!ltxOn()) { return; }
    var counts = { all: S.items.length, "2.3": 0, "2.5": 0, unknown: 0 };
    S.items.forEach(function (item) {
      if (item.ltx_version === "2.3" || item.ltx_version === "2.5") { counts[item.ltx_version] += 1; } else { counts.unknown += 1; }
    });
    var here = S.ltx.checkpoint || "";
    el.ltx.querySelectorAll("button[data-ltx]").forEach(function (button) {
      var value = button.dataset.ltx;
      var label = value === "all" ? "All" : value === "unknown" ? "Unknown" : value;
      button.textContent = "";
      button.appendChild(document.createTextNode(label));
      button.appendChild(span("lb-ltxsw-count", String(counts[value])));
      button.setAttribute("aria-checked", value === S.ltxFilter ? "true" : "false");
      button.classList.toggle("lb-ltx-here", value === here);
      var what = value === "all" ? "LoRAs for every LTX release"
        : value === "unknown" ? "LoRAs whose LTX release is not known - right-click one to set it"
          : "LoRAs made for LTX " + value;
      button.title = what + " (" + counts[value] + ")" + (value === here ? " - this checkpoint is LTX " + here : "");
    });
  }

  var SEARCH_FIELDS = { kw: "kw", key: "kw", word: "kw", trigger: "kw",
                        name: "name", civitai: "name", file: "file",
                        filename: "file", tag: "tag" };

  function parseSearch(text) {
    var terms = [];
    String(text || "").trim().toLowerCase().split(/\s+/).forEach(function (chunk) {
      if (!chunk) { return; }
      var split = chunk.indexOf(":");
      if (split > 0) {
        var field = SEARCH_FIELDS[chunk.slice(0, split)];
        var value = chunk.slice(split + 1);
        if (field && value) { terms.push({ field: field, text: value }); return; }
      }
      terms.push({ field: null, text: chunk });
    });
    return terms;
  }

  function sortItems(items) {
    var mode = S.sortMode;
    var byName = function (a, b) {
      return displayName(a).localeCompare(displayName(b), undefined, { sensitivity: "base" });
    };
    var copy = items.slice();

    if (mode === "recent") {
      copy.sort(function (a, b) { return (b.mtime || 0) - (a.mtime || 0) || byName(a, b); });
    } else if (mode === "active") {
      copy.sort(function (a, b) { return (b.active ? 1 : 0) - (a.active ? 1 : 0) || byName(a, b); });
    } else if (mode === "favorite") {
      copy.sort(function (a, b) { return (b.favorite ? 1 : 0) - (a.favorite ? 1 : 0) || byName(a, b); });
    } else if (mode === "civitai") {
      // LoRAs with no catalogue entry sink below the named ones.
      copy.sort(function (a, b) {
        var an = a.civitai_name || "", bn = b.civitai_name || "";
        if (!an !== !bn) { return an ? -1 : 1; }
        return (an || a.name).localeCompare(bn || b.name, undefined, { sensitivity: "base" });
      });
    } else {
      copy.sort(byName);
    }
    return copy;
  }

  function renderGrid() {
    if (!el.grid) { return; }
    var visible = sortItems(shownItems());

    if (!visible.length) {
      el.grid.innerHTML = "";
      var empty = document.createElement("div");
      empty.className = "lb-empty";
      empty.textContent = S.items.length
        ? ltxEmptyText()
        : "No LoRAs available for this model yet. Copy files into the model's LoRA folder and press Refresh.";
      el.grid.appendChild(empty);
      capHeight();
      return;
    }

    var fragment = document.createDocumentFragment();
    visible.forEach(function (item) { fragment.appendChild(buildTile(item)); });
    el.grid.innerHTML = "";
    el.grid.appendChild(fragment);
    capHeight();
    scheduleThumbnails();
  }

  /* Nothing to show: say which filter is why. */
  function ltxEmptyText() {
    if (ltxOn() && S.ltxFilter !== "all" && !S.items.some(matchesLtx)) {
      return S.ltxFilter === "unknown"
        ? "Every LoRA's LTX release is known."
        : "No LoRA is known to be for LTX " + S.ltxFilter + ". Right-click a LoRA to set its release.";
    }
    return "No LoRAs match this filter.";
  }

  function buildTile(item) {
    var tile = document.createElement("div");
    tile.className = "lb-tile" + (item.disabled ? " lb-tile-off" : "");
    tile.dataset.id = item.id;
    tile.tabIndex = 0;
    tile.setAttribute("role", "option");
    tile.setAttribute("aria-selected", item.active ? "true" : "false");
    var tooltip = [displayName(item), item.name];
    if (item.disabled) { tooltip.push("Switched off - click to switch it back on"); }
    if (item.inside) { tooltip.push("In " + item.inside + "'s file - click to add it on its own as well"); }
    if (item.parent) { tooltip.push(item.parent); }
    if ((item.words || []).length) { tooltip.push("Triggers: " + item.words.join(", ")); }
    if (ltxOn()) { tooltip.push(ltxSays(item)); }
    tile.title = tooltip.filter(Boolean).join("\n");

    tile.appendChild(thumbMedia(item.id));

    var badges = document.createElement("div");
    badges.className = "lb-badges";
    var check = document.createElement("span");
    if (item.active || item.disabled) {
      // In the stack either way; hollow while it is switched off.
      check.className = "lb-check" + (item.disabled ? " lb-check-off" : "");
      check.textContent = "\u2713";
    }
    badges.appendChild(check);
    if (item.inside) {
      var inside = span("lb-inside", item.inside.replace(/^\S+ /, ""));
      inside.title = "In " + item.inside + "'s file";
      badges.appendChild(inside);
    }
    if (ltxOn() && item.ltx_version) {
      // Its release; another than the checkpoint's is shown muted.
      var other = !!S.ltx.checkpoint && item.ltx_version !== S.ltx.checkpoint;
      var release = span("lb-ltxv" + (other ? " lb-ltxv-other" : ""), item.ltx_version);
      release.title = ltxSays(item) + (other ? " - this checkpoint is LTX " + S.ltx.checkpoint : "");
      badges.appendChild(release);
    }
    if (item.favorite) {
      var star = document.createElement("span");
      star.className = "lb-star";
      star.textContent = "\u2605";
      star.title = "Favourite";
      badges.appendChild(star);
    }
    tile.appendChild(badges);

    // The tile's own action is Inspect, not Favorite: it is the one thing worth
    // a dedicated target, and Favorite stays in the Inspector and context menu.
    var inspect = document.createElement("button");
    inspect.type = "button";
    inspect.className = "lb-btn lb-tile-inspect";
    inspect.textContent = "i";
    inspect.title = (item.has_catalogue ? "Inspect " : "Inspect / fetch info for ")
      + displayName(item);
    inspect.setAttribute("aria-label", inspect.title);
    inspect.addEventListener("click", function (event) {
      event.stopPropagation();          // inspect, do not toggle the LoRA
      event.preventDefault();
      openInspect(item.id);
    });
    tile.appendChild(inspect);

    // A tile whose preview is a video gets a play control. The still frame
    // stays the thumbnail; the video itself is only fetched on click.
    if (item.has_video) { tile.appendChild(playButton(item.id, tile, displayName(item))); }

    // textContent, never innerHTML: filenames and tags are user-controlled.
    var name = document.createElement("div");
    name.className = "lb-tile-name";
    name.textContent = displayName(item);
    tile.appendChild(name);

    if (item.tag) {
      var tag = document.createElement("span");
      tag.className = "lb-tag";
      tag.textContent = item.tag;
      tile.appendChild(tag);
    }
    return tile;
  }

  /* A tile's or a row's picture: the cached preview, or the placeholder a
     LoRA with none shows. */
  function thumbMedia(id) {
    var thumb = S.thumbs[id];
    if (thumb) {
      var image = document.createElement("img");
      image.className = "lb-thumb";
      image.loading = "lazy";
      image.alt = "";
      image.src = thumb;
      return image;
    }
    var placeholder = document.createElement("div");
    placeholder.className = "lb-thumb lb-placeholder";
    placeholder.setAttribute("aria-hidden", "true");
    placeholder.textContent = "\u25A6";
    return placeholder;
  }

  /* Plays ``holder``'s preview video in place of its still, or stops it. */
  function playButton(id, holder, name) {
    var play = document.createElement("button");
    play.type = "button";
    play.className = "lb-play";
    play.title = "Play preview";
    play.setAttribute("aria-label", "Play preview for " + name);
    play.textContent = "\u25B6";
    play.addEventListener("click", function (event) {
      event.stopPropagation();          // play, do not toggle or inspect the LoRA
      togglePreviewVideo(id, holder);
    });
    return play;
  }

  /* Swap a tile's still frame for a muted looping video, and back again.
     Only one plays at a time and the bytes are fetched on demand, so a library
     full of video previews costs nothing until something is clicked. A row's
     picture plays the same way. */
  function togglePreviewVideo(id, tile) {
    var existing = tile.querySelector("video.lb-thumb");
    if (existing) { stopPreviewVideo(tile); return; }

    if (S.playingTile && S.playingTile !== tile) { stopPreviewVideo(S.playingTile); }
    S.playingTile = tile;
    tile.classList.add("lb-loading");

    var request = { kind: "video", id: id };
    requestMedia(request, function (response) {
      tile.classList.remove("lb-loading");
      if (!response || !response.data) {
        setStatus((response && response.error) || "Preview video unavailable.", true);
        S.playingTile = null;
        return;
      }
      var slot = tile.querySelector(".lb-thumb");
      if (!slot) { return; }
      var video = document.createElement("video");
      video.className = "lb-thumb";
      video.muted = true;               // never any audio
      video.loop = true;
      video.autoplay = true;
      video.playsInline = true;
      video.setAttribute("muted", "");
      video.setAttribute("playsinline", "");
      playVideoReply(video, response, request, {
        wait: function () {
          tile.classList.add("lb-loading");
          setStatus("Converting this preview so your browser can play it...");
        },
        ready: function () {
          tile.classList.remove("lb-loading");
          setStatus("");
        },
        fail: function (message) {
          stopPreviewVideo(tile);
          setStatus(message, true);
        }
      });
      slot.replaceWith(video);
      tile.classList.add("lb-playing");
      var play = tile.querySelector(".lb-play");
      if (play) { play.textContent = "\u23F8"; play.title = "Pause preview"; }
      video.play().catch(function () { /* autoplay refusal is not fatal */ });
    }, VIDEO_WAIT);
  }

  function stopPreviewVideo(tile) {
    var video = tile.querySelector("video.lb-thumb");
    if (video) {
      video.pause();
      releaseVideo(video);
      video.replaceWith(thumbMedia(tile.dataset.id));
    }
    tile.classList.remove("lb-playing", "lb-loading");
    var play = tile.querySelector(".lb-play");
    if (play) { play.textContent = "\u25B6"; play.title = "Play preview"; }
    if (S.playingTile === tile) { S.playingTile = null; }
  }

  /* Cap the browser at three rows: fewer rows shrink to fit, a fourth scrolls. */
  function capHeight() {
    if (!el.grid || !el.gridWrap) { return; }
    var tiles = el.grid.querySelectorAll(".lb-tile");
    if (!tiles.length) {
      el.gridWrap.style.height = "auto";
      el.gridWrap.style.maxHeight = "none";
      return;
    }

    var styles = window.getComputedStyle(el.grid);
    var columns = styles.gridTemplateColumns.split(" ").filter(function (part) { return part; }).length || 1;
    var gap = parseFloat(styles.rowGap) || 6;
    var tileHeight = tiles[0].getBoundingClientRect().height || S.zoomPx;
    var rowCount = Math.ceil(tiles.length / columns);
    var visibleRows = Math.min(rowCount, MAX_VISIBLE_ROWS);
    // The height is set on the box, so its own padding and border have to be in
    // it -- measured, not assumed, because a host stylesheet decides both.
    var wrapStyles = window.getComputedStyle(el.gridWrap);
    var chrome = (parseFloat(wrapStyles.paddingTop) || 0) + (parseFloat(wrapStyles.paddingBottom) || 0) +
      (parseFloat(wrapStyles.borderTopWidth) || 0) + (parseFloat(wrapStyles.borderBottomWidth) || 0);
    var height = visibleRows * tileHeight + (visibleRows - 1) * gap + chrome;

    el.gridWrap.style.height = Math.ceil(height) + "px";
    el.gridWrap.style.maxHeight = Math.ceil(height) + "px";
    el.gridWrap.style.overflowY = rowCount > MAX_VISIBLE_ROWS ? "auto" : "hidden";
  }

  function observeResize() {
    var onResize = function () {
      capHeight();
      // Only a change of width refits the picture column. A row's height
      // changes with what it shows -- and the column's width can decide
      // whether a chip strip needs a scrollbar -- so following heights could
      // see-saw between two sizes.
      var width = el.rows ? el.rows.clientWidth : 0;
      if (width !== S.rowsWidth) {
        S.rowsWidth = width;
        fitThumbColumn();
      }
    };
    if (typeof ResizeObserver === "function") {
      resizeObserver = new ResizeObserver(onResize);
      resizeObserver.observe(el.gridWrap);
      resizeObserver.observe(el.rows);
      return;
    }
    window.addEventListener("resize", onResize);
  }

  /* ------------------------------------------------------- thumbnails */

  function observeVisibility() {
    if (typeof IntersectionObserver !== "function") { return; }
    observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) { return; }
        var id = entry.target.dataset.id;
        if (id && !S.thumbs[id] && !S.requested[id]) {
          S.requested[id] = true;
          S.pendingThumbs.push(id);
        }
      });
      flushThumbnails();
    }, { root: el.gridWrap, rootMargin: "200px 0px" });
  }

  function scheduleThumbnails() {
    if (!observer) {
      // No IntersectionObserver: ask for a bounded first screenful instead.
      shownItems().slice(0, 60).forEach(function (item) {
        if (!S.thumbs[item.id] && !S.requested[item.id]) {
          S.requested[item.id] = true;
          S.pendingThumbs.push(item.id);
        }
      });
      flushThumbnails();
      return;
    }
    observer.disconnect();
    el.grid.querySelectorAll(".lb-tile").forEach(function (tile) { observer.observe(tile); });
  }

  function flushThumbnails() {
    if (!S.pendingThumbs.length) { return; }
    clearTimeout(S.thumbTimer);
    S.thumbTimer = setTimeout(function () {
      // Small batches on purpose: a first-time video preview costs a frame
      // decode server-side, so a large batch would stall behind the slowest
      // file. Smaller rounds let the grid fill in progressively.
      var batch = S.pendingThumbs.splice(0, 16);
      if (batch.length) { requestMedia({ kind: "thumbs", ids: batch }, null); }
    }, 90);
  }

  /* ------------------------------------------------ videos that play */

  /* How long a video request may take: the server converts a video this
     browser cannot play before answering, and gives up after five minutes. */
  var VIDEO_WAIT = 320000;

  /* A video arrives as a data: URI and plays from a blob: URL made of it:
     Firefox refuses data: URIs over 32 MB, so a long preview would fail with
     "No video with supported format and MIME type found." */
  function blobUrl(data) {
    var text = String(data || "");
    var comma = text.indexOf(",");
    if (text.slice(0, 5) !== "data:" || comma < 0 || typeof Blob === "undefined") { return text; }
    var head = text.slice(5, comma);
    try {
      var binary = head.indexOf(";base64") >= 0 ? atob(text.slice(comma + 1)) : decodeURIComponent(text.slice(comma + 1));
      var bytes = new Uint8Array(binary.length);
      for (var i = 0; i < binary.length; i += 1) { bytes[i] = binary.charCodeAt(i); }
      return URL.createObjectURL(new Blob([bytes], { type: head.split(";")[0] || "video/mp4" }));
    } catch (error) {
      return text;
    }
  }

  function setVideoData(video, data) {
    releaseVideo(video);
    video.src = blobUrl(data);
  }

  /* A blob: URL keeps the whole video in memory until it is let go. */
  function releaseVideo(video) {
    var source = (video && video.getAttribute("src")) || "";
    if (source.indexOf("blob:") === 0) {
      try { URL.revokeObjectURL(source); } catch (error) { /* already gone */ }
    }
  }

  function releaseVideos(root) {
    if (root) { root.querySelectorAll("video").forEach(releaseVideo); }
  }

  /* Play the video a reply carries in `video`. Should this browser not play
     it -- HEVC in Firefox, say -- the server is asked once for a copy
     converted to H.264: `hooks.wait()` while it is made, `hooks.ready()` when
     it is in, `hooks.fail(sentence)` when nothing will play. */
  function playVideoReply(video, response, request, hooks) {
    var asked = !!(response.converted || request.convert);
    setVideoData(video, response.data);
    video.title = response.note || "";
    video.addEventListener("error", function () {
      if (asked) {
        hooks.fail("This video can't play in your browser.");
        return;
      }
      asked = true;
      hooks.wait();
      var again = { convert: true };
      Object.keys(request).forEach(function (key) {
        if (key !== "seq" && key !== "convert") { again[key] = request[key]; }
      });
      requestMedia(again, function (reply) {
        if (!video.isConnected) { return; }
        if (!reply || !reply.data) {
          hooks.fail((reply && reply.error) || "This video can't play in your browser.");
          return;
        }
        setVideoData(video, reply.data);
        video.title = reply.note || "";
        hooks.ready(reply);
        var started = video.play();
        if (started && started.catch) { started.catch(function () {}); }
      }, VIDEO_WAIT);
    });
  }

  /* One hidden bridge serves thumbnails, catalogue detail and media bytes, so
     requests are queued and answered strictly in order. A dropped reply must
     not wedge the queue, hence the timeout. */
  function requestMedia(request, callback, timeoutMs) {
    S.mediaQueue.push({ request: request, callback: callback, timeout: timeoutMs || 30000 });
    pumpMedia();
  }

  function pumpMedia() {
    if (S.mediaInFlight || !S.mediaQueue.length) { return; }
    var job = S.mediaQueue.shift();
    // The server echoes this back, which keeps every reply's text unique:
    // Gradio raises no change event when a reply equals the one before it, so
    // a repeated answer would otherwise sit unheard until the timeout.
    S.mediaSeq += 1;
    job.request.seq = S.mediaSeq;
    S.mediaInFlight = job;
    if (!setHidden(IDS.thumbReq, JSON.stringify(job.request))) {
      S.mediaInFlight = null;
      return;
    }
    clickHidden(IDS.thumbBtn);
    S.mediaTimer = setTimeout(function () { finishMedia(null); }, job.timeout);
  }

  function finishMedia(response) {
    clearTimeout(S.mediaTimer);
    var job = S.mediaInFlight;
    S.mediaInFlight = null;
    if (job && job.callback) {
      try { job.callback(response); } catch (error) { console.error("[LoRA Browser]", error); }
    }
    pumpMedia();
  }

  function applyMedia(json) {
    var payload = null;
    try { payload = JSON.parse(json || "{}"); } catch (error) { payload = null; }
    if (payload && payload.kind === "thumbs") { applyThumbBatch(payload); }
    // A late reply to a request that already timed out is not the answer to
    // the one now in flight; thumbnails above are keyed by id, so still useful.
    var job = S.mediaInFlight;
    if (payload && payload.seq !== undefined && (!job || payload.seq !== job.request.seq)) { return; }
    finishMedia(payload);
  }

  function applyThumbBatch(payload) {
    var map = payload.thumbs || {};
    Object.keys(map).forEach(function (id) {
      if (map[id]) { S.thumbs[id] = map[id]; }
    });

    // Swap placeholders in place -- the tile's and the row's -- because
    // rebuilding the grid here would fight scroll.
    Object.keys(map).forEach(function (id) {
      if (!map[id]) { return; }
      var key = cssEscape(id);
      var holders = [el.grid.querySelector('.lb-tile[data-id="' + key + '"]')];
      if (el.rows) {
        el.rows.querySelectorAll('[data-thumb="' + key + '"]').forEach(function (node) { holders.push(node); });
      }
      if (S.dialog) {
        S.dialog.querySelectorAll('[data-thumb="' + key + '"]').forEach(function (node) { holders.push(node); });
      }
      holders.forEach(function (holder) {
        var placeholder = holder && holder.querySelector(".lb-thumb");
        if (!placeholder || placeholder.tagName !== "DIV") { return; }
        placeholder.replaceWith(thumbMedia(id));
      });
    });
    if (S.pendingThumbs.length) { flushThumbnails(); }
  }

  /* A row shows its LoRA's picture too, and a row's tile can be scrolled out
     of view or filtered away -- so the rows ask for theirs themselves. */
  function requestRowThumbs() {
    var ids = [];
    S.rows.forEach(function (row) {
      ids.push(sourceId(row));
      (row.members || []).forEach(function (member) { ids.push(sourceId(member)); });
    });
    ids.forEach(function (id) {
      if (!S.byId[id] || S.thumbs[id] || S.requested[id]) { return; }
      S.requested[id] = true;
      S.pendingThumbs.push(id);
    });
    flushThumbnails();
  }

  function cssEscape(value) {
    if (window.CSS && window.CSS.escape) { return window.CSS.escape(value); }
    return String(value).replace(/["\\]/g, "\\$&");
  }

  /* ------------------------------------------------------ active rows */

  /* An open LoRA is the same editor in a card, under its line in the list,
   * or full screen:
   *
   *   [Full screen] [Inspect] [Remove]
   *   [Phase 1  0.71] [Phase 2  ~ Per step]          (more than one phase)
   *   [ One strength | ~ Per step ]                   a phase is one or the other
   *   one strength:  [-]  ------ slider ------  [0.71]  [+]
   *   per step:      a bar for every step -- tap one to select it, only
   *                  it -- then the same [-] slider [number] [+] for it.
   *                  In Drag, a bar dragged up or down is set as it goes,
   *                  the other steps following it by "Others follow"
   *
   * The slider covers 0..1; the number takes any strength WanGP takes, -2 as
   * well as 0.5, and -/+ move by 0.01 past either end. A value outside 0..1
   * says so under the control, and a bar shows it past its zero line or
   * capped at its top.
   *
   * Per step is the phase's comma schedule, a value per step of the run. One
   * strength puts it aside rather than deleting it: switching back brings the
   * values back while the panel is open.
   *
   * A switched-off row keeps everything and shows what switching it back on
   * brings back; nothing in it is editable until it is on.
   *
   * Which phase and which steps are selected is view state held here; the
   * values are WanGP's, written through Python. Full screen is a view change
   * too: a sheet over the page with the same editor in it. */

  function isOn(row) { return row.enabled !== false; }

  /* What a row can edit: nothing while it is switched off, preserved syntax,
     or a schedule this guidance mode cannot show truthfully. */
  function rowEditable(row) {
    if (!isOn(row) || row.multiplier_kind === "advanced") { return false; }
    return !(row.multiplier_kind === "scheduled" && !S.schedulingEnabled);
  }

  function phaseOf(row) {
    var count = Math.max(1, (row.phase_values || []).length);
    if (row.pinned_phase && row.pinned_phase <= count) { return row.pinned_phase - 1; }
    var phase = S.selectedPhaseById[row.id];
    if (phase === undefined || phase < 0 || phase >= count) { phase = 0; }
    return phase;
  }

  function scheduleOf(row, phase) {
    var list = row.phase_schedules || [];
    var index = row.schedule_shared ? 0 : phase;
    return list[index] || null;
  }

  function rowsKey() {
    return S.rows.map(function (row) {
      return rowKeyParts(row).concat(row.sound_track ? rowKeyParts(row.sound_track) : [])
        .concat((row.phase_tracks || []).reduce(function (all, track) { return all.concat(rowKeyParts(track)); }, []))
        .join(":");
    }).join("|") + "#" + S.phases.effective + "#" + S.nameMode + "#" + S.steps
      + "#" + S.phaseSteps.join(",") + "#" + (S.schedulingEnabled ? "sched" : "nosched")
      + "#" + S.view + "#" + S.openRow + "#" + S.fullKey + "#" + (S.avSupported ? "av" : "")
      + "#" + (S.selecting ? "sel:" + Object.keys(S.selected).sort().join(",") : "")
      + "#" + (canReorder() ? "drag" : gripColumn() ? "col" : "");
  }

  /* What decides a row's structure -- its own, or one side's. Values are not
     structure: they repaint in place, so a payload that only moved a number
     never takes the focus out of a field. */
  function rowKeyParts(row) {
    var phase = phaseOf(row);
    var schedule = scheduleOf(row, phase);
    var shape = schedule
      ? [schedule.slots, schedule.editable, schedule.drawn_past_end || 0, schedule.stage || 0,
        schedule.normalization_required ? "n" : ""].join("/")
      : "-";
    // Shared is structure too: the chip strip differs, and a list with no
    // ';' turning into one per stage keeps the same stage-1 shape.
    // So is what "Fill from stage 1" offers: its tooltip names the values.
    var fill = row.stage_2_fill;
    // Which phases run per step: each one's chip and switch say so.
    var scheduled = (row.phase_schedules || []).map(function (each) {
      return each && each.active ? "1" : "0";
    }).join("");
    return [
      row.id, rowName(row), row.multiplier_kind, (row.phase_values || []).length,
      row.missing ? "m" : "", row.system_managed ? "s" : "",
      isOn(row) ? "on" : "off:" + (row.summary || ""),
      phase, shape, (S.pickedSteps[stepsKey(row, phase)] || []).join("."),
      row.schedule_shared ? "shared" : "own", scheduled,
      (row.parked || []).map(function (kept) { return kept ? "1" : "0"; }).join(""),
      fill ? (fill.empty ? "fill-none" : "fill-" + fill.values.join(",")) : "",
      // What a list cell is, though not the values it shows.
      (row.phase_summary || []).map(function (cell) {
        return cell.kind === "steps" ? "s" + cell.steps : cell.kind;
      }).join(","),
      row.kind || "", row.mode || "", buildState(row.build), row.skipped ? "sk" : "", row.empty ? "e" : "",
      (row.members || []).map(function (member) {
        return [member.id, member.mode, buildState(member.build), member.enabled === false ? 0 : 1, rowName(member)].join("/");
      }).join(","),
      row.bake ? [buildState(row.bake), row.bake.rank, row.bake.quality, row.bake.kept, row.bake.default_rank,
        (row.bake.files || []).length].join("/") : "",
      row.separate ? "sep" : "", row.track || ""
    ];
  }

  function renderRows(force) {
    if (!el.rows) { return; }
    // Never rebuild the DOM under a pointer that is dragging something.
    if (S.dragging) { return; }

    var key = rowsKey();
    if (!force && key === S.rowsKey) {
      updateRowValues();
      return;
    }
    S.rowsKey = key;

    var fragment = document.createDocumentFragment();
    if (S.view === "list" && S.rows.length) {
      fragment.appendChild(buildList());
    } else {
      S.rows.forEach(function (row) { fragment.appendChild(buildRow(row)); });
    }
    el.rows.classList.toggle("lb-rows-list", S.view === "list");
    el.rows.innerHTML = "";
    if (!S.rows.length) {
      var empty = document.createElement("div");
      empty.className = "lb-empty";
      empty.textContent = "No LoRAs are active. Click a thumbnail to include one.";
      el.rows.appendChild(empty);
    } else {
      el.rows.appendChild(fragment);
    }
    fitThumbColumn();
    requestRowThumbs();
    paintCollapseAll();
    paintSheet();
    if (S.reorderFocus) {
      // The handle that was moved keeps the keyboard.
      var grip = el.rows.querySelector('.lb-li-grip[data-key="' + cssEscape(S.reorderFocus) + '"]');
      S.reorderFocus = "";
      if (grip) { grip.focus({ preventScroll: true }); }
    }
  }

  /* Closes the open LoRA, and full screen with it. A view change, as each
     row's own Done is: nothing in it changes. */
  function collapseAll() {
    S.openRow = "";
    S.fullKey = "";
    renderRows(true);
  }

  function paintCollapseAll() {
    if (!el.collapseAll) { return; }
    var open = (S.view === "list" && !!S.openRow) || !!S.fullKey;
    el.collapseAll.disabled = !open;
    el.collapseAll.title = open ? "Close the open LoRA - nothing in it changes" : "No LoRA is open";
  }

  /* ------------------------------------------------------- reordering

     While every line of the list is closed, each has a handle: drag it up or
     down, or focus it and press the arrow keys. A group moves whole, its
     LoRAs with it; WanGP's own LoRAs stay where WanGP put them. Each move
     goes to WanGP at once, as its LoRAs and multipliers in the new order.
     Open a line -- or full screen, or Select -- and the handles go: an open
     editor is no thing to drag. They come back when it closes. */

  function movableRow(row) {
    return !row.system_managed && row.kind !== "double";
  }

  /* The handles' column: kept, empty, while a line is open, so closing it
     shifts nothing sideways. */
  function gripColumn() {
    return S.view === "list" && !S.selecting && S.rows.filter(movableRow).length > 1;
  }

  function canReorder() {
    if (!gripColumn() || S.fullKey) { return false; }
    return !(S.openRow && S.rows.some(function (row) { return rowKey(row) === S.openRow; }));
  }

  /* The rows in a new order -- ``keys`` the movable ones' -- shown at once,
     then sent; the payload that follows confirms it. */
  function commitOrder(keys, focusKey) {
    var byKey = {};
    S.rows.forEach(function (row) { byKey[rowKey(row)] = row; });
    var queue = keys.map(function (key) { return byKey[key]; }).filter(Boolean);
    S.rows = S.rows.map(function (row) { return movableRow(row) ? queue.shift() || row : row; });
    S.reorderFocus = focusKey || "";
    renderRows(true);
    send({ type: "reorder", order: keys });
  }

  /* The click a drag ends with lands on the line it was let go over. */
  function justDragged() {
    return Date.now() - S.draggedAt < 400;
  }

  function movableKeys(list) {
    return Array.prototype.map.call(list.querySelectorAll(".lb-li-unit:not(.lb-li-fixed)"), function (unit) {
      return unit.dataset.key;
    });
  }

  /* The arrow keys on a focused handle move its LoRA one place. */
  function onGripKey(event) {
    var unit = event.target.closest(".lb-li-unit");
    var list = unit && unit.closest(".lb-list");
    if (!list || (event.key !== "ArrowUp" && event.key !== "ArrowDown")) { return; }
    event.preventDefault();
    var keys = movableKeys(list);
    var from = keys.indexOf(unit.dataset.key);
    var to = from + (event.key === "ArrowUp" ? -1 : 1);
    if (from < 0 || to < 0 || to >= keys.length) { return; }
    keys.splice(to, 0, keys.splice(from, 1)[0]);
    commitOrder(keys, unit.dataset.key);
  }

  /* What scrolls the list: the nearest scrolling box, or the page. */
  function scrollerOf(node) {
    for (var at = node.parentElement; at && at !== document.body && at !== document.documentElement; at = at.parentElement) {
      var style = window.getComputedStyle(at);
      if (/(auto|scroll|overlay)/.test(style.overflowY) && at.scrollHeight > at.clientHeight + 1) { return at; }
    }
    return document.scrollingElement || document.documentElement;
  }

  /* Dragging a line by its handle: it follows the pointer, the others make
     room, and where it is let go is where it goes. Near the top or bottom of
     the screen the page scrolls along. Anywhere else on a line, a click opens
     it and a finger scrolls the page, as ever. */
  function wireReorder(list) {
    list.addEventListener("pointerdown", function (event) {
      if (event.button !== 0 || !canReorder() || !event.target.closest(".lb-li-grip")) { return; }
      var unit = event.target.closest(".lb-li-unit");
      if (!unit || unit.classList.contains("lb-li-fixed") || !list.contains(unit)) { return; }
      var pointer = event.pointerId;
      var startY = event.clientY;
      var lastY = startY;
      var box = scrollerOf(list);
      var scroll0 = box.scrollTop;
      var started = false;
      var units, rects, from, to, room, frame = 0;

      var begin = function () {
        started = true;
        S.dragging = true;
        units = Array.prototype.slice.call(list.querySelectorAll(".lb-li-unit:not(.lb-li-fixed)"));
        rects = units.map(function (node) { return node.getBoundingClientRect(); });
        from = units.indexOf(unit);
        to = from;
        var gap = units.length > 1 ? Math.max(0, rects[1].top - rects[0].bottom) : 0;
        room = rects[from].height + gap;
        unit.classList.add("lb-li-lifted");
        list.classList.add("lb-list-dragging");
        try { unit.setPointerCapture(pointer); } catch (error) { /* not capturable */ }
      };

      var place = function () {
        var scrolled = box.scrollTop - scroll0;
        var moved = lastY - startY + scrolled;
        unit.style.transform = "translateY(" + moved + "px)";
        // Going up, its top edge passing a line's middle puts it before that
        // line; going down, its bottom edge -- so a tall group goes where its
        // handle is taken, not where its middle happens to be.
        var top = rects[from].top + moved;
        var bottom = rects[from].bottom + moved;
        var target = from;
        rects.forEach(function (rect, index) {
          var mid = rect.top + rect.height / 2;
          if (index < from && top < mid) { target = Math.min(target, index); }
          if (index > from && bottom > mid) { target = Math.max(target, index); }
        });
        to = target;
        units.forEach(function (other, index) {
          if (index === from) { return; }
          var shift = (from < to && index > from && index <= to) ? -room
            : ((from > to && index >= to && index < from) ? room : 0);
          other.style.transform = shift ? "translateY(" + shift + "px)" : "";
        });
      };

      var edge = function () {
        frame = 0;
        if (!started) { return; }
        var top = box === (document.scrollingElement || document.documentElement) ? 0 : box.getBoundingClientRect().top;
        var bottom = box === (document.scrollingElement || document.documentElement)
          ? window.innerHeight : box.getBoundingClientRect().bottom;
        var speed = lastY < top + 48 ? -Math.ceil((top + 48 - lastY) / 4)
          : (lastY > bottom - 48 ? Math.ceil((lastY - bottom + 48) / 4) : 0);
        if (speed) {
          var before = box.scrollTop;
          box.scrollTop = before + speed;
          if (box.scrollTop !== before) { place(); }
          frame = window.requestAnimationFrame(edge);
        }
      };

      var move = function (moveEvent) {
        if (moveEvent.pointerId !== pointer) { return; }
        lastY = moveEvent.clientY;
        if (!started) {
          if (Math.abs(lastY - startY) < 4) { return; }
          begin();
        }
        moveEvent.preventDefault();
        place();
        if (!frame) { frame = window.requestAnimationFrame(edge); }
      };

      var end = function (endEvent) {
        if (endEvent.pointerId !== pointer) { return; }
        window.removeEventListener("pointermove", move, true);
        window.removeEventListener("pointerup", end, true);
        window.removeEventListener("pointercancel", end, true);
        if (frame) { window.cancelAnimationFrame(frame); }
        if (!started) { return; }
        S.dragging = false;
        S.draggedAt = Date.now();
        list.classList.remove("lb-list-dragging");
        units.forEach(function (node) { node.style.transform = ""; });
        unit.classList.remove("lb-li-lifted");
        var keys = units.map(function (node) { return node.dataset.key; });
        if (endEvent.type === "pointerup" && to !== from) {
          keys.splice(to, 0, keys.splice(from, 1)[0]);
          commitOrder(keys, unit.dataset.key);
        } else {
          renderRows(true);
        }
      };

      window.addEventListener("pointermove", move, true);
      window.addEventListener("pointerup", end, true);
      window.addEventListener("pointercancel", end, true);
    });
  }

  /* The picture column is as wide as a card at rest is tall -- a card showing
     one strength, not a phase's steps -- so such a card shows a square; and
     it is that wide on every card, so switches, names and controls stay in one
     column. A taller card (steps, two strengths) or a shorter one (switched
     off) crops its picture to its own height rather than pushing its controls
     sideways. A narrow panel gives the picture less of its width. */
  function fitThumbColumn() {
    if (!el.rows) { return; }
    var width = el.rows.clientWidth;
    if (!width) { return; }                  // a hidden tab measures nothing
    var rest = 0;
    el.rows.querySelectorAll(".lb-row:not(.lb-row-inline)").forEach(function (node) {
      // A card with two strengths, or with steps, is taller; it crops.
      if (node.querySelector(".lb-track, .lb-steps")) { return; }
      if (node.querySelector(".lb-weight-main")) {
        var height = node.clientHeight;
        node.querySelectorAll(".lb-row-extra, .lb-members").forEach(function (part) { height -= part.offsetHeight; });
        rest = Math.max(rest, height);
      }
    });
    if (!rest) { return; }                   // nothing at rest: keep the last size
    // A phone's panel leaves the controls the width rather than the picture.
    var side = Math.round(Math.max(56, Math.min(rest, 168, width * (width < 520 ? 0.15 : 0.24))));
    var current = parseFloat(el.rows.style.getPropertyValue("--lb-thumb")) || 0;
    if (Math.abs(side - current) >= 2) { el.rows.style.setProperty("--lb-thumb", side + "px"); }
  }

  /* Repaint values without touching structure, for payloads that only moved a
     number (and so must not steal focus or interrupt a gesture). */
  function updateRowValues() {
    S.rows.forEach(function (row) {
      var selector = '.lb-row[data-id="' + cssEscape(row.id) + '"]';
      editorRoots().forEach(function (root) {
        root.querySelectorAll(selector).forEach(function (node) {
          if (node.__lbPaint) { node.__lbPaint(row); }
        });
      });
      var item = el.rows.querySelector('.lb-li[data-id="' + cssEscape(row.id) + '"]');
      if (item && item.__lbPaint) { item.__lbPaint(row); }
    });
  }

  /* One LoRA's editor. A card shows its picture and its own top line; under
     its line in the list, or full screen, the line above it or the sheet's
     header already does, so it opens on its tools instead. */
  function buildRow(row, options) {
    var inSheet = !!(options && options.sheet);
    var inline = inSheet || S.view === "list";
    var node = document.createElement("div");
    node.className = "lb-row" + (row.missing ? " lb-missing" : "") + (isOn(row) ? "" : " lb-row-off") +
      (row.kind === "group" ? " lb-row-group" : "") + (inline ? " lb-row-inline" : "") +
      (inSheet ? " lb-row-sheet" : "");
    node.dataset.id = row.id;

    var tracks = tracksOf(row);
    // A phase file is always shown as one, even the only one a group has.
    var single = tracks.length === 1 && !tracks[0].pinned_phase;

    if (!inline) { node.appendChild(buildRowThumb(row)); }
    var main = document.createElement("div");
    main.className = "lb-row-main";
    node.appendChild(main);
    main.appendChild(inline ? buildToolbar(row, inSheet) : buildRowTop(row));

    // Full screen has it: the panel keeps its place and says where it went.
    if (!inSheet && S.fullKey === rowKey(row)) {
      main.appendChild(span("lb-full-note", "Open in full screen."));
      return node;
    }
    if (row.kind === "group") { main.appendChild(buildMembers(row)); }

    if (!isOn(row)) {
      main.appendChild(buildOffSummary(row));
      appendExtras(node, row);
      if (inline && !inSheet) { node.appendChild(doneBar(row)); }
      return node;
    }

    var painters = [];
    if (single) {
      if (inline) { main.appendChild(editorHeading("Strength")); }
      painters = buildStrengths(main, row, rowName(row), inline);
      var holder = !inline ? main.querySelector(".lb-top-clip") : null;
      if (holder) { appendClip(holder, row, rowName(row), painters, true); }
    } else {
      // One LoRA, two strengths: each side gets the editor a LoRA has.
      tracks.forEach(function (track, index) {
        var pinned = track.pinned_phase || 0;
        var side = pinned ? "phase" : (track.track === "sound" ? "sound" : "picture");
        var title = pinned ? "Phase " + pinned + " file" : (side === "sound" ? "Sound" : "Picture");
        var section = document.createElement("div");
        section.className = "lb-track lb-track-" + side;
        section.dataset.id = track.id;
        var head = document.createElement("div");
        head.className = "lb-track-head";
        if (!pinned) { head.appendChild(icon(side)); }
        head.appendChild(span("lb-track-name", title));
        if (pinned) { head.appendChild(span("lb-muted lb-track-note", "runs in phase " + pinned + " only")); }
        section.appendChild(head);
        if (pinned && row.shrink && S.avSupported) {
          section.appendChild(fileModeLine(row, track, rowName(row) + " phase " + pinned + " file"));
        }
        var trackLabel = rowName(row) + " " + (pinned ? "phase " + pinned : side);
        var sidePainters = buildStrengths(section, track, trackLabel, inline);
        if (!inline) { appendClip(head, track, trackLabel, sidePainters, true); }
        sidePainters.forEach(function (paint) {
          painters.push(function (next) {
            var current = tracksOf(next)[index];
            if (current) { paint(current); }
          });
        });
        main.appendChild(section);
      });
    }

    appendExtras(node, row);
    if (inline && !inSheet) { node.appendChild(doneBar(row)); }
    node.__lbPaint = function (next) {
      painters.forEach(function (paint) { paint(next); });
    };
    return node;
  }

  function currentValue(row, phase, schedule) {
    var pending = S.localValues[baseKey(row.id, phase)];
    if (pending !== undefined) { return pending; }
    if (schedule) { return schedule.base; }
    var values = row.phase_values || [];
    return values[phase] !== undefined ? values[phase] : 1;
  }

  /* An edit is the user's until WanGP has answered for it. Keys are per
     control so two of them cannot overwrite each other. */
  function baseKey(id, phase) { return id + "#" + phase; }

  /* The LoRA's picture, so a row is known at a glance: the tile's preview -- a
     video's first frame, with the tile's play control -- or the placeholder a
     LoRA with none shows, so every row keeps the same margin. Pressing it
     opens Inspect, as the "i" beside the name does. */
  function buildRowThumb(row) {
    var cell = document.createElement("div");
    cell.className = "lb-row-thumb";
    cell.dataset.id = row.id;

    if (row.kind === "group") {
      // A group shows its members' pictures, one above the other.
      cell.classList.add("lb-row-thumb-group");
      (row.members || []).slice(0, 3).forEach(function (member) {
        var part = document.createElement("div");
        part.className = "lb-thumb-part";
        part.dataset.thumb = sourceId(member);
        part.appendChild(thumbMedia(sourceId(member)));
        cell.appendChild(part);
      });
      return cell;
    }

    var source = sourceId(row);
    cell.dataset.thumb = source;
    var label = (row.has_catalogue ? "Inspect " : "Inspect / fetch info for ")
      + (row.civitai_name || row.name);
    var open = document.createElement("button");
    open.type = "button";
    open.className = "lb-row-thumb-open";
    open.title = label;
    open.setAttribute("aria-label", label);
    open.appendChild(thumbMedia(source));
    open.addEventListener("click", function () { openInspect(source); });
    cell.appendChild(open);

    var item = S.byId[source];
    if (item && item.has_video) { cell.appendChild(playButton(source, cell, rowName(row))); }
    return cell;
  }

  /* A card's top line: on/off, the name, then full screen, Inspect (or
     Ungroup for a group) and Remove -- Remove at the far edge, apart. */
  function buildRowTop(row) {
    var top = document.createElement("div");
    top.className = "lb-row-top";

    // On/off first: the one thing worth reaching without looking. WanGP's own
    // accelerator LoRAs are its to manage, so they have no switch.
    if (!row.system_managed) {
      top.appendChild(powerSwitch(row));
    }

    // The name truncates before the controls do; the full one is in the tooltip.
    var name = document.createElement("div");
    name.className = "lb-row-name";
    name.textContent = rowName(row);
    name.title = [row.civitai_name, row.name].filter(Boolean).join("\n");
    if (row.kind === "group") {
      name.title = rowName(row) + ": " + (row.members || []).map(rowName).join(", ");
      name.appendChild(note((row.members || []).length + (row.shrink ? " LoRAs" + shrunkWhere(row) : " LoRAs move as one")));
    }
    if (row.system_managed) { name.appendChild(note("WanGP-managed")); }
    if (row.missing) { name.appendChild(note("Missing locally")); }
    if (row.double) { name.appendChild(doublePill(row)); }
    top.appendChild(name);

    // Copy and Paste, for a card's one strength (filled in by buildRow).
    top.appendChild(span("lb-top-clip"));
    top.appendChild(fullScreenButton(row, false));

    if (row.kind === "group") {
      top.appendChild(row.shrink ? unshrinkButton(row) : makeButton("Ungroup", "lb-btn lb-ungroup", function () {
        send({ type: "ungroup", group: row.group });
      }, "Make these separate LoRAs again; each keeps the group's strength and schedule"));
    } else {
      // One tap from every card to the full record.
      var inspect = makeButton("i", "lb-btn lb-icon lb-inspect", function () { openInspect(sourceId(row)); },
        (row.has_catalogue ? "Inspect " : "Inspect / fetch info for ") + (row.civitai_name || row.name));
      inspect.setAttribute("aria-label", inspect.title);
      top.appendChild(inspect);
    }

    // Remove stays isolated at the far edge so it is never hit by accident.
    var remove = makeButton("×", "lb-btn lb-icon lb-remove", function () {
      send(row.kind === "group" ? { type: "remove", id: row.id, group: row.group } : { type: "remove", id: row.id });
    }, "Remove " + rowName(row) + (isOn(row) ? "" : " - and forget its settings"));
    remove.setAttribute("aria-label", "Remove " + rowName(row));
    top.appendChild(remove);
    return top;
  }

  /* Off is not removed: the LoRA keeps its strength, schedule and place, and
     WanGP neither loads nor applies it. */
  function powerSwitch(row) {
    var on = isOn(row);
    var power = document.createElement("button");
    power.type = "button";
    power.className = "lb-switch" + (on ? " lb-on" : "");
    power.setAttribute("role", "switch");
    power.setAttribute("aria-checked", on ? "true" : "false");
    power.setAttribute("aria-label", "Apply " + rowName(row));
    if (row.double) {
      // WanGP cannot apply one LoRA twice: this copy waits for the other.
      power.disabled = true;
      power.classList.add("lb-switch-locked");
      power.title = doubleText(row);
      return power;
    }
    power.title = on
      ? "Applied - switch off to skip it and keep its settings"
      : row.skipped && row.empty
        ? "Switched off: " + (MODE_LABEL[row.mode] || "this mode").toLowerCase() +
          " leaves it nothing to apply. Switch on to apply it as normal"
        : "Switched off - kept, not applied. Switch on to apply it again";
    power.addEventListener("click", function (event) {
      event.stopPropagation();
      send(row.kind === "group"
        ? { type: "set_enabled", id: row.id, value: !on, group: row.group }
        : { type: "set_enabled", id: row.id, value: !on });
    });
    return power;
  }

  function doubleText(row) {
    return "A double: " + rowName(row) + " is already in the stack, and WanGP cannot apply one LoRA twice. " +
      "It stays off until the other copy is gone; then it can be switched on.";
  }

  /* What a switched-off LoRA brings back when it is switched on again. */
  function buildOffSummary(row) {
    var line = document.createElement("div");
    line.className = "lb-off-summary";
    if (row.double) {
      line.classList.add("lb-off-double");
      line.appendChild(span("lb-off-label", "Double"));
      line.appendChild(span("lb-off-text", doubleText(row)));
      return line;
    }
    var label = document.createElement("span");
    label.className = "lb-off-label";
    label.textContent = "Off";
    line.appendChild(label);
    var text = document.createElement("span");
    text.className = "lb-off-text";
    if (row.phase_tracks && row.phase_tracks.length) {
      text.textContent = row.phase_tracks.map(function (track) {
        return "Phase " + track.pinned_phase + " file x" + (track.multiplier_raw || "");
      }).join("  \u00b7  ");
    } else if (row.sound_track) {
      var sound = row.sound_track;
      text.textContent = "Picture x" + (row.summary || row.multiplier_raw || "") +
        "  \u00b7  Sound x" + (sound.summary || sound.multiplier_raw || "");
      text.title = "Kept while it is off: picture x" + (row.multiplier_raw || "") +
        ", sound x" + (sound.multiplier_raw || "");
    } else {
      text.textContent = row.summary || row.multiplier_raw || "";
      text.title = "Kept while it is off: " + (row.multiplier_raw || "");
    }
    line.appendChild(text);
    return line;
  }

  /* A schedule in a guidance mode that cannot show one truthfully: what it
     says, and why it waits for One Phase. Nothing here rewrites it. */
  function buildKeptSchedule(row) {
    var wrap = document.createElement("div");
    wrap.className = "lb-preserved";
    var summary = document.createElement("div");
    summary.className = "lb-kept-summary";
    summary.textContent = row.summary || row.multiplier_raw;
    summary.title = row.multiplier_raw || "";
    wrap.appendChild(summary);
    var why = document.createElement("div");
    why.className = "lb-preserved-note";
    why.textContent = row.schedule_reason || S.schedulingDisabledReason;
    wrap.appendChild(why);
    return wrap;
  }

  /* A multiplier this editor will not rewrite: branch syntax, or a phase
     structure only WanGP's own parser can expand. */
  function buildPreserved(row) {
    var wrap = document.createElement("div");
    wrap.className = "lb-preserved";

    var raw = document.createElement("code");
    raw.className = "lb-advanced";
    raw.title = "Preserved exactly as imported";
    raw.textContent = row.multiplier_raw;
    wrap.appendChild(raw);

    if (row.schedule_reason) {
      var why = document.createElement("div");
      why.className = "lb-preserved-note";
      why.textContent = row.schedule_reason;
      wrap.appendChild(why);
    }

    var convert = document.createElement("button");
    convert.type = "button";
    convert.className = "lb-btn";
    convert.textContent = "Use sliders";
    convert.title = "Replace this multiplier with a simple one";
    convert.addEventListener("click", function () {
      if (!window.confirm("Replace the multiplier '" + row.multiplier_raw + "' with a simple one?")) { return; }
      send({ type: "convert_simple", id: row.id });
    });
    wrap.appendChild(convert);
    return wrap;
  }

  /* The one mark for "this phase runs per step" -- its strength changes from
     step to step, which is what the wave stands for -- wherever it shows: a
     phase chip, the Per step switch, a list cell. The theme's
     text colour as a fill with the card colour on it, so it stands out from a
     plain value in any theme, whatever its accent. */
  function schedBadge(label) {
    var badge = document.createElement("span");
    badge.className = "lb-sched-badge";
    var wave = document.createElement("span");
    wave.className = "lb-wave";
    wave.setAttribute("aria-hidden", "true");
    wave.textContent = "\u223F";
    badge.appendChild(wave);
    badge.appendChild(document.createTextNode(label));
    return badge;
  }

  /* Phase chips: every effective phase, its current value, and which one the
     controls under them are editing. A phase run per step has no single
     value, so its chip says so rather than show a number that is not applied
     anywhere. */
  function chipReadout(row, index) {
    var phaseName = S.phaseLabels[index] || ("Phase " + (index + 1));
    var schedule = scheduleOf(row, index);
    if (schedule && schedule.active) {
      return {
        scheduled: true,
        text: "Per step",
        title: phaseName + " runs per step: each of its " + plural(schedule.slots, "step", "steps") +
          " at a value of its own"
      };
    }
    var values = row.phase_values || [];
    var value = values[index] !== undefined ? values[index] : 1;
    return {
      scheduled: false,
      text: fmt(schedule ? schedule.base : value),
      title: phaseName + " is one strength over every step"
    };
  }

  function buildPhaseStrip(row, phase, scheduling) {
    var strip = document.createElement("div");
    strip.className = "lb-phase-strip";
    var values = row.phase_values || [];
    var chipValues = [];

    values.forEach(function (value, index) {
      var shown = chipReadout(row, index);
      var chip = document.createElement("button");
      chip.type = "button";
      chip.className = "lb-chip" + (index === phase ? " lb-on" : "") +
        (shown.scheduled ? " lb-chip-sched" : "");
      chip.setAttribute("aria-pressed", index === phase ? "true" : "false");
      chip.appendChild(document.createTextNode((S.phaseLabels[index] || ("Phase " + (index + 1))) + " "));
      // A plain value can change under a drag and is repainted in place; a
      // scheduled phase's badge only changes with the structure.
      var readout = shown.scheduled ? null : document.createElement("strong");
      if (readout) {
        readout.textContent = shown.text;
        chip.appendChild(readout);
      } else {
        chip.appendChild(schedBadge(shown.text));
      }
      chip.title = shown.title;
      if (row.pinned_phase && index !== row.pinned_phase - 1) {
        // A phase file runs in its phase only: the others are not its own.
        chip.disabled = true;
        chip.classList.add("lb-chip-locked");
        chip.title = "Phase " + row.pinned_phase + "'s file runs in phase " + row.pinned_phase +
          " only: it is 0 in " + (S.phaseLabels[index] || ("phase " + (index + 1))).toLowerCase();
      }
      chip.addEventListener("click", function () {
        if (chip.disabled) { return; }
        if (S.selectedPhaseById[row.id] === index) { return; }
        S.selectedPhaseById[row.id] = index;
        // Switching chips is a view change: it must not rewrite a token.
        renderRows(true);
      });
      strip.appendChild(chip);
      chipValues.push(readout);
    });

    if (row.schedule_shared && values.length > 1) {
      var sharedNote = document.createElement("span");
      sharedNote.className = "lb-chip lb-chip-static";
      sharedNote.textContent = "≡ Shared schedule";
      sharedNote.title = S.phaseSteps.length > 1
        ? "One comma schedule with no ';' runs in both stages: stretched over each stage's steps"
        : "One comma schedule spans the whole run, so every phase uses it";
      strip.appendChild(sharedNote);
    } else if (values.length > 1 && !scheduling && !row.pinned_phase) {
      // Linking acts on one strength, which a phase run per step does not
      // have, so it is not offered there.
      var linked = !!S.linked[row.id];
      var link = document.createElement("button");
      link.type = "button";
      link.className = "lb-chip" + (linked ? " lb-on" : "");
      link.textContent = linked ? "⚭ Linked" : "⚮ Independent";
      link.title = linked
        ? "One value for every phase - schedules stay separate"
        : "Each phase keeps its own value";
      link.setAttribute("aria-pressed", linked ? "true" : "false");
      link.addEventListener("click", function () {
        S.linked[row.id] = !S.linked[row.id];
        renderRows(true);
      });
      strip.appendChild(link);
    }

    return {
      node: strip,
      paint: function (next) {
        (next.phase_values || []).forEach(function (value, index) {
          var shown = chipReadout(next, index);
          if (!chipValues[index] || shown.scheduled) { return; }
          chipValues[index].textContent = shown.text;
        });
      }
    };
  }

  /* ------------------------------------------------- strength controls */

  /* [-] slider [number] [+], with three deliberately different semantics:
   *   slider  - coarse, 0..1 on a 0.05 grid,
   *   +/-     - exact, 0.01 a tap, not confined to the slider's window,
   *   number  - exact direct entry, never quantised.
   * A value the slider cannot show is not rewritten: the thumb clamps and the
   * number keeps the truth until the slider is actually moved. */
  function buildWeightLine(options) {
    var line = document.createElement("div");
    line.className = "lb-weight";
    var accepted = Number(options.value);
    if (!isFinite(accepted)) { accepted = 1; }

    var down = stepButton("−", "Decrease by " + fmt(S.nudgeStep), "lb-down");
    var range = document.createElement("input");
    range.type = "range";
    range.min = String(S.sliderMin);
    range.max = String(S.sliderMax);
    range.step = String(S.sliderStep);
    range.setAttribute("aria-label", options.label || "Strength");

    var number = document.createElement("input");
    number.type = "number";
    number.step = String(S.nudgeStep);
    number.min = String(S.valueMin);
    number.max = String(S.valueMax);
    number.className = "lb-number";
    number.setAttribute("aria-label", (options.label || "Strength") + " value");

    var up = stepButton("+", "Increase by " + fmt(S.nudgeStep), "lb-up");

    var mixed = false;
    function paint(value) {
      var next = Number(value);
      if (!isFinite(next)) { return; }
      accepted = next;
      mixed = false;
      number.placeholder = "";
      if (document.activeElement !== number) { number.value = fmt(next); }
      syncSliderState(range, next);
    }

    /* Several values at once, not all the same: the field says so rather than
       show one of them as if it were all of them. */
    function showMixed(first) {
      paint(first);
      mixed = true;
      number.placeholder = "mixed";
      if (document.activeElement !== number) { number.value = ""; }
    }

    function apply(value) {
      paint(value);
      if (options.commit) { options.commit(value); }
    }

    function nudgeBy(delta) {
      // Several values move each from its own.
      if (options.nudge) {
        options.nudge(delta);
        return;
      }
      var next = round4(accepted + delta);
      if (next < S.valueMin || next > S.valueMax) { return; }
      apply(next);
      if (options.settle) { options.settle(); }
    }

    down.addEventListener("click", function () { nudgeBy(-S.nudgeStep); });
    up.addEventListener("click", function () { nudgeBy(S.nudgeStep); });

    range.addEventListener("pointerdown", function () { S.dragging = true; });
    range.addEventListener("input", function () { apply(Number(range.value)); });
    var settle = function () {
      S.dragging = false;
      if (options.settle) { options.settle(); }
    };
    range.addEventListener("change", settle);
    range.addEventListener("pointerup", settle);
    range.addEventListener("pointercancel", settle);

    // Typing is not committed until the field settles: partial input like "-"
    // or "1.5e" would otherwise be pushed to WanGP mid-keystroke.
    number.addEventListener("input", function () { syncSliderState(range, number.value); });
    var applyTyped = function () {
      // Nothing typed over "mixed" leaves every value as it is.
      if (mixed && number.value.trim() === "") { return; }
      var value = Number(number.value);
      if (number.value.trim() === "" || !isFinite(value) ||
          value < S.valueMin || value > S.valueMax) {
        number.value = fmt(accepted);
        syncSliderState(range, accepted);
        setStatus("Strength must be between " + fmt(S.valueMin) + " and " + fmt(S.valueMax) + ".", true);
        return;
      }
      apply(round4(value));
      if (options.settle) { options.settle(); }
    };
    number.addEventListener("change", applyTyped);
    number.addEventListener("blur", applyTyped);
    number.addEventListener("keydown", function (event) {
      if (event.key === "Enter") { event.preventDefault(); applyTyped(); }
    });

    if (options.disabled) {
      [down, range, number, up].forEach(function (control) { control.disabled = true; });
    }

    line.appendChild(down);
    line.appendChild(range);
    line.appendChild(number);
    line.appendChild(up);
    paint(accepted);
    return { node: line, paint: paint, mixed: showMixed, number: number, range: range };
  }

  function stepButton(glyph, title, extra) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "lb-btn lb-step" + (extra ? " " + extra : "");
    button.textContent = glyph;
    button.title = title;
    button.setAttribute("aria-label", title);
    return button;
  }

  function round4(value) {
    return Math.round(Number(value) * 10000) / 10000;
  }

  function clampToSlider(value) {
    var number = Number(value);
    if (!isFinite(number)) { return S.sliderMin; }
    return Math.min(S.sliderMax, Math.max(S.sliderMin, number));
  }

  /* The slider covers 0..1 on a coarse grid. A value outside it, or between
     grid stops, is still valid: the thumb goes to the nearest place it can and
     says so, and the number field keeps the exact value. */
  function syncSliderState(range, rawValue) {
    var value = Number(rawValue);
    if (!isFinite(value)) { return; }
    var outside = value < S.sliderMin || value > S.sliderMax;
    range.value = String(clampToSlider(value));
    var offGrid = Math.abs(Number(range.value) - value) > 1e-9;
    range.classList.toggle("lb-out-of-range", outside);
    range.title = outside
      ? "Exact value " + fmt(value) + " is outside the slider range; the number field holds it"
      : offGrid
        ? "Exact value " + fmt(value) + "; the slider moves in steps of " + fmt(S.sliderStep)
        : "";
  }

  /* Record an edit locally and schedule the native write. The row is never
     rebuilt from here, so a drag keeps its pointer capture. */
  function commitBase(row, phase, value) {
    var linked = !!S.linked[row.id] && !row.schedule_shared;
    if (linked) {
      var chips = '.lb-row[data-id="' + cssEscape(row.id) + '"] .lb-phase-strip .lb-chip strong';
      editorRoots().forEach(function (root) {
        root.querySelectorAll(chips).forEach(function (readout) { readout.textContent = fmt(value); });
      });
    }
    S.localValues[baseKey(row.id, phase)] = Number(value);
    if (linked) {
      (row.phase_values || []).forEach(function (ignored, index) {
        S.localValues[baseKey(row.id, index)] = Number(value);
      });
    }
    S.pendingValues[row.id + "#" + (linked ? "all" : phase)] = {
      type: "set_strength", id: row.id, phase: phase, value: Number(value), linked: linked
    };
    scheduleSync();
  }

  /* ----------------------------------------------- strength and steps */

  /* Where a shrunk group's LoRAs are: one file, or one per phase. */
  function shrunkWhere(row) {
    var phases = row.phase_tracks || [];
    if (phases.length > 1) { return " in a file per phase"; }
    return phases.length ? " in one file, phase " + phases[0].pinned_phase + " only" : " in one file";
  }

  /* A LoRA's strengths: one set, or -- with separate picture and sound
     strengths -- the picture's and the sound's, each an entry of its own;
     a shrunk group baked a file per phase has a file per phase. */
  function tracksOf(row) {
    if (row.phase_tracks && row.phase_tracks.length) { return row.phase_tracks; }
    return row.sound_track ? [row, row.sound_track] : [row];
  }

  /* A row, or the sound side of one with separate strengths: each is an
     entry with strengths of its own. */
  function rowById(id) {
    var found = null;
    S.rows.forEach(function (row) {
      if (row.double) { return; }
      tracksOf(row).forEach(function (track) { if (track.id === id) { found = track; } });
    });
    return found;
  }

  /* Which schedule a phase edits: its own, or the one a shared schedule
     gives every phase. */
  function stepsIndex(row, phase) { return row.schedule_shared ? 0 : phase; }
  function stepsKey(row, phase) { return row.id + "#" + stepsIndex(row, phase); }
  function stepKeyFor(id, index, step) { return id + "#" + index + "@" + step; }

  function pickedSteps(row, phase, slots) {
    return (S.pickedSteps[stepsKey(row, phase)] || []).filter(function (step) {
      return step >= 1 && step <= slots;
    });
  }

  function stepValue(row, phase, schedule, step) {
    var pending = S.localValues[stepKeyFor(row.id, stepsIndex(row, phase), step)];
    if (pending !== undefined) { return pending; }
    var values = (schedule && schedule.values) || [];
    var value = values[step - 1];
    return value === undefined ? 0 : Number(value);
  }

  function editorHeading(label) {
    var node = document.createElement("div");
    node.className = "lb-ed-title";
    node.setAttribute("role", "heading");
    node.setAttribute("aria-level", "3");
    node.textContent = label;
    return node;
  }

  /* Phase buttons, then One strength or Per step -- a phase is one or the
     other -- then that one's controls; returns what repaints them. */
  function buildStrengths(main, row, label, withClip) {
    var painters = [];
    if (row.multiplier_kind === "advanced") {
      main.appendChild(buildPreserved(row));
      if (withClip) { appendClip(main, row, label, painters); }
      return painters;
    }
    if (!rowEditable(row)) {
      // A schedule this guidance mode cannot show: kept as it is, read-only.
      main.appendChild(buildKeptSchedule(row));
      if (withClip) { appendClip(main, row, label, painters); }
      return painters;
    }
    var phase = phaseOf(row);
    var schedule = scheduleOf(row, phase);
    var perStep = !!(schedule && schedule.active);
    var box = document.createElement("div");
    box.className = "lb-strength";

    // Which phase, and how it runs: one line where there is room for it.
    var head = document.createElement("div");
    head.className = "lb-strength-head";
    if ((row.phase_values || []).length > 1) {
      var strip = buildPhaseStrip(row, phase, perStep);
      head.appendChild(strip.node);
      painters.push(strip.paint);
    }
    var kind = S.schedulingEnabled ? kindSwitch(row, phase, schedule, perStep) : null;
    if (kind) { head.appendChild(kind.seg); }
    if (head.firstChild) { box.appendChild(head); }
    if (kind) { box.appendChild(kind.note); }

    if (perStep) {
      var steps = buildSteps(row, phase, schedule, label);
      box.appendChild(steps.node);
      if (steps.paint) { painters.push(steps.paint); }
    } else {
      var range = rangeNote();
      var weight = buildWeightLine({
        value: currentValue(row, phase, schedule),
        label: (label + " " + (S.phaseLabels[phase] || "strength")).trim(),
        commit: function (value) {
          commitBase(row, phase, value);
          range.paint([value]);
        },
        settle: flushSync
      });
      weight.node.classList.add("lb-weight-main");
      box.appendChild(weight.node);
      range.paint([currentValue(row, phase, schedule)]);
      box.appendChild(range.node);
      painters.push(function (next) {
        var nextPhase = phaseOf(next);
        var value = currentValue(next, nextPhase, scheduleOf(next, nextPhase));
        weight.paint(value);
        range.paint([value]);
      });
      // Stage 2 can run per step from where stage 1 ends, in one go.
      var fill = fillButton(row, phase);
      if (fill) { box.appendChild(fill); }
    }
    if (withClip) { appendClip(box, row, label, painters); }
    main.appendChild(box);
    return painters;
  }

  /* --------------------------------------- copying and pasting a schedule */

  /* One LoRA's strength and schedule -- its multiplier as WanGP holds it,
     every phase and step -- copied to paste onto others. It lasts the visit
     (and this browser's next ones), and goes on the system clipboard too
     where the browser allows, to paste into notes or WanGP's own box. */
  var CLIP_KEY = "lb-schedule-clip";

  function clipboard() {
    if (S.clip === undefined) {
      S.clip = null;
      try {
        var saved = JSON.parse(window.localStorage.getItem(CLIP_KEY) || "null");
        if (saved && typeof saved.token === "string" && saved.token) {
          S.clip = { token: saved.token, from: text(saved.from) };
        }
      } catch (error) { /* nothing saved, or storage is off */ }
    }
    return S.clip;
  }

  function shortToken(token) {
    var value = text(token);
    return value.length > 22 ? value.slice(0, 21) + "…" : value;
  }

  function copySchedule(track, name) {
    var token = text(track.multiplier_raw).trim();
    if (!token) { return; }
    S.clip = { token: token, from: name };
    try { window.localStorage.setItem(CLIP_KEY, JSON.stringify(S.clip)); } catch (error) { /* this visit only */ }
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(token).catch(function () {});
      }
    } catch (error) { /* not offered on this page */ }
    setStatus("Copied " + name + "'s strength and schedule, x" + token +
      ". Paste it on another LoRA, or on several from Select.");
    paintClips();
    paintBulk();
  }

  function pasteSchedule(ids) {
    var clip = clipboard();
    if (!clip || !ids.length) { return; }
    send({ type: "paste_schedule", ids: ids, token: clip.token, from: clip.from });
  }

  function appendClip(holder, track, name, painters, compact) {
    var line = document.createElement(compact ? "span" : "div");
    line.className = compact ? "lb-clip lb-clip-compact" : "lb-clip";
    if (!compact) { line.appendChild(span("lb-clip-label", "Strength and schedule")); }
    var copy = makeButton(compact ? "" : "Copy", "lb-btn lb-clip-copy" + (compact ? " lb-icon" : ""), function (event) {
      event.stopPropagation();
      copySchedule(track, name);
    }, "Copy " + name + "'s strength and schedule, every phase and step, to paste on other LoRAs");
    copy.insertBefore(icon("copy"), copy.firstChild);
    copy.setAttribute("aria-label", "Copy " + name + "'s strength and schedule");
    var paste = makeButton(compact ? "" : "Paste", "lb-btn lb-clip-paste" + (compact ? " lb-icon" : ""), function (event) {
      event.stopPropagation();
      pasteSchedule([paste.dataset.clipFor]);
    });
    paste.insertBefore(icon("paste"), paste.firstChild);
    paste.setAttribute("aria-label", "Paste the copied strength and schedule onto " + name);
    paste.dataset.clipFor = track.id;
    paste.dataset.clipToken = text(track.multiplier_raw);
    if (track.system_managed) {
      paste.disabled = true;
      paste.title = "WanGP manages this LoRA";
      paste.dataset.clipLocked = "1";
    } else {
      paintClipPaste(paste);
    }
    line.appendChild(copy);
    line.appendChild(paste);
    holder.appendChild(line);
    // Copy takes what the LoRA has now, edits and all.
    painters.push(function (next) {
      track = next;
      paste.dataset.clipFor = next.id;
      paste.dataset.clipToken = text(next.multiplier_raw);
      paintClipPaste(paste);
    });
  }

  function paintClipPaste(button) {
    if (button.dataset.clipLocked) { return; }
    var clip = clipboard();
    var same = !!clip && clip.token === button.dataset.clipToken;
    button.disabled = !clip || same;
    button.title = !clip ? "Copy a LoRA's strength and schedule first"
      : same ? "It already has x" + clip.token
      : "Paste x" + clip.token + (clip.from ? " from " + clip.from : "");
  }

  function paintClips() {
    document.querySelectorAll("." + NS + " .lb-clip-paste").forEach(paintClipPaste);
  }

  /* One strength or Per step. Per step starts with every step at the
     phase's strength, which changes nothing WanGP applies; One strength puts
     the per-step values aside, and Per step brings them back. */
  function kindSwitch(row, phase, schedule, perStep) {
    var seg = document.createElement("div");
    seg.className = "lb-seg lb-kind-seg";
    seg.setAttribute("role", "radiogroup");
    seg.setAttribute("aria-label", (S.phaseLabels[phase] || "Strength") + ": one strength or per step");
    // A list WanGP was given that does not fit the run stays as it is until
    // it is fitted; nothing here may quietly drop it.
    var locked = perStep && !schedule.editable;
    [[false, "One strength"], [true, "Per step"]].forEach(function (option) {
      var button = document.createElement("button");
      button.type = "button";
      button.setAttribute("role", "radio");
      button.className = option[0] ? "lb-kind-steps" : "lb-kind-flat";
      button.setAttribute("aria-checked", option[0] === perStep ? "true" : "false");
      if (option[0]) {
        var wave = span("lb-kind-wave", "∿");
        wave.setAttribute("aria-hidden", "true");
        button.appendChild(wave);
      }
      button.appendChild(document.createTextNode(option[1]));
      button.disabled = locked;
      button.addEventListener("click", function () {
        if (option[0] === perStep) { return; }
        send({ type: "schedule_set_kind", id: row.id, phase: phase, per_step: option[0] });
      });
      seg.appendChild(button);
    });
    var slots = schedule ? schedule.slots : (S.phaseSteps[phase] || S.steps || 0);
    var kept = (row.parked || [])[stepsIndex(row, phase)];
    var note = span("lb-kind-note", perStep
      ? (slots ? "Each of the " + plural(slots, "step", "steps") + " runs at a value of its own. "
        : "Each step runs at a value of its own. ") +
        "One strength goes back to " + fmt(schedule.base).replace("-", "−") + "."
      : kept ? "One value for every step. Per step brings back the values it had."
        : "One value for every step.");
    seg.title = note.textContent;
    return { seg: seg, note: note };
  }

  /* Values outside the slider's 0..1 are as good as any: the number field
     holds them, and they are what WanGP is given. */
  function rangeNote() {
    var node = span("lb-range-note");
    node.hidden = true;
    return {
      node: node,
      paint: function (values) {
        var outside = values.filter(function (value) {
          return Number(value) < S.sliderMin || Number(value) > S.sliderMax;
        });
        node.hidden = !outside.length;
        node.textContent = outside.length
          ? fmt(outside[0]).replace("-", "−") + " is outside the slider's " + fmt(S.sliderMin) +
            "–" + fmt(S.sliderMax) + ": the number is what applies."
          : "";
      }
    };
  }

  /* Stage 2 of a staged model, at one strength while stage 1 runs per step:
     carry stage 1 on into it. Disabled, it says why there is nothing to carry. */
  function fillButton(row, phase) {
    var info = row.stage_2_fill;
    if (phase !== 1 || !info || !S.schedulingEnabled) { return null; }
    var fill = makeButton("Fill from stage 1", "lb-btn lb-fill-stage-2", function () {
      send({ type: "schedule_fill_stage_2", id: row.id });
    }, info.note);
    fill.disabled = !!info.empty;
    return fill;
  }

  /* Per step: a bar per step on a 0..1 scale -- a value past either end says
     so -- tapped or dragged across to select, and set with the same slider,
     number field and -/+ as one strength. */
  function buildSteps(row, phase, schedule, label) {
    var box = document.createElement("div");
    box.className = "lb-steps";
    if (!schedule.editable) {
      var locked = document.createElement("div");
      locked.className = "lb-preserved-note";
      locked.textContent = schedule.reason ||
        "This schedule is preserved exactly as imported and is read-only.";
      box.appendChild(locked);
      var fit = fitButton(row, phase, schedule);
      if (fit) { box.appendChild(fit); }
      return { node: box, paint: null };
    }
    var slots = Math.max(1, schedule.slots);
    // One step at a time.
    var picked = pickedSteps(row, phase, slots).slice(0, 1);
    var dragging = barPrefs().mode === "drag";
    var strip = document.createElement("div");
    strip.className = "lb-bars" + (slots > 12 ? " lb-bars-dense" : "") + (dragging ? " lb-bars-drag" : "");
    strip.dataset.key = stepsKey(row, phase);
    strip.setAttribute("role", "group");
    strip.setAttribute("aria-label", label + ": " + plural(slots, "step", "steps") +
      (dragging ? ". Drag a step up or down to set it" : ". Tap a step to select it") +
      ". Left and Right select the step beside, Up and Down set it");
    for (var step = 1; step <= slots; step += 1) {
      strip.appendChild(buildBar(step, stepValue(row, phase, schedule, step), picked.indexOf(step) >= 0, slots));
    }
    wireBars(strip, row, phase, function (value) {
      // The dragged step is the selected one: its field follows it.
      weight.paint(value);
      range.paint([value]);
    });
    box.appendChild(strip);
    var kept = keptPastEnd(schedule);
    if (kept) { box.appendChild(kept); }

    var pick = document.createElement("div");
    pick.className = "lb-steps-pick";
    pick.appendChild(span("lb-steps-picked", picked.length ? "Step " + picked[0] + " selected."
      : dragging ? "Drag a step up or down to set it." : "Tap a step to select it."));
    pick.appendChild(barModeSwitch());
    if (dragging) { pick.appendChild(pullControl()); }
    box.appendChild(pick);

    var valuesOf = function (next, nextSchedule) {
      return picked.map(function (each) { return stepValue(next, phase, nextSchedule, each); });
    };
    var current = valuesOf(row, schedule);
    var range = rangeNote();
    var weight = buildWeightLine({
      value: current.length ? current[0] : 0,
      label: label + (picked.length ? " step " + picked[0] : " selected step"),
      commit: function (value) {
        commitSteps(row, phase, picked, value);
        range.paint([value]);
      },
      nudge: function (delta) { nudgeSteps(row, phase, picked, delta); },
      settle: flushSync,
      disabled: !picked.length
    });
    weight.node.classList.add("lb-weight-steps");
    var paintWeight = function (values) {
      if (!values.length) { return; }
      if (values.every(function (value) { return value === values[0]; })) {
        weight.paint(values[0]);
      } else {
        weight.mixed(values[0]);
      }
    };
    paintWeight(current);
    if (!picked.length) {
      // Nothing selected is nothing to show, not a 0.
      weight.number.value = "";
      weight.number.placeholder = "–";
    }
    box.appendChild(weight.node);
    range.paint(current);
    box.appendChild(range.node);

    return {
      node: box,
      paint: function (next) {
        if (phaseOf(next) !== phase) { return; }
        var nextSchedule = scheduleOf(next, phase);
        if (!nextSchedule || !nextSchedule.active) { return; }
        strip.querySelectorAll(".lb-bar").forEach(function (bar) {
          paintBar(bar, stepValue(next, phase, nextSchedule, Number(bar.dataset.step)));
        });
        var now = valuesOf(next, nextSchedule);
        paintWeight(now);
        range.paint(now);
      }
    };
  }

  function buildBar(step, value, on, slots) {
    var bar = document.createElement("button");
    bar.type = "button";
    bar.className = "lb-bar" + (on ? " lb-bar-on" : "") +
      // A long run labels every fifth step, and its ends.
      (slots > 12 && step !== 1 && step % 5 !== 0 && step !== slots ? " lb-bar-quiet" : "");
    bar.dataset.step = String(step);
    bar.setAttribute("aria-pressed", on ? "true" : "false");
    bar.appendChild(span("lb-bar-value"));
    var up = span("lb-bar-up");
    up.appendChild(document.createElement("i"));
    bar.appendChild(up);
    bar.appendChild(span("lb-bar-zero"));
    var down = span("lb-bar-down");
    down.appendChild(document.createElement("i"));
    bar.appendChild(down);
    bar.appendChild(span("lb-bar-n", String(step)));
    paintBar(bar, value);
    return bar;
  }

  /* 0..1 fills the bar; past 1 it tops out with a cap, below 0 it hangs
     under the zero line, capped past -1. The number is printed above it. */
  function paintBar(bar, value) {
    var number = Number(value);
    if (!isFinite(number)) { number = 0; }
    var text = fmt(number);
    bar.querySelector(".lb-bar-value").textContent = text.replace("-", "−");
    bar.querySelector(".lb-bar-up i").style.height = (Math.max(0, Math.min(1, number)) * 100) + "%";
    bar.querySelector(".lb-bar-down i").style.height = (Math.max(0, Math.min(1, -number)) * 100) + "%";
    bar.classList.toggle("lb-bar-over", number > 1);
    bar.classList.toggle("lb-bar-under", number < -1);
    bar.classList.toggle("lb-bar-odd", number < 0 || number > 1);
    bar.dataset.value = text;
    bar.setAttribute("aria-label", "Step " + bar.dataset.step + ", " + text);
  }

  /* How the bars answer a pointer, in every editor: in Tap a tap selects a
     step and the page scrolls over the bars as anywhere else; in Drag a bar
     dragged up or down is set as it goes, and the other steps follow it by
     the pull -- 0 none of them, 1 every one by as much, and in between the
     nearer a step, the more. Kept in this browser for its next visits. */
  var BARS_KEY = "lb-bar-drag";

  function barPrefs() {
    if (!S.barPrefs) {
      S.barPrefs = { mode: "tap", pull: 0.5 };
      try {
        var saved = JSON.parse(window.localStorage.getItem(BARS_KEY) || "null");
        if (saved && (saved.mode === "tap" || saved.mode === "drag")) { S.barPrefs.mode = saved.mode; }
        if (saved && saved.pull !== undefined && isFinite(Number(saved.pull))) {
          S.barPrefs.pull = Math.max(0, Math.min(1, Number(saved.pull)));
        }
      } catch (error) { /* nothing saved, or storage is off */ }
    }
    return S.barPrefs;
  }

  function saveBarPrefs() {
    try { window.localStorage.setItem(BARS_KEY, JSON.stringify(S.barPrefs)); } catch (error) { /* this visit only */ }
  }

  function barModeSwitch() {
    var prefs = barPrefs();
    var seg = document.createElement("div");
    seg.className = "lb-seg lb-seg-sm lb-bar-mode";
    seg.setAttribute("role", "radiogroup");
    seg.setAttribute("aria-label", "The bars: tap to select a step, or drag to set it");
    [["tap", "Tap", "Tap a step to select it, then set it below. The page scrolls over the bars as usual."],
     ["drag", "Drag", "Drag a step up or down to set it; the other steps follow it by Others follow."]
    ].forEach(function (option) {
      var button = document.createElement("button");
      button.type = "button";
      button.setAttribute("role", "radio");
      button.className = "lb-bar-mode-" + option[0];
      button.setAttribute("aria-checked", prefs.mode === option[0] ? "true" : "false");
      button.textContent = option[1];
      button.title = option[2];
      button.addEventListener("click", function () {
        if (prefs.mode === option[0]) { return; }
        prefs.mode = option[0];
        saveBarPrefs();
        renderRows(true);
      });
      seg.appendChild(button);
    });
    return seg;
  }

  /* How much the other steps follow a dragged one, 0-100%. */
  function pullControl() {
    var prefs = barPrefs();
    var box = document.createElement("label");
    box.className = "lb-pull";
    box.title = "How much the other steps move with the one you drag. 0%: only that step. " +
      "100%: every step, by as much. In between, the nearer a step, the more it follows: " +
      "at 50% the next one moves half as far, the one after a quarter, and so on.";
    box.appendChild(span("lb-pull-label", "Others follow"));
    var input = document.createElement("input");
    input.type = "range";
    input.min = "0";
    input.max = "100";
    input.step = "5";
    input.value = String(Math.round(prefs.pull * 100));
    input.setAttribute("aria-label", "How much the other steps follow a dragged one, in percent");
    box.appendChild(input);
    box.appendChild(span("lb-pull-value", input.value + "%"));
    input.addEventListener("input", function () {
      prefs.pull = Number(input.value) / 100;
      saveBarPrefs();
      // Every editor on the page says the same.
      document.querySelectorAll("." + NS + " .lb-pull").forEach(function (other) {
        other.querySelector("input").value = input.value;
        other.querySelector(".lb-pull-value").textContent = input.value + "%";
      });
    });
    return box;
  }

  /* Every step's value once step `at` (1-based) has moved by `delta` from
     `start`, the one `d` steps away by delta * pull^d. A step that moves goes
     on the 0.01 grid, and never further past the slider's 0..1 than it was. */
  function pulledValues(start, at, delta, pull) {
    var grid = function (value) { return Math.round(value * 100) / 100; };
    return start.map(function (value, index) {
      var distance = Math.abs(index + 1 - at);
      var next = grid(value + delta * (distance ? Math.pow(pull, distance) : 1));
      if (next === grid(value)) { return value; }
      return Math.min(Math.max(S.sliderMax, value), Math.max(Math.min(S.sliderMin, value), next));
    });
  }

  /* A tap selects that step and no other. In Drag, a bar dragged up or down
     is set as it goes, the others following, and is the one selected after.
     A tap without a drag changes nothing but the selection. The keyboard:
     Left and Right select the step beside, Up and Down move the selected one
     by 0.01 (Shift: 0.1) -- the others following as in a drag, in Drag. */
  function wireBars(strip, row, phase, live) {
    var select = function (step) {
      strip.querySelectorAll(".lb-bar").forEach(function (bar) {
        var on = Number(bar.dataset.step) === step;
        bar.classList.toggle("lb-bar-on", on);
        bar.setAttribute("aria-pressed", on ? "true" : "false");
      });
      // Said at once, not when the editor is next rebuilt.
      var said = strip.parentNode && strip.parentNode.querySelector(".lb-steps-picked");
      if (said) { said.textContent = "Step " + step + " selected."; }
    };
    var refocus = function (step) {
      // The rebuilt bar takes the focus back, so the keyboard can go on.
      editorRoots().some(function (root) {
        var again = root.querySelector('.lb-bars[data-key="' + cssEscape(stepsKey(row, phase)) +
          '"] .lb-bar[data-step="' + step + '"]');
        if (again) { again.focus(); }
        return !!again;
      });
    };
    var current = function () {
      var now = rowById(row.id) || row;
      var schedule = scheduleOf(now, phase);
      var values = [];
      strip.querySelectorAll(".lb-bar").forEach(function (bar) {
        values.push(stepValue(now, phase, schedule, Number(bar.dataset.step)));
      });
      return { row: now, values: values };
    };
    // Move step `at` by `delta` from `base`, the others by the pull, and send
    // every step this gesture has moved -- one that comes back to where it
    // started included, as WanGP may have had it elsewhere meanwhile.
    var move = function (base, at, delta, pull, touched) {
      var next = pulledValues(base.values, at, delta, pull);
      var changed = {};
      next.forEach(function (value, index) {
        if (value !== base.values[index] || touched[index + 1]) {
          touched[index + 1] = true;
          changed[index + 1] = value;
        }
      });
      commitStepValues(base.row, phase, changed);
      live(next[at - 1]);
    };

    strip.addEventListener("pointerdown", function (event) {
      if (barPrefs().mode !== "drag" || event.button > 0) { return; }
      var bar = event.target.closest(".lb-bar");
      if (!bar || !strip.contains(bar)) { return; }
      event.preventDefault();
      var at = Number(bar.dataset.step);
      select(at);
      var base = current();
      var pull = barPrefs().pull;
      // A bar's height above its zero line is a strength of 1.
      var unit = bar.querySelector(".lb-bar-up").getBoundingClientRect().height || 96;
      var startY = event.clientY;
      var anchor = null;
      var touched = {};
      S.dragging = true;
      try { strip.setPointerCapture(event.pointerId); } catch (error) { /* not every pointer can be */ }
      var onMove = function (moved) {
        if (anchor === null) {
          // A tap that wobbles is still a tap.
          if (Math.abs(moved.clientY - startY) < 4) { return; }
          anchor = moved.clientY;
        }
        move(base, at, (anchor - moved.clientY) / unit, pull, touched);
      };
      var finish = function () {
        strip.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", finish);
        window.removeEventListener("pointercancel", finish);
        S.dragging = false;
        flushSync();
        setPicked(row, phase, [at]);
      };
      strip.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", finish);
      window.addEventListener("pointercancel", finish);
    });

    strip.addEventListener("click", function (event) {
      var bar = event.target.closest(".lb-bar");
      if (!bar || !strip.contains(bar)) { return; }
      // In Drag a pointer has done it already; a key press has not.
      if (barPrefs().mode === "drag" && event.detail !== 0) { return; }
      var step = Number(bar.dataset.step);
      if (pickedSteps(row, phase, Infinity)[0] === step &&
          pickedSteps(row, phase, Infinity).length === 1) { return; }
      select(step);
      setPicked(row, phase, [step]);
      if (event.detail === 0) { refocus(step); }
    });

    strip.addEventListener("keydown", function (event) {
      var bar = event.target.closest(".lb-bar");
      if (!bar || !strip.contains(bar) || event.altKey || event.ctrlKey || event.metaKey) { return; }
      var step = Number(bar.dataset.step);
      var count = strip.querySelectorAll(".lb-bar").length;
      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        var beside = Math.max(1, Math.min(count, step + (event.key === "ArrowLeft" ? -1 : 1)));
        setPicked(row, phase, [beside]);
        refocus(beside);
      } else if (event.key === "ArrowUp" || event.key === "ArrowDown") {
        event.preventDefault();
        var size = (event.shiftKey ? 0.1 : S.nudgeStep) * (event.key === "ArrowUp" ? 1 : -1);
        move(current(), step, size, barPrefs().mode === "drag" ? barPrefs().pull : 0, {});
        flushSync();
        setPicked(row, phase, [step]);
        refocus(step);
      }
    });
  }

  function setPicked(row, phase, steps) {
    S.pickedSteps[stepsKey(row, phase)] = steps.slice().sort(function (a, b) { return a - b; });
    renderRows(true);
  }

  /* Set the selected steps at once, painting them before WanGP answers. The
     latest change is sent last, so it is the one that stays. */
  function commitSteps(row, phase, steps, value) {
    if (!steps.length) { return; }
    var index = stepsIndex(row, phase);
    var number = Number(value);
    steps.forEach(function (step) { S.localValues[stepKeyFor(row.id, index, step)] = number; });
    paintStepsNow(row, phase, steps, number);
    var key = "steps#" + row.id + "#" + index + "#" + steps.join(",");
    delete S.pendingValues[key];
    S.pendingValues[key] = {
      type: "schedule_set_steps", id: row.id, phase: phase, steps: steps.slice(), value: number
    };
    scheduleSync();
  }

  /* -/+ moves each selected step from its own value, as WanGP has it now. */
  function nudgeSteps(row, phase, steps, delta) {
    var current = rowById(row.id) || row;
    var schedule = scheduleOf(current, phase);
    steps.forEach(function (step) {
      var next = round4(stepValue(current, phase, schedule, step) + delta);
      if (next < S.valueMin || next > S.valueMax) { return; }
      commitSteps(current, phase, [step], next);
    });
    flushSync();
  }

  function paintStepsNow(row, phase, steps, value) {
    var selector = '.lb-bars[data-key="' + cssEscape(stepsKey(row, phase)) + '"] .lb-bar';
    editorRoots().forEach(function (root) {
      root.querySelectorAll(selector).forEach(function (bar) {
        if (steps.indexOf(Number(bar.dataset.step)) >= 0) { paintBar(bar, value); }
      });
    });
  }

  /* Several steps, each a value of its own, in one write. What a drag has
     made of the steps so far is merged into anything still waiting to go, so
     a second drag before the first is sent loses nothing of it. */
  function commitStepValues(row, phase, values) {
    var steps = Object.keys(values);
    if (!steps.length) { return; }
    var index = stepsIndex(row, phase);
    var key = "values#" + row.id + "#" + index;
    var merged = {};
    ((S.pendingValues[key] || {}).values || []).forEach(function (pair) { merged[pair[0]] = pair[1]; });
    var selector = '.lb-bars[data-key="' + cssEscape(stepsKey(row, phase)) + '"] .lb-bar[data-step="';
    steps.forEach(function (step) {
      var number = Number(values[step]);
      merged[step] = number;
      S.localValues[stepKeyFor(row.id, index, step)] = number;
      editorRoots().forEach(function (root) {
        root.querySelectorAll(selector + step + '"]').forEach(function (bar) { paintBar(bar, number); });
      });
    });
    delete S.pendingValues[key];
    S.pendingValues[key] = {
      type: "schedule_set_values", id: row.id, phase: phase,
      values: Object.keys(merged).map(function (step) { return [Number(step), merged[step]]; })
    };
    scheduleSync();
  }

  /* A list too long for its steps is offered one way back to editable: one
     value per step of the run, which is what every editable phase is. */
  function fitButton(row, phase, schedule) {
    var steps = schedule.stage_steps || S.steps;
    if (!schedule.normalization_required || !steps) { return null; }
    return makeButton("Fit to " + steps + " steps", "lb-btn", function () {
      setStatus("Fitting this schedule to " + steps + " steps...");
      send({ type: "schedule_normalize", id: row.id, phase: phase, slots: steps });
    }, "Resample it to one value per step - this rewrites the multiplier");
  }

  /* A lower step count hides the end of a schedule rather than deleting it,
     so the steps say when something is waiting past the last of them. */
  function keptPastEnd(schedule) {
    var last = Number(schedule.drawn_past_end) || 0;
    if (last <= schedule.slots) { return null; }
    var more = last - schedule.slots;
    var label = document.createElement("div");
    label.className = "lb-kept";
    label.textContent = "+" + more + (more === 1 ? " step" : " steps") + " kept past the end of the run";
    label.title = "Steps " + (schedule.slots + 1) + "-" + last + " are past the end of this "
      + schedule.slots + "-step run. They are kept, not deleted: raise the step count "
      + "and they come back as they were.";
    return label;
  }

  /* Where editors are: the rows, and the full-screen sheet. */
  function editorRoots() {
    var roots = [];
    if (el.rows) { roots.push(el.rows); }
    if (S.sheet) { roots.push(S.sheet); }
    return roots;
  }

  /* ------------------------------------------------- toolbar and sheet */

  function fullScreenButton(row, labelled) {
    var full = S.fullKey === rowKey(row);
    var title = full ? "Back to the panel" : "Edit this LoRA full screen";
    var button = makeButton(labelled ? (full ? "Exit full screen" : "Full screen") : "",
      "lb-btn lb-full" + (labelled ? "" : " lb-icon"), function () { toggleFull(row); }, title);
    button.insertBefore(full ? shrinkIcon() : expandIcon(), button.firstChild);
    button.setAttribute("aria-pressed", full ? "true" : "false");
    if (!labelled) { button.setAttribute("aria-label", title); }
    return button;
  }

  function expandIcon() {
    var holder = span("lb-ic lb-ic-full");
    holder.setAttribute("aria-hidden", "true");
    holder.innerHTML = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" ' +
      'stroke-linecap="round"><path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10"/></svg>';
    return holder;
  }

  function shrinkIcon() {
    var holder = span("lb-ic lb-ic-full");
    holder.setAttribute("aria-hidden", "true");
    holder.innerHTML = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" ' +
      'stroke-linecap="round"><path d="M6 2.5V6H2.5M13.5 6H10V2.5M10 13.5V10h3.5M2.5 10H6v3.5"/></svg>';
    return holder;
  }

  /* The open editor's own row of actions: full screen, Inspect (or Ungroup
     for a group), Remove. Full screen's own header has the first. */
  function buildToolbar(row, inSheet) {
    var bar = document.createElement("div");
    bar.className = "lb-toolbar-row";
    if (!inSheet) { bar.appendChild(fullScreenButton(row, true)); }
    if (row.kind === "group") {
      bar.appendChild(row.shrink ? unshrinkButton(row) : makeButton("Ungroup", "lb-btn lb-ungroup", function () {
        send({ type: "ungroup", group: row.group });
      }, "Make these separate LoRAs again; each keeps the group's strength and schedule"));
    } else {
      bar.appendChild(makeButton("Inspect", "lb-btn lb-inspect", function () { openInspect(sourceId(row)); },
        (row.has_catalogue ? "Inspect " : "Inspect / fetch info for ") + (row.civitai_name || row.name)));
    }
    bar.appendChild(makeButton("Remove", "lb-btn lb-remove", function () {
      if (row.double) {
        send({ type: "remove_double", id: row.id });
        return;
      }
      send(row.kind === "group" ? { type: "remove", id: row.id, group: row.group } : { type: "remove", id: row.id });
    }, row.double ? "Remove this double; the copy that is applied stays"
      : "Remove " + rowName(row) + (isOn(row) ? "" : " - and forget its settings")));
    return bar;
  }

  /* Done closes the editor: everything in it is applied as it changes. */
  function doneBar(row) {
    return makeButton("Done", "lb-btn lb-primary lb-done", function () {
      var key = rowKey(row);
      S.fullKey = "";
      if (S.view === "list" && S.openRow === key) {
        toggleOpenRow(key);
        return;
      }
      renderRows(true);
    }, "Close the editor - every change is already applied");
  }

  function toggleFull(row) {
    var key = rowKey(row);
    if (S.fullKey === key) {
      S.fullKey = "";
    } else {
      S.fullKey = key;
      // Back from full screen is back to this LoRA, open in the list.
      if (S.view === "list") { S.openRow = key; }
    }
    renderRows(true);
  }

  /* Full screen is a sheet over the page with the editor in it: the same
     editor, given the room. Escape, the backdrop or Exit full screen put it
     back in the panel; Done closes it. */
  function paintSheet() {
    var row = null;
    if (S.fullKey) {
      S.rows.forEach(function (each) { if (rowKey(each) === S.fullKey) { row = each; } });
    }
    if (!row) {
      S.fullKey = "";
      closeSheet();
      return;
    }
    var scroll = 0;
    var focused = null;
    var opening = !S.sheet;
    if (opening) {
      S.sheet = document.createElement("div");
      S.sheet.className = "lb-modal-overlay lb-sheet-overlay " + NS;
      S.sheet.addEventListener("click", function (event) {
        if (event.target === S.sheet) { S.fullKey = ""; renderRows(true); }
      });
      document.addEventListener("keydown", onSheetKey);
      document.body.appendChild(S.sheet);
      lockScroll(true);
    } else {
      var old = S.sheet.querySelector(".lb-sheet-body");
      scroll = old ? old.scrollTop : 0;
      focused = S.sheet.contains(document.activeElement) ? focusPath(document.activeElement) : null;
    }
    S.sheet.innerHTML = "";
    var sheet = document.createElement("div");
    sheet.className = "lb-sheet";
    sheet.setAttribute("role", "dialog");
    sheet.setAttribute("aria-modal", "true");
    sheet.setAttribute("aria-label", "Edit " + rowName(row));
    var grab = span("lb-sheet-grab");
    grab.setAttribute("aria-hidden", "true");
    sheet.appendChild(grab);

    var head = document.createElement("div");
    head.className = "lb-sheet-head";
    if (!row.system_managed) { head.appendChild(powerSwitch(row)); }
    var title = document.createElement("div");
    title.className = "lb-sheet-title";
    title.appendChild(span("lb-sheet-name", rowName(row)));
    var sub = sheetSubtitle(row);
    if (sub) { title.appendChild(span("lb-sheet-sub", sub)); }
    head.appendChild(title);
    var actions = document.createElement("div");
    actions.className = "lb-sheet-actions";
    actions.appendChild(fullScreenButton(row, true));
    actions.appendChild(doneBar(row));
    head.appendChild(actions);
    sheet.appendChild(head);

    var body = document.createElement("div");
    body.className = "lb-sheet-body";
    body.appendChild(buildRow(row, { sheet: true }));
    sheet.appendChild(body);
    S.sheet.appendChild(sheet);
    body.scrollTop = scroll;
    // Focus stays where it was across a rebuild, and starts on the way out.
    var back = focused ? focusFrom(sheet, focused) : null;
    if (back) { back.focus(); } else if (opening) { actions.querySelector(".lb-full").focus(); }
  }

  /* Where the focus was, as a selector the rebuilt sheet can answer. */
  function focusPath(node) {
    var bar = node.closest && node.closest(".lb-bar");
    if (bar) { return '.lb-bar[data-step="' + bar.dataset.step + '"]'; }
    var classes = typeof node.className === "string" ? node.className.trim().split(/\s+/).filter(Boolean) : [];
    return classes.length ? node.tagName.toLowerCase() + "." + classes.join(".") : null;
  }

  function focusFrom(sheet, path) {
    try { return sheet.querySelector(path); } catch (error) { return null; }
  }

  function sheetSubtitle(row) {
    if (row.kind === "group") {
      return plural((row.members || []).length, "LoRA", "LoRAs") +
        (row.shrink ? shrunkWhere(row) : row.separate ? ", picture and sound strengths" : ", one strength");
    }
    var streams = row.streams;
    if (!streams) { return ""; }
    var picture = streams.picture && streams.picture.tensors;
    var sound = streams.sound && streams.sound.tensors;
    var bytes = ["picture", "sound", "shared"].reduce(function (sum, side) {
      return sum + ((streams[side] && streams[side].bytes) || 0);
    }, 0);
    var what = picture && sound ? "Picture and sound" : picture ? "Picture only" : sound ? "Sound only" : "";
    return [what, bytes ? megabytes(bytes) : ""].filter(Boolean).join(" · ");
  }

  /* While a pop-up is open the page behind it stays where it is: a swipe or
     a drag on the pop-up never scrolls WanGP. Counted, so two pop-ups can
     overlap. */
  var scrollLocks = 0;
  function lockScroll(on) {
    scrollLocks = Math.max(0, scrollLocks + (on ? 1 : -1));
    var locked = scrollLocks > 0;
    document.documentElement.classList.toggle("lb-scroll-locked", locked);
    document.body.classList.toggle("lb-scroll-locked", locked);
  }

  function onSheetKey(event) {
    // Inspect or a dialog over the sheet closes first.
    if (event.key !== "Escape" || !S.sheet || S.modal || S.dialog) { return; }
    S.fullKey = "";
    renderRows(true);
  }

  function closeSheet() {
    if (!S.sheet) { return; }
    document.removeEventListener("keydown", onSheetKey);
    S.sheet.remove();
    S.sheet = null;
    lockScroll(false);
  }

  function rowName(row) {
    if (S.nameMode === "civitai" && row.civitai_name) { return row.civitai_name; }
    return row.label || row.name;
  }

  function note(label) {
    var span = document.createElement("span");
    span.className = "lb-row-note";
    span.textContent = label;
    return span;
  }

  function scheduleSync() {
    clearTimeout(S.syncTimer);
    S.syncTimer = setTimeout(flushSync, SYNC_DEBOUNCE_MS);
  }

  /* One batch at a time. A second request would be built from the native state
     the first has not written yet, so its answer would arrive later and undo the
     newer edit -- which is exactly what made fast taps spring back. Anything
     queued meanwhile is coalesced by key and sent when the answer lands. */
  function flushSync() {
    clearTimeout(S.syncTimer);
    var actions = Object.keys(S.pendingValues).map(function (key) { return S.pendingValues[key]; });
    if (!actions.length || S.inFlight) { return; }

    S.pendingValues = {};
    S.inFlight = true;
    // If an answer never comes, do not strand the queue forever.
    clearTimeout(S.inFlightTimer);
    S.inFlightTimer = setTimeout(function () {
      S.inFlight = false;
      flushSync();
    }, 5000);
    send({ type: "batch", actions: actions });
  }

  function settleSync() {
    clearTimeout(S.inFlightTimer);
    S.inFlight = false;
    if (Object.keys(S.pendingValues).length) {
      flushSync();
      return false;
    }
    return true;
  }


  /* ------------------------------------------- list view, modes, groups */

  /* A mode change or a bake renames the file a row loads, not the row: what
     the row had open or chosen comes along to its new id. */
  function carryRowState(before, after) {
    var oldIds = {};
    var sides = function (row) {
      return [[rowKey(row), row]].concat(row.sound_track ? [[rowKey(row) + "|sound", row.sound_track]] : [])
        .concat((row.phase_tracks || []).map(function (track) { return [rowKey(row) + "|" + track.track, track]; }));
    };
    before.forEach(function (row) {
      sides(row).forEach(function (pair) { oldIds[pair[0]] = pair[1].id; });
    });
    after.forEach(function (outer) {
      sides(outer).forEach(function (pair) { carryOne(oldIds[pair[0]], pair[1]); });
    });
  }

  function carryOne(was, row) {
    if (!was || was === row.id) { return; }
    [S.selectedPhaseById, S.linked].forEach(function (map) {
      if (map[was] !== undefined && map[row.id] === undefined) { map[row.id] = map[was]; }
      delete map[was];
    });
    Object.keys(S.pickedSteps).forEach(function (key) {
      if (key.indexOf(was + "#") !== 0) { return; }
      S.pickedSteps[row.id + key.slice(was.length)] = S.pickedSteps[key];
      delete S.pickedSteps[key];
    });
  }

  var MODE_LABEL = {
    normal: "Normal", visual: "Visual only", audio: "Audio only", separate: "Separate",
    sound: "Sound half"
  };
  var MODE_SHORT = { normal: "Normal", visual: "Visual", audio: "Audio", separate: "Separate" };
  var MODE_HINT = {
    normal: "Apply everything this LoRA changes, at one strength",
    visual: "Apply only what this LoRA changes in the picture",
    audio: "Apply only what this LoRA changes in the sound",
    separate: "Apply picture and sound, each at a strength and schedule of its own"
  };
  var GENERATE_WARNING = "If you generate before this finishes, you may get an unexpected result: " +
    "WanGP reports any file not built yet as missing.";
  var ICONS = {
    picture: '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="1.5" y="2.8" width="13" height="10.4" rx="1.6" ' +
      'fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M3.4 11.2l3-3.3 2.3 2.2 1.6-1.6 2.4 2.7" ' +
      'fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round" stroke-linecap="round"/></svg>',
    sound: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2.3 6h2.6l3.6-3v10l-3.6-3H2.3z" fill="currentColor"/>' +
      '<path d="M11 5.6a3.4 3.4 0 0 1 0 4.8M12.9 3.7a6 6 0 0 1 0 8.6" fill="none" stroke="currentColor" ' +
      'stroke-width="1.4" stroke-linecap="round"/></svg>',
    link: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M6.6 9.4l2.8-2.8M5.4 7.1L3.8 8.7a2.6 2.6 0 0 0 3.6 ' +
      '3.6L9 10.7M10.6 8.9l1.6-1.6a2.6 2.6 0 0 0-3.6-3.6L7 5.3" fill="none" stroke="currentColor" ' +
      'stroke-width="1.6" stroke-linecap="round"/></svg>',
    copy: '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="5.2" y="5.2" width="8.3" height="8.3" rx="1.4" ' +
      'fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M10.8 3.4V3.2a1.2 1.2 0 0 0-1.2-1.2H3.2A1.2 1.2 0 0 0 ' +
      '2 3.2v6.4a1.2 1.2 0 0 0 1.2 1.2h.2" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>',
    paste: '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="2.8" y="3" width="10.4" height="11.2" rx="1.4" ' +
      'fill="none" stroke="currentColor" stroke-width="1.5"/><rect x="5.6" y="1.6" width="4.8" height="2.8" rx="0.8" ' +
      'fill="currentColor"/><path d="M5.4 8.2h5.2M5.4 10.9h3.6" stroke="currentColor" stroke-width="1.4" ' +
      'stroke-linecap="round"/></svg>'
  };

  function icon(name) {
    var holder = document.createElement("span");
    holder.className = "lb-ic";
    holder.setAttribute("aria-hidden", "true");
    holder.innerHTML = ICONS[name] || "";
    return holder;
  }

  /* The LoRA a row stands for. A visual-only copy is still its original's
     row: its name, its picture, its catalogue. */
  function sourceId(row) { return row.source_id || row.id; }

  /* What identifies a row from one payload to the next, whatever file it
     loads: a mode change or a bake renames the file, not the row. */
  function rowKey(row) {
    if (row.kind === "double") { return "d:" + row.id; }
    return row.kind === "group" ? "g:" + row.group : sourceId(row);
  }

  function buildState(build) { return build ? text(build.state) : ""; }

  function plural(count, one, many) { return count + " " + (count === 1 ? one : many); }

  function megabytes(bytes) {
    var value = Number(bytes) || 0;
    var mb = value / 1048576;
    if (mb >= 1024) { return (mb / 1024).toFixed(2) + " GB"; }
    if (mb < 1) { return Math.max(1, Math.round(value / 1024)) + " KB"; }
    return (mb >= 100 ? String(Math.round(mb)) : mb >= 10 ? mb.toFixed(1) : mb.toFixed(2)) + " MB";
  }

  function listJoin(names) {
    if (names.length < 2) { return names.join(""); }
    return names.slice(0, -1).join(", ") + " and " + names[names.length - 1];
  }

  function span(className, value) {
    var node = document.createElement("span");
    if (className) { node.className = className; }
    if (value !== undefined) { node.textContent = value; }
    return node;
  }

  function codeText(value) {
    var node = document.createElement("code");
    node.textContent = value;
    return node;
  }

  function paragraph(value, className) {
    var node = document.createElement("p");
    if (className) { node.className = className; }
    if (value) { node.textContent = value; }
    return node;
  }

  function makeButton(label, className, onClick, title) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = className || "lb-btn";
    button.textContent = label;
    if (title) { button.title = title; }
    if (onClick) { button.addEventListener("click", onClick); }
    return button;
  }

  function setView(view, persist) {
    view = view === "cards" ? "cards" : "list";
    if (view === S.view) { return; }
    S.view = view;
    S.openRow = "";
    if (view !== "list") { S.selecting = false; S.selected = {}; }
    if (persist) { send({ type: "view", value: view }); }
    renderHeader();
    renderRows(true);
    paintBulk();
  }

  /* Picking rows for one change: the list's own mode, so Cards gives way. */
  function setSelecting(on) {
    S.selecting = !!on;
    S.selected = {};
    if (S.selecting) {
      S.openRow = "";
      if (S.view !== "list") { setView("list", true); return; }
    }
    renderHeader();
    renderRows(true);
    paintBulk();
  }

  function avMenuItems() {
    var every = function (mode) { return function () { send({ type: "set_mode_all", mode: mode }); }; };
    return [
      { label: "Make every LoRA visual only", run: every("visual") },
      { label: "Make every LoRA audio only", run: every("audio") },
      { label: "Make every LoRA normal", run: every("normal") },
      { separator: true },
      { label: "Select which LoRAs…", run: function () { setSelecting(true); } }
    ];
  }

  /* --------------------------------------------------------- the list */

  /* The active LoRAs one line each: picture, name, what each phase applies,
     and the switch. Nothing here edits a strength: a click opens that LoRA's
     editor under its line, and opening one closes the one open before. */
  function buildList() {
    var phases = listPhaseCount();
    var drag = canReorder();
    var column = gripColumn();
    var list = document.createElement("div");
    list.className = "lb-list" + (S.selecting ? " lb-list-selecting" : "") + (drag ? " lb-list-reorder" : "");
    list.style.setProperty("--lb-list-cols", listColumns(phases, false, column));
    list.style.setProperty("--lb-list-cols-narrow", listColumns(phases, true, column));
    if (drag) { wireReorder(list); }
    list.appendChild(buildListHead(phases, column));
    S.rows.forEach(function (row) {
      var open = !S.selecting && S.openRow === rowKey(row);
      var holder = list;
      if (row.kind === "group") {
        holder = document.createElement("div");
        holder.className = "lb-li-group" + (open ? " lb-li-group-open" : "");
        list.appendChild(holder);
      }
      var item = buildListItem(row, open, drag ? "grip" : column ? "space" : "");
      holder.appendChild(item);
      if (drag) {
        // What moves: the line, or a group's whole block, its LoRAs with it.
        var unit = holder === list ? item : holder;
        unit.classList.add("lb-li-unit");
        unit.dataset.key = rowKey(row);
        if (!movableRow(row)) { unit.classList.add("lb-li-fixed"); }
      }
      if (open) {
        var editor = document.createElement("div");
        editor.className = "lb-li-editor";
        editor.appendChild(buildRow(row));
        holder.appendChild(editor);
      } else if (row.kind === "group") {
        var members = row.members || [];
        members.forEach(function (member, index) {
          holder.appendChild(buildMemberItem(row, member, index === members.length - 1, column));
        });
      }
    });
    return list;
  }

  function listPhaseCount() {
    return Math.max(1, (S.phases && S.phases.effective) || 1);
  }

  function listColumns(phases, narrow, column) {
    var pick = S.selecting || column ? "30px " : "";
    if (narrow) { return pick + "44px 40px minmax(0, 1fr) 18px"; }
    var cells = [];
    for (var i = 0; i < phases; i += 1) { cells.push("minmax(0, 1fr)"); }
    return pick + "44px 40px minmax(0, 1.7fr) " + cells.join(" ") + " 18px";
  }

  function phaseName(index) {
    return S.phaseLabels[index] || ("Phase " + (index + 1));
  }

  function buildListHead(phases, column) {
    var head = document.createElement("div");
    head.className = "lb-li-head";
    head.setAttribute("aria-hidden", "true");
    if (S.selecting || column) { head.appendChild(span("")); }
    head.appendChild(span("", "On"));
    head.appendChild(span(""));
    head.appendChild(span("", "LoRA"));
    for (var i = 0; i < phases; i += 1) {
      var steps = S.phaseSteps[i];
      head.appendChild(span("", phaseName(i) + (steps ? " · " + plural(steps, "step", "steps") : "")));
    }
    head.appendChild(span(""));
    return head;
  }

  function reorderGrip(row, key) {
    if (!movableRow(row)) {
      var fixed = span("lb-li-grip-none");
      fixed.title = row.system_managed ? "WanGP placed this LoRA; it stays first" : "";
      return fixed;
    }
    var grip = document.createElement("button");
    grip.type = "button";
    grip.className = "lb-li-grip";
    grip.textContent = "\u2807";
    grip.title = "Drag to move " + rowName(row) + " - or \u2191 \u2193";
    grip.setAttribute("aria-label", "Move " + rowName(row) + ": up and down arrow keys");
    grip.dataset.key = key;
    grip.addEventListener("keydown", onGripKey);
    // A handle is for moving: a click on it opens nothing.
    grip.addEventListener("click", function (event) { event.stopPropagation(); });
    return grip;
  }

  /* ``grip``: "grip" for a handle, "space" for its empty column. */
  function buildListItem(row, open, grip) {
    var key = rowKey(row);
    var group = row.kind === "group";
    var picked = !!S.selected[key];
    var item = document.createElement("div");
    item.className = "lb-li" + (group ? " lb-li-ghead" : "") + (isOn(row) ? "" : " lb-li-off") +
      (open ? " lb-li-open" : "") + (picked ? " lb-li-picked" : "") + (row.missing ? " lb-li-missing" : "");
    item.dataset.id = row.id;
    item.dataset.key = key;

    if (S.selecting) { item.appendChild(pickBox(row, key, picked)); }
    if (grip === "grip") {
      item.appendChild(reorderGrip(row, key));
    } else if (grip === "space") {
      item.appendChild(span("lb-li-grip-none"));
    }
    item.appendChild(powerSwitch(row));

    var thumb = document.createElement("div");
    thumb.className = "lb-li-thumb";
    if (group) {
      thumb.classList.add("lb-li-badge");
      thumb.appendChild(icon("link"));
      thumb.appendChild(span("lb-li-letter", row.group));
    } else {
      thumb.dataset.thumb = sourceId(row);
      thumb.appendChild(thumbMedia(sourceId(row)));
    }
    item.appendChild(thumb);

    var main = document.createElement("div");
    main.className = "lb-li-main";
    var name = document.createElement("button");
    name.type = "button";
    name.className = "lb-li-name";
    if (S.selecting) {
      name.title = "Select " + rowName(row);
    } else {
      name.setAttribute("aria-expanded", open ? "true" : "false");
      name.title = (open ? "Close " : "Edit ") + rowName(row);
    }
    name.appendChild(span("lb-li-label", rowName(row)));
    if (group) {
      name.appendChild(span("lb-li-sub", plural((row.members || []).length, "LoRA", "LoRAs") +
        (row.shrink ? shrunkWhere(row) : row.separate ? ", picture and sound strengths" : ", one strength")));
      var bake = bakePill(row);
      if (bake) { name.appendChild(bake); }
      fileModePills(row).forEach(function (node) { name.appendChild(node); });
    } else {
      modePills(row).forEach(function (node) { name.appendChild(node); });
      if (row.missing) { name.appendChild(note("Missing locally")); }
      if (row.system_managed) { name.appendChild(note("WanGP-managed")); }
    }
    main.appendChild(name);
    var cells = document.createElement("div");
    cells.className = "lb-li-phs";
    main.appendChild(cells);
    item.appendChild(main);

    var chevron = span("lb-li-chev", S.selecting ? "" : open ? "▴" : "▾");
    chevron.setAttribute("aria-hidden", "true");
    item.appendChild(chevron);

    item.addEventListener("click", function () {
      if (justDragged()) { return; }
      if (S.selecting) { togglePicked(key); return; }
      toggleOpenRow(key);
    });
    item.__lbPaint = function (next) { paintPhaseCells(cells, next); };
    item.__lbPaint(row);
    return item;
  }

  /* A member of a closed group: listed under it, with no settings of its own
     to show -- it applies the group's. */
  function buildMemberItem(group, member, last, column) {
    var item = document.createElement("div");
    item.className = "lb-li lb-li-member" + (isOn(group) ? "" : " lb-li-dim");
    item.dataset.member = member.id;
    if (S.selecting || column) { item.appendChild(span("")); }
    var tree = span("lb-li-tree" + (last ? "" : " lb-li-tree-next"));
    tree.setAttribute("aria-hidden", "true");
    item.appendChild(tree);
    var thumb = document.createElement("div");
    thumb.className = "lb-li-thumb";
    thumb.dataset.thumb = sourceId(member);
    thumb.appendChild(thumbMedia(sourceId(member)));
    item.appendChild(thumb);
    var main = document.createElement("div");
    main.className = "lb-li-main";
    var name = document.createElement("button");
    name.type = "button";
    name.className = "lb-li-name";
    name.title = "Open " + rowName(group);
    name.setAttribute("aria-label", rowName(member) + ", in " + rowName(group) + ". Open it");
    name.appendChild(span("lb-li-label", rowName(member)));
    modePills(member).forEach(function (node) { name.appendChild(node); });
    if (member.missing) { name.appendChild(note("Missing locally")); }
    main.appendChild(name);
    var shared = span("lb-li-shared", group.shrink ? "baked in at " + memberWeights(member)
      : "moves with Group " + group.group);
    shared.style.gridColumn = "span " + listPhaseCount();
    main.appendChild(shared);
    item.appendChild(main);
    item.appendChild(span(""));
    item.addEventListener("click", function () {
      if (justDragged()) { return; }
      if (S.selecting) { togglePicked(rowKey(group)); return; }
      toggleOpenRow(rowKey(group));
    });
    return item;
  }

  function toggleOpenRow(key) {
    var closing = S.openRow === key;
    S.openRow = closing ? "" : key;
    renderRows(true);
    var item = el.rows.querySelector('.lb-li[data-key="' + cssEscape(key) + '"]');
    if (!item) { return; }
    if (closing) {
      var name = item.querySelector(".lb-li-name");
      if (name) { name.focus(); }
      return;
    }
    var editor = item.parentNode.querySelector(".lb-li-editor");
    if (editor && editor.scrollIntoView) { editor.scrollIntoView({ block: "nearest" }); }
  }

  /* What each phase applies: its value, or for a scheduled phase how many
     steps it runs on -- never each step's strength. Those are in the editor. */
  function paintPhaseCells(cells, row) {
    cells.innerHTML = "";
    var count = listPhaseCount();
    if (row.phase_tracks && row.phase_tracks.length) {
      // A file per phase: each phase shows what its own file runs.
      for (var at = 0; at < count; at += 1) {
        var own = row.phase_tracks.filter(function (track) { return track.pinned_phase === at + 1; })[0];
        var data = own ? ((own.phase_summary || [])[at] || { kind: "value", value: 0 }) : { kind: "value", value: 0 };
        var shown = phaseCell(data, at, count);
        shown.title = (own ? "Phase " + (at + 1) + "'s file \u00b7 " : "No file runs in phase " + (at + 1) + " \u00b7 ") +
          shown.title;
        cells.appendChild(shown);
      }
      return;
    }
    if (row.sound_track) {
      // Two strengths: each phase shows the picture's above the sound's.
      for (var phase = 0; phase < count; phase += 1) {
        var pair = document.createElement("div");
        pair.className = "lb-li-ph lb-li-pair";
        if (count > 1) { pair.dataset.short = "P" + (phase + 1); }
        tracksOf(row).forEach(function (track) {
          var side = track.track === "sound" ? "sound" : "picture";
          var summary = track.phase_summary || [];
          var cell = summary.length === 1 && summary[0].kind === "raw" ? summary[0]
            : summary[phase] || { kind: "value", value: 0 };
          var part = phaseCell(cell, phase, 1);
          part.className += " lb-li-side lb-li-" + side;
          part.insertBefore(icon(side), part.firstChild);
          part.title = (side === "sound" ? "Sound" : "Picture") + " \u00b7 " + part.title;
          pair.appendChild(part);
        });
        cells.appendChild(pair);
      }
      return;
    }
    var summary = row.phase_summary || [];
    if (summary.length === 1 && summary[0].kind === "raw") {
      var raw = document.createElement("div");
      raw.className = "lb-li-ph lb-li-raw";
      raw.style.gridColumn = "span " + count;
      raw.title = "Kept exactly as written: " + summary[0].text;
      raw.appendChild(codeText(summary[0].text));
      cells.appendChild(raw);
      return;
    }
    for (var i = 0; i < count; i += 1) {
      cells.appendChild(phaseCell(summary[i] || { kind: "value", value: 0 }, i, count));
    }
  }

  function phaseCell(cell, index, count) {
    var node = document.createElement("div");
    node.className = "lb-li-ph";
    if (count > 1) { node.dataset.short = "P" + (index + 1); }
    if (cell.kind === "raw") {
      node.appendChild(codeText(cell.text));
      node.title = "Kept exactly as written: " + cell.text;
      return node;
    }
    if (cell.kind === "steps") {
      node.classList.add("lb-li-sched");
      var wave = span("lb-li-wave", "∿");
      wave.setAttribute("aria-hidden", "true");
      node.appendChild(wave);
      node.appendChild(codeText(plural(cell.steps, "step", "steps")));
      node.title = phaseName(index) + ": scheduled on " + spansText(cell.spans) + " of " + cell.of +
        ". Open the row to see the strengths.";
      return node;
    }
    if (Number(cell.value) === 0) { node.classList.add("lb-li-zero"); }
    node.appendChild(codeText(fmt(cell.value)));
    node.title = phaseName(index) + ": x" + fmt(cell.value);
    return node;
  }

  function spansText(spans) {
    return (spans || []).map(function (pair) {
      return pair[0] === pair[1] ? "step " + pair[0] : "steps " + pair[0] + "–" + pair[1];
    }).join(", ") || "no steps";
  }

  /* Visual only / Audio only, and where its copy is. */
  function doublePill(row) {
    var pill = span("lb-mode-pill lb-pill-warn lb-double-pill", "Double · not applied");
    pill.title = doubleText(row);
    return pill;
  }

  function modePills(row) {
    if (row.double) { return [doublePill(row)]; }
    var mode = row.mode || "normal";
    if (mode === "normal") { return []; }
    var node = span("lb-mode-pill lb-mode-" + mode);
    if (mode === "separate") {
      node.appendChild(icon("picture"));
      node.appendChild(icon("sound"));
      node.title = "Picture and sound have a strength of their own";
    } else {
      node.appendChild(icon(mode === "visual" ? "picture" : "sound"));
    }
    node.appendChild(document.createTextNode(MODE_LABEL[mode]));
    var state = buildState(row.build);
    if (row.empty) {
      node.appendChild(document.createTextNode(" · nothing to apply"));
      node.title = MODE_LABEL[mode] + " leaves this LoRA nothing to apply, so it is switched off.";
    } else if (state === "building") {
      node.appendChild(document.createTextNode(" · building "));
      var pct = span("", (row.build.pct || 0) + "%");
      pct.dataset.buildPct = row.build.id || row.id;
      node.appendChild(pct);
    } else if (state === "queued") {
      node.appendChild(document.createTextNode(" · queued"));
    } else if (state === "failed") {
      node.appendChild(document.createTextNode(" · build failed"));
      node.classList.add("lb-pill-warn");
      node.title = row.build.error || "";
    } else if (state === "pending" || state === "missing" || state === "unavailable") {
      node.appendChild(document.createTextNode(" · not built"));
      node.classList.add("lb-pill-warn");
    }
    return [node];
  }

  function bakePill(row) {
    if (!row.baked || !row.bake) { return null; }
    var bake = row.bake;
    var state = buildState(bake);
    var node = span("lb-mode-pill lb-bake-pill");
    var shrunk = !!row.shrink;
    if (state === "built") {
      node.textContent = (shrunk ? "Shrunk " : "Baked ") + bakeSize(bake) + (bake.bytes ? " · " + megabytes(bake.bytes) : "");
    } else if (state === "building") {
      node.textContent = shrunk ? "Shrinking " : "Baking ";
      var pct = span("", (bake.pct || 0) + "%");
      pct.dataset.buildPct = bake.id || row.bake_id;
      node.appendChild(pct);
    } else if (state === "queued") {
      node.textContent = shrunk ? "Shrink queued" : "Bake queued";
    } else if (state === "failed") {
      node.textContent = shrunk ? "Shrink failed" : "Bake failed";
      node.classList.add("lb-pill-warn");
      node.title = bake.error || "";
    } else {
      node.textContent = "Bake not built";
      node.classList.add("lb-pill-warn");
    }
    return node;
  }

  function pickBox(row, key, picked) {
    if (row.double) { return span("lb-pick-none"); }
    var box = document.createElement("button");
    box.type = "button";
    box.className = "lb-pick";
    box.setAttribute("role", "checkbox");
    box.setAttribute("aria-checked", picked ? "true" : "false");
    box.setAttribute("aria-label", "Select " + rowName(row));
    box.textContent = "✓";
    box.addEventListener("click", function (event) {
      event.stopPropagation();
      togglePicked(key);
    });
    return box;
  }

  function togglePicked(key) {
    if (S.selected[key]) { delete S.selected[key]; } else { S.selected[key] = true; }
    renderRows(true);
    paintBulk();
  }

  function pickedRows() {
    return S.rows.filter(function (row) { return !!S.selected[rowKey(row)]; });
  }

  /* The bar under the header while rows are being picked. */
  function paintBulk() {
    var bar = el.bulk;
    if (!bar) { return; }
    if (!S.selecting) {
      bar.hidden = true;
      bar.innerHTML = "";
      return;
    }
    // A row that left the stack is no longer picked.
    var present = {};
    S.rows.forEach(function (row) { present[rowKey(row)] = true; });
    Object.keys(S.selected).forEach(function (key) { if (!present[key]) { delete S.selected[key]; } });

    var rows = pickedRows();
    bar.hidden = false;
    bar.innerHTML = "";
    bar.appendChild(span("lb-bulk-count",
      rows.length ? plural(rows.length, "row", "rows") + " selected" : "Tap rows to select them"));
    if (S.avSupported) {
      var set = span("lb-bulk-set");
      set.appendChild(span("lb-muted", "Make"));
      ["visual", "audio", "normal"].forEach(function (mode) {
        var button = makeButton(MODE_LABEL[mode], "lb-btn", function () {
          send({ type: "set_mode_all", mode: mode, ids: pickedRows().map(function (row) { return row.id; }) });
        }, MODE_HINT[mode]);
        button.disabled = !rows.length;
        set.appendChild(button);
      });
      bar.appendChild(set);
    }
    var loose = rows.filter(function (row) { return row.kind !== "group" && !row.system_managed; });
    var canGroup = loose.length >= 2 && loose.length === rows.length;
    var group = makeButton("Group", "lb-btn", function () { requestGroup(loose); },
      canGroup ? "Make these move together with one strength and schedule"
        : "Select two or more LoRAs that are not in a group yet");
    group.disabled = !canGroup;
    bar.appendChild(group);
    var clip = clipboard();
    var targets = [];
    rows.forEach(function (row) {
      if (row.system_managed) { return; }
      tracksOf(row).forEach(function (track) { targets.push(track.id); });
    });
    var paste = makeButton(clip ? "Paste x" + shortToken(clip.token) : "Paste schedule", "lb-btn lb-bulk-paste",
      function () { pasteSchedule(targets); },
      clip ? "Give every selected LoRA " + (clip.from ? clip.from + "'s" : "the copied") + " strength and schedule, x" + clip.token
        : "Copy a LoRA's strength and schedule first");
    paste.insertBefore(icon("paste"), paste.firstChild);
    paste.disabled = !clip || !targets.length;
    bar.appendChild(paste);
    bar.appendChild(span("lb-grow"));
    bar.appendChild(makeButton("Select all", "lb-btn", function () {
      S.rows.forEach(function (row) { S.selected[rowKey(row)] = true; });
      renderRows(true);
      paintBulk();
    }));
    bar.appendChild(makeButton("Done", "lb-btn", function () { setSelecting(false); }));
  }

  /* -------------------------------------------------- editor sections */

  /* What an editor adds under a LoRA's strengths: which side it applies and
     what WanGP loads for it, and grouping. A group's editor has its members
     at the top and its bake at the bottom. It is a band across the whole
     card, under the picture: the picture stays beside the strengths. */
  function appendExtras(card, row) {
    if (row.system_managed) { return; }
    var box = document.createElement("div");
    box.className = "lb-row-extra";
    if (row.kind === "group") {
      // A shrunk group's sides are in its file at their own strengths.
      if (S.avSupported && !row.shrink) { box.appendChild(strengthsLine(row)); }
      box.appendChild(bakeBlock(row));
      card.appendChild(box);
      return;
    }
    var mode = row.mode || "normal";
    var line = document.createElement("div");
    line.className = "lb-extra-line";
    box.appendChild(line);
    if (S.avSupported) {
      line.appendChild(span("lb-extra-label", "Applies to"));
      line.appendChild(modeSeg(row, false));
      line.appendChild(span("lb-grow"));
    } else {
      line.appendChild(span("lb-extra-label", "Group"));
      line.appendChild(span("lb-muted", "Not in a group."));
    }
    var picker = groupPicker(row);
    if (picker) { line.appendChild(picker); }
    if (S.avSupported && S.view === "list" && row.streams) { box.appendChild(streamView(row)); }
    if (mode !== "normal") {
      var load = loadLine(row);
      if (load) { box.appendChild(load); }
    }
    card.appendChild(box);
  }

  /* Normal, Visual only, Audio only -- and, for a LoRA of its own,
     Separate: picture and sound each at a strength of their own. */
  function modeSeg(row, small, group) {
    var current = row.mode || "normal";
    var seg = document.createElement("div");
    seg.className = "lb-seg" + (small ? " lb-seg-sm" : "");
    seg.setAttribute("role", "radiogroup");
    seg.setAttribute("aria-label", rowName(row) + " applies to");
    var modes = small ? ["normal", "visual", "audio"] : ["normal", "visual", "audio", "separate"];
    modes.forEach(function (mode) {
      var button = document.createElement("button");
      button.type = "button";
      button.setAttribute("role", "radio");
      button.className = "lb-seg-" + mode;
      button.setAttribute("aria-checked", current === mode ? "true" : "false");
      if (mode === "visual" || mode === "audio") { button.appendChild(icon(mode === "visual" ? "picture" : "sound")); }
      if (mode === "separate") {
        button.appendChild(icon("picture"));
        button.appendChild(icon("sound"));
      }
      button.appendChild(document.createTextNode(MODE_SHORT[mode]));
      if (!small && (mode === "visual" || mode === "audio")) { button.appendChild(span("lb-seg-long", " only")); }
      button.title = MODE_HINT[mode];
      if (mode === "separate" && current !== mode && !changesBoth(row)) {
        button.disabled = true;
        button.title = "This LoRA changes only one of picture and sound, so there is no second strength to give it";
      }
      button.addEventListener("click", function (event) {
        event.stopPropagation();
        if (current !== mode) {
          send(group ? { type: "set_mode", id: row.id, mode: mode, group: group } : { type: "set_mode", id: row.id, mode: mode });
        }
      });
      seg.appendChild(button);
    });
    return seg;
  }

  /* How one of a shrunk group's files is used: as it is, or a copy of it
     keeping only its picture or its sound -- made from the built file,
     nothing baked again. */
  function fileModeLine(row, track, label) {
    var line = document.createElement("div");
    line.className = "lb-file-mode";
    line.appendChild(span("lb-file-mode-label", "File applies to"));
    var current = track.file_mode || "normal";
    var seg = document.createElement("div");
    seg.className = "lb-seg lb-seg-sm";
    seg.setAttribute("role", "radiogroup");
    seg.setAttribute("aria-label", label + " applies to");
    ["normal", "visual", "audio"].forEach(function (mode) {
      var button = document.createElement("button");
      button.type = "button";
      button.setAttribute("role", "radio");
      button.className = "lb-seg-" + mode;
      button.setAttribute("aria-checked", current === mode ? "true" : "false");
      if (mode !== "normal") { button.appendChild(icon(mode === "visual" ? "picture" : "sound")); }
      button.appendChild(document.createTextNode(MODE_SHORT[mode]));
      button.title = mode === "normal" ? "Use the shrunk file as it is"
        : "Use a copy of the shrunk file keeping only its " + (mode === "visual" ? "picture" : "sound") +
          " side: made from the built file, nothing is baked again";
      button.addEventListener("click", function (event) {
        event.stopPropagation();
        if (current !== mode) { send({ type: "file_mode", group: row.group, track: track.track, mode: mode }); }
      });
      seg.appendChild(button);
    });
    line.appendChild(seg);
    return line;
  }

  /* A shrunk group's files used visual or audio only, as pills. */
  function fileModePills(row) {
    if (!row.shrink) { return []; }
    var tracks = (row.phase_tracks || []).length ? row.phase_tracks : [{ track: "all", file_mode: row.file_mode }];
    return tracks.filter(function (track) { return track.file_mode && track.file_mode !== "normal"; })
      .map(function (track) {
        var pill = span("lb-mode-pill lb-mode-" + track.file_mode);
        pill.appendChild(icon(track.file_mode === "visual" ? "picture" : "sound"));
        pill.appendChild(document.createTextNode((track.pinned_phase ? "P" + track.pinned_phase + " " : "") +
          MODE_LABEL[track.file_mode].toLowerCase()));
        pill.title = (track.pinned_phase ? "Phase " + track.pinned_phase + "'s file" : "The shrunk file") +
          " applies " + MODE_LABEL[track.file_mode].toLowerCase();
        return pill;
      });
  }

  function changesBoth(row) {
    var streams = row.streams;
    return !streams || !!(streams.picture && streams.picture.tensors && streams.sound && streams.sound.tensors);
  }

  /* Whether a group has something on each side to give its own strength. */
  function groupHasBothSides(row) {
    var picture = false;
    var sound = false;
    (row.members || []).forEach(function (member) {
      var mode = member.mode || "normal";
      var streams = member.streams;
      var hasPicture = streams ? !!(streams.picture && streams.picture.tensors) : true;
      var hasSound = streams ? !!(streams.sound && streams.sound.tensors) : true;
      if (mode !== "audio" && hasPicture) { picture = true; }
      if (mode !== "visual" && hasSound) { sound = true; }
    });
    return picture && sound;
  }

  /* A group's strengths: one for everything, or the picture's and the sound's. */
  function strengthsLine(row) {
    var line = document.createElement("div");
    line.className = "lb-extra-line";
    line.appendChild(span("lb-extra-label", "Strengths"));
    var seg = document.createElement("div");
    seg.className = "lb-seg";
    seg.setAttribute("role", "radiogroup");
    seg.setAttribute("aria-label", "Group " + row.group + " strengths");
    var both = groupHasBothSides(row);
    [[false, "One for both"], [true, "Picture and sound"]].forEach(function (option) {
      var button = document.createElement("button");
      button.type = "button";
      button.setAttribute("role", "radio");
      button.className = option[0] ? "lb-seg-separate" : "lb-seg-normal";
      var checked = !!row.separate === option[0];
      button.setAttribute("aria-checked", checked ? "true" : "false");
      if (option[0]) {
        button.appendChild(icon("picture"));
        button.appendChild(icon("sound"));
      }
      button.appendChild(document.createTextNode(option[1]));
      button.title = option[0]
        ? "Give the group's picture and sound a strength and schedule each"
        : "One strength and schedule for everything the group changes; it keeps the picture's";
      if (option[0] && !checked && !both) {
        button.disabled = true;
        button.title = "Every LoRA in this group changes only one of picture and sound";
      }
      button.addEventListener("click", function (event) {
        event.stopPropagation();
        if (!checked) { send({ type: "group_separate", group: row.group, value: option[0] }); }
      });
      seg.appendChild(button);
    });
    line.appendChild(seg);
    return line;
  }

  /* How much of the LoRA changes the picture and how much the sound. */
  function streamView(row) {
    var streams = row.streams || {};
    var mode = row.mode || "normal";
    var parts = [
      ["picture", "Picture", streams.picture || {}, mode === "audio"],
      ["shared", "Both", streams.shared || {}, false],
      ["sound", "Sound", streams.sound || {}, mode === "visual"]
    ];
    var total = parts.reduce(function (sum, part) { return sum + (part[2].bytes || 0); }, 0);
    var wrap = document.createElement("div");
    wrap.className = "lb-streams";
    var bar = document.createElement("div");
    bar.className = "lb-sbar";
    bar.setAttribute("aria-hidden", "true");
    var legend = document.createElement("div");
    legend.className = "lb-slegend";
    parts.forEach(function (part) {
      var info = part[2];
      if (total && info.bytes) {
        var piece = document.createElement("i");
        piece.className = "lb-s-" + part[0] + (part[3] ? " lb-s-out" : "");
        piece.style.width = (info.bytes / total * 100).toFixed(1) + "%";
        bar.appendChild(piece);
      }
      if (part[0] === "shared" && !info.tensors) { return; }
      var item = span("");
      var swatch = document.createElement("i");
      swatch.className = "lb-sw lb-s-" + part[0];
      item.appendChild(swatch);
      item.appendChild(span("lb-s-name", part[1]));
      item.appendChild(document.createTextNode(info.tensors
        ? " " + plural(info.tensors, "tensor", "tensors") + " · " + megabytes(info.bytes) +
          (part[3] ? " · left out" : part[0] === "shared" ? " · kept either way" : "")
        : " none"));
      legend.appendChild(item);
    });
    wrap.appendChild(bar);
    wrap.appendChild(legend);
    return wrap;
  }

  function progressBar(key, pct) {
    var bar = document.createElement("div");
    bar.className = "lb-prog";
    var fill = document.createElement("i");
    fill.dataset.buildBar = key;
    fill.style.width = (pct || 0) + "%";
    bar.appendChild(fill);
    return bar;
  }

  /* What WanGP loads for a LoRA in Visual only or Audio only, and how far
     along its copy is. */
  function loadLine(row) {
    var mode = row.mode || "normal";
    if (mode === "separate") { return halvesLine(row); }
    var build = row.build || {};
    var state = build.state || "";
    var side = mode === "visual" ? "picture" : "sound";
    var other = mode === "visual" ? "sound" : "picture";
    var box = document.createElement("div");
    box.className = "lb-load";
    var line = document.createElement("div");
    box.appendChild(line);
    var add = function (value) { line.appendChild(typeof value === "string" ? document.createTextNode(value) : value); };

    if (row.empty) {
      add(rowName(row) + " only changes the " + other + ", so " + MODE_LABEL[mode].toLowerCase() +
        " leaves it nothing to apply and it is switched off. Normal or " +
        (mode === "visual" ? "Audio" : "Visual") + " only switches it back on.");
      return box;
    }
    if (state === "built") {
      add("WanGP loads ");
      add(codeText(row.id));
      add((build.bytes ? " · " + megabytes(build.bytes) : "") + ", an exact copy of its " + side + " tensors.");
    } else if (state === "building") {
      add("Building ");
      add(codeText(row.id));
      add(" · ");
      var pct = span("", (build.pct || 0) + "%");
      pct.dataset.buildPct = row.id;
      add(pct);
      add(". If you generate before it is ready, WanGP reports it as missing.");
      box.appendChild(progressBar(row.id, build.pct));
    } else if (state === "queued") {
      add("Waiting to build ");
      add(codeText(row.id));
      add(", after the files ahead of it. If you generate before it is ready, WanGP reports it as missing.");
    } else if (state === "failed") {
      box.classList.add("lb-load-warn");
      add("Could not build ");
      add(codeText(row.id));
      add(": " + (build.error || "unknown error") + ".");
      var retry = document.createElement("div");
      retry.appendChild(makeButton("Retry", "lb-btn", function () { send({ type: "build_retry", id: row.id }); }));
      box.appendChild(retry);
    } else if (state === "missing") {
      box.classList.add("lb-load-warn");
      add("The original file is not here, so its " + side + " copy cannot be built.");
    } else if (state === "unavailable") {
      box.classList.add("lb-load-warn");
      add("This model has no LoRA folder to build copies in.");
    } else if (state === "pending") {
      add("Not built yet: ");
      add(codeText(row.id));
      add(".");
    } else {
      return null;
    }
    return box;
  }

  /* "Group with..." -- another LoRA, or a group to join. */
  /* A LoRA with separate strengths loads as two files: its picture half,
     which also holds the layers both sides share, and its sound half. */
  function halvesLine(row) {
    var box = document.createElement("div");
    box.className = "lb-load";
    var files = (row.build && row.build.files) || [];
    var waiting = false;
    files.forEach(function (file) {
      var side = file.track === "sound" ? "sound" : "picture";
      var line = document.createElement("div");
      line.appendChild(span("lb-load-side lb-load-" + side, side === "sound" ? "Sound " : "Picture "));
      line.appendChild(codeText(file.id));
      var state = file.state || "";
      if (state === "built") {
        line.appendChild(document.createTextNode(" \u00b7 " + megabytes(file.bytes) +
          (side === "picture" ? ", with the layers both sides share" : "")));
      } else if (state === "building") {
        waiting = true;
        line.appendChild(document.createTextNode(" \u00b7 building "));
        var pct = span("", (file.pct || 0) + "%");
        pct.dataset.buildPct = file.id;
        line.appendChild(pct);
      } else if (state === "failed") {
        waiting = true;
        box.classList.add("lb-load-warn");
        line.appendChild(document.createTextNode(" \u00b7 could not be built: " + (file.error || "unknown error") + " "));
        line.appendChild(makeButton("Retry", "lb-btn", function () { send({ type: "build_retry", id: file.id }); }));
      } else if (state === "missing") {
        waiting = true;
        box.classList.add("lb-load-warn");
        line.appendChild(document.createTextNode(" \u00b7 its original is not here"));
      } else if (state !== "original") {
        waiting = true;
        line.appendChild(document.createTextNode(state === "queued" ? " \u00b7 waiting to build" : " \u00b7 not built yet"));
      }
      box.appendChild(line);
      if (state === "building") { box.appendChild(progressBar(file.id, file.pct)); }
    });
    if (waiting) {
      box.appendChild(paragraph("If you generate before both are built, WanGP reports the missing one."));
    }
    return box;
  }

  function groupPicker(row) {
    var others = S.rows.filter(function (other) { return other !== row && !other.system_managed; });
    if (!others.length) { return null; }
    var select = document.createElement("select");
    select.className = "lb-select";
    select.setAttribute("aria-label", "Group " + rowName(row) + " with another LoRA");
    select.appendChild(new Option("Group with…", ""));
    others.forEach(function (other) {
      if (other.kind === "group") {
        // A shrunk group takes no new LoRA: shrink again instead.
        if (!other.shrink) { select.appendChild(new Option("Add to Group " + other.group, "g:" + other.group)); }
        return;
      }
      var same = (other.multiplier_raw || "") === (row.multiplier_raw || "");
      select.appendChild(new Option(rowName(other) + (same ? " · same settings" : ""), "r:" + rowKey(other)));
    });
    select.addEventListener("click", function (event) { event.stopPropagation(); });
    select.addEventListener("change", function () {
      var value = select.value;
      select.value = "";
      if (!value) { return; }
      if (value.slice(0, 2) === "g:") {
        send({ type: "group_add", group: value.slice(2), id: row.id });
        return;
      }
      var other = S.rows.filter(function (candidate) { return rowKey(candidate) === value.slice(2); })[0];
      if (other) { requestGroup([row, other]); }
    });
    return select;
  }

  /* Grouping LoRAs that disagree asks whose strength and schedule the group
     keeps; LoRAs that already agree are grouped at once. */
  function requestGroup(rows) {
    if (rows.length < 2) { return; }
    var first = rows[0].multiplier_raw || "";
    var same = rows.every(function (row) { return (row.multiplier_raw || "") === first; });
    if (same) {
      createGroup(rows, rows[0].id);
      return;
    }
    var pick = rows[0].id;
    var body = document.createElement("div");
    body.appendChild(paragraph("These LoRAs have different strengths or schedules. A group shares one, " +
      "so pick whose the group keeps. You can change it afterwards."));
    var options = document.createElement("div");
    options.className = "lb-opts";
    options.setAttribute("role", "radiogroup");
    options.setAttribute("aria-label", "Settings the group keeps");
    rows.forEach(function (row, index) {
      options.appendChild(optionRow("lb-group-pick", row.id, index === 0, rowName(row),
        MODE_LABEL[row.mode || "normal"], ["x" + (row.multiplier_raw || "1")], function () { pick = row.id; }));
    });
    body.appendChild(options);
    if (S.avSupported) {
      body.appendChild(paragraph("Each member keeps its own Normal, Visual only or Audio only setting.", "lb-fine"));
    }
    openDialog("Group " + plural(rows.length, "LoRA", "LoRAs"), body, [
      { label: "Cancel" },
      { label: "Group them", primary: true, run: function () { createGroup(rows, pick); } }
    ]);
  }

  function createGroup(rows, lead) {
    send({ type: "group_create", ids: rows.map(function (row) { return row.id; }), lead: lead });
    if (S.selecting) { setSelecting(false); }
  }

  function optionRow(name, value, checked, title, sub, side, onPick) {
    var label = document.createElement("label");
    label.className = "lb-opt";
    var input = document.createElement("input");
    input.type = "radio";
    input.name = name;
    input.value = value;
    input.checked = !!checked;
    input.addEventListener("change", function () { if (input.checked) { onPick(); } });
    label.appendChild(input);
    var main = span("lb-opt-main");
    main.appendChild(span("lb-opt-title", title));
    if (sub) { main.appendChild(span("lb-opt-sub", sub)); }
    label.appendChild(main);
    var aside = span("lb-opt-side");
    (side || []).forEach(function (value, index) { aside.appendChild(span(index ? "" : "lb-opt-big", value)); });
    label.appendChild(aside);
    return label;
  }

  /* A group's members, each with its own side and a way out of the group. */
  function buildMembers(row) {
    var list = document.createElement("div");
    list.className = "lb-members";
    (row.members || []).forEach(function (member) {
      var item = document.createElement("div");
      item.className = "lb-member" + (S.avSupported ? "" : " lb-member-noseg");
      var thumb = document.createElement("div");
      thumb.className = "lb-member-thumb";
      thumb.dataset.thumb = sourceId(member);
      thumb.appendChild(thumbMedia(sourceId(member)));
      item.appendChild(thumb);
      var name = document.createElement("div");
      name.className = "lb-member-name";
      name.title = [member.civitai_name, member.name].filter(Boolean).join("\n");
      name.appendChild(span("lb-li-label", rowName(member)));
      var detail = memberNote(member, row);
      if (detail) { name.appendChild(span("lb-member-note", detail)); }
      item.appendChild(name);
      if (S.avSupported && !row.shrink) { item.appendChild(modeSeg(member, true, row.group)); }
      var leave = makeButton("×", "lb-btn lb-icon", function () {
        send({ type: "group_leave", group: row.group, id: member.id });
      }, row.shrink
        ? "Take " + rowName(member) + " out: it runs on its own at the strength it had, and the rest are baked again"
        : "Take " + rowName(member) + " out of Group " + row.group);
      leave.setAttribute("aria-label", leave.title);
      item.appendChild(leave);
      list.appendChild(item);
    });
    return list;
  }

  /* What a shrunk group's member brings: one weight, or its picture's and
     its sound's. */
  function memberWeights(member) {
    var weights = member.weights || [];
    var phases = member.phases || [];
    var one = function (value) {
      if (Array.isArray(value)) {
        // A file per phase: what it brings to each.
        return value.map(function (item, index) { return "P" + (phases[index] || index + 1) + " " + fmt(item); }).join(", ");
      }
      return fmt(value);
    };
    if (weights.length === 2) { return "picture " + one(weights[0]) + "; sound " + one(weights[1]); }
    return weights.length ? one(weights[0]) : "1";
  }

  function memberNote(member, group) {
    var parts = [];
    var streams = member.streams;
    if (streams && streams.rank) { parts.push("Rank " + streams.rank); }
    var mode = member.mode || "normal";
    if (group.shrink) {
      if (mode !== "normal") { parts.push((MODE_LABEL[mode] || mode).toLowerCase()); }
      parts.push("baked in at " + memberWeights(member));
      var perPhase = (group.phase_tracks || []).length > 1;
      parts.push(buildState(group.bake) === "built" ? (perPhase ? "inside each phase's file" : "inside the shrunk file")
        : (perPhase ? "goes in once the files are built" : "goes in once the file is built"));
      return parts.join(" · ");
    }
    if (member.empty) {
      parts.push("skipped: nothing to apply in " + MODE_LABEL[mode].toLowerCase());
    } else if (group.baked) {
      parts.push(buildState(group.bake) === "built" ? "inside the group's baked file"
        : "goes into the group's bake once it is built");
    } else if (mode !== "normal") {
      var state = buildState(member.build);
      parts.push(state === "built" ? "exact " + mode + "-only copy"
        : state === "building" ? "building its copy"
        : state === "failed" ? "its copy could not be built"
        : "waiting to build its copy");
    } else if (group.separate) {
      var hasPicture = !streams || (streams.picture && streams.picture.tensors);
      var hasSound = !streams || (streams.sound && streams.sound.tensors);
      parts.push(hasPicture && hasSound ? "its picture and its sound, at the group's two strengths"
        : hasPicture ? "changes the picture only: the group's picture strength"
        : "changes the sound only: the group's sound strength");
    } else if (streams) {
      var picture = streams.picture && streams.picture.tensors;
      var sound = streams.sound && streams.sound.tensors;
      parts.push(picture && sound ? "changes picture and sound"
        : picture ? "changes the picture only" : sound ? "changes the sound only" : "");
    }
    return parts.filter(Boolean).join(" · ");
  }

  function keptText(bake) {
    if (bake.exact) { return "all"; }
    if (bake.kept === undefined || bake.kept === null) { return "most"; }
    var pct = Number(bake.kept) * 100;
    return (pct >= 99.95 ? "over 99.9" : pct.toFixed(1)) + "%";
  }

  /* A group's memory: its members loaded side by side, or one baked file. */
  function bakeBlock(row) {
    var box = document.createElement("div");
    box.className = "lb-extra-block";
    var head = document.createElement("div");
    head.className = "lb-extra-line";
    head.appendChild(span("lb-extra-label", "Memory"));
    box.appendChild(head);
    var load = document.createElement("div");
    load.className = "lb-load";
    var line = document.createElement("div");
    load.appendChild(line);
    box.appendChild(load);

    var bake = row.bake || {};
    var count = (row.members || []).length;
    if (row.shrink && row.baked && S.avSupported && !(row.phase_tracks || []).length) {
      box.appendChild(fileModeLine(row, { track: "all", file_mode: row.file_mode }, rowName(row) + " file"));
    }
    var unbake = function () {
      // A shrunk row has Unshrink in its toolbar already.
      if (row.shrink) { return span(""); }
      return makeButton("Unbake", "lb-btn", function () { send({ type: "unbake", group: row.group }); },
        "Load the members separately again");
    };
    var shrunk = !!row.shrink;
    var perPhase = (row.phase_tracks || []).length > 1;
    if (!row.baked) {
      head.appendChild(span("lb-muted", "Not baked"));
      head.appendChild(span("lb-grow"));
      head.appendChild(makeButton("Bake to save memory…", "lb-btn", function () { openBakeDialog(row); }));
      line.textContent = "WanGP loads the group's " + plural(count, "LoRA", "LoRAs") + " side by side. Baking " +
        "re-fits them into one file" + (row.separate ? " per side" : "") + " at the rank you choose; the originals " +
        "stay, and Unbake goes back to them.";
      return box;
    }
    var state = buildState(bake);
    if (state === "built") {
      head.appendChild(span("lb-mode-pill lb-bake-pill", (shrunk ? "Shrunk " : "Baked ") + bakeSize(bake)));
      head.appendChild(span("lb-grow"));
      head.appendChild(makeButton("Change size…", "lb-btn", function () { openBakeDialog(row); }));
      head.appendChild(unbake());
      var several = (bake.files || []).length > 1;
      line.textContent = (bake.quality ? levelWords(bake.quality).replace(/^./, function (first) {
        return first.toUpperCase(); }) + ": " : "") +
        (perPhase ? "WanGP loads a file per phase, each running in its phase only"
        : several ? "WanGP loads a file per side" : "WanGP loads one file") +
        (bake.bytes ? (several ? ", " + megabytes(bake.bytes) + " in all," : " of " + megabytes(bake.bytes)) : "") +
        " instead of " + count + ". It keeps " + keptText(bake) + " of their combined change. " +
        (shrunk ? "Each LoRA's own strength is baked in; this row's strength scales them all."
          : "Strength and schedule still apply live.");
    } else if (state === "building" || state === "queued") {
      head.appendChild(span("", (state === "building" ? (shrunk ? "Shrinking" : "Baking")
        : (shrunk ? "Shrink queued" : "Bake queued")) + " at rank " + bake.rank));
      head.appendChild(span("lb-grow"));
      head.appendChild(unbake());
      if (state === "building") {
        line.appendChild(document.createTextNode("Building " + (perPhase ? "a file per phase" : "one file") +
          " from the members' current settings · "));
        var pct = span("", (bake.pct || 0) + "%");
        pct.dataset.buildPct = bake.id || row.bake_id;
        line.appendChild(pct);
        line.appendChild(document.createTextNode(". If you generate before it is ready, WanGP reports it as missing."));
        load.appendChild(progressBar(bake.id || row.bake_id, bake.pct));
      } else {
        line.textContent = "Waiting for the files ahead of it. If you generate before it is ready, " +
          "WanGP reports it as missing.";
      }
    } else if (state === "failed") {
      head.appendChild(span("lb-mode-pill lb-bake-pill lb-pill-warn", shrunk ? "Shrink failed" : "Bake failed"));
      head.appendChild(span("lb-grow"));
      head.appendChild(makeButton("Retry", "lb-btn", function () {
        var failed = (bake.files || []).filter(function (file) { return file.state === "failed"; });
        var ids = failed.length ? failed.map(function (file) { return file.id; }) : [row.bake_id];
        send({ type: "batch", actions: ids.map(function (id) { return { type: "build_retry", id: id }; }) });
      }));
      head.appendChild(unbake());
      load.classList.add("lb-load-warn");
      line.textContent = (bake.error || "The bake did not finish") +
        (shrunk ? ". Unshrink to load the LoRAs separately, each at its strength." : ". Unbake to load the members separately.");
    } else {
      head.appendChild(span("lb-mode-pill lb-bake-pill lb-pill-warn", "Not built"));
      head.appendChild(span("lb-grow"));
      head.appendChild(unbake());
      load.classList.add("lb-load-warn");
      line.textContent = state === "unavailable" ? "This model has no LoRA folder to build the baked file in."
        : "The " + (shrunk ? "shrunk" : "baked") + " file is not built yet. If you generate now, WanGP reports it as missing.";
    }
    return box;
  }

  /* ------------------------------------------------------------ dialogs */

  function openDialog(title, body, actions) {
    closeMenu();
    closeDialog();
    var overlay = document.createElement("div");
    overlay.className = "lb-modal-overlay " + NS;
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-modal", "true");
    overlay.setAttribute("aria-label", title);
    var box = document.createElement("div");
    box.className = "lb-modal lb-dialog";
    var head = document.createElement("div");
    head.className = "lb-modal-head";
    head.appendChild(span("lb-modal-title", title));
    var close = makeButton("×", "lb-btn lb-icon", closeDialog);
    close.setAttribute("aria-label", "Close");
    head.appendChild(close);
    box.appendChild(head);
    body.classList.add("lb-dialog-body");
    box.appendChild(body);
    var foot = document.createElement("div");
    foot.className = "lb-dialog-foot";
    box.appendChild(foot);
    overlay.appendChild(box);

    var dialog = {
      overlay: overlay,
      body: body,
      setActions: function (list) {
        foot.innerHTML = "";
        list.forEach(function (action) {
          var button = makeButton(action.label,
            "lb-btn" + (action.primary ? " lb-primary" : "") + (action.left ? " lb-left" : ""));
          button.disabled = !!action.disabled;
          button.addEventListener("click", function () {
            if (action.run) { action.run(button); }
            if (!action.keepOpen) { closeDialog(); }
          });
          foot.appendChild(button);
        });
      }
    };
    dialog.setActions(actions);
    S.dialogReturn = document.activeElement;
    document.body.appendChild(overlay);
    S.dialog = overlay;
    overlay.addEventListener("click", function (event) {
      if (event.target === overlay) { closeDialog(); }
    });
    document.addEventListener("keydown", onDialogKey);
    var first = box.querySelector(".lb-dialog-body input:checked, .lb-dialog-foot .lb-primary") || close;
    first.focus();
    return dialog;
  }

  function onDialogKey(event) {
    if (event.key === "Escape") { closeDialog(); }
  }

  function closeDialog() {
    if (!S.dialog) { return; }
    document.removeEventListener("keydown", onDialogKey);
    S.dialog.remove();
    S.dialog = null;
    var back = S.dialogReturn;
    S.dialogReturn = null;
    if (back && back.focus && document.body.contains(back)) { back.focus(); }
  }

  /* ------------------------------------------------------ compression */

  /* A share kept, floored: it never reads higher than it is. */
  function keptShare(kept) {
    var value = Number(kept);
    if (!(value >= 0)) { return "?"; }
    if (value >= 0.99995) { return "100%"; }
    return (Math.floor(value * 1000) / 10).toFixed(1) + "%";
  }

  function levelFor(key) {
    return (S.levels || []).filter(function (level) { return level.key === key || level.quality === key; })[0] || null;
  }

  /* The level a bake size is, "" for a rank. */
  function levelKey(size) {
    var match = /^q(\d+)$/.exec(size || "");
    var level = match ? levelFor(Number(match[1])) : null;
    return level ? level.key : "";
  }

  function levelWords(quality) {
    var level = levelFor(Number(quality));
    var share = (Number(quality) / 10) + "%";
    return level ? level.label.toLowerCase() + " (" + share + ")" : share + " kept";
  }

  /* A built bake's size, short: a level's share, or a rank. */
  function bakeSize(bake) {
    return bake.quality ? (Number(bake.quality) / 10) + "%" : "r" + bake.rank;
  }

  function savesText(bytes, now) {
    var saves = (now || 0) - (bytes || 0);
    if (!now) { return ""; }
    return saves > 0 ? "Saves " + megabytes(saves) + ", " + Math.round(100 * saves / now) + "% smaller than now."
      : "No smaller than the LoRAs take now.";
  }

  /* Replace an option row's text: what it is, what it costs. */
  function setOption(label, title, sub, side) {
    var main = label.querySelector(".lb-opt-main");
    var aside = label.querySelector(".lb-opt-side");
    main.innerHTML = "";
    main.appendChild(span("lb-opt-title", title));
    if (sub) { main.appendChild(span("lb-opt-sub", sub)); }
    aside.innerHTML = "";
    (side || []).forEach(function (value, index) { aside.appendChild(span(index ? "" : "lb-opt-big", value)); });
  }

  /* What each set of files keeps and weighs at each level, as the plugin
     measures it in the background: asked for until every set is measured or
     the dialog closes.  A measurement the plugin no longer holds is asked for
     again, once, through ``again``. */
  function watchMeasures(dialog, sets, paint, again) {
    var token = {};
    dialog.measuring = token;
    var asked = false;
    function tick() {
      if (S.dialog !== dialog.overlay || dialog.measuring !== token) { return; }
      requestMedia({ kind: "measure", sets: sets }, function (reply) {
        if (S.dialog !== dialog.overlay || dialog.measuring !== token) { return; }
        var found = (reply && reply.sets) || {};
        paint(found);
        if (reply && reply.lost && reply.lost.length && again && !asked) {
          asked = true;
          again();
        }
        var waiting = Object.keys(sets).some(function (name) {
          return !found[name] || found[name].state === "measuring";
        });
        if (waiting) { setTimeout(tick, 600); }
      });
    }
    tick();
  }

  function measureNote(found) {
    if (!found || found.state === "measuring") {
      return "Measuring each layer of the LoRAs" + (found && found.pct ? "… " + found.pct + "%" : "…");
    }
    return found.state === "failed" ? "Could not measure them: " + (found.error || "unknown error") : "";
  }

  function openBakeDialog(row) {
    var body = document.createElement("div");
    body.appendChild(paragraph("Reading the LoRAs…", "lb-muted"));
    var dialog = openDialog((row.baked ? "Change the size of " : "Bake ") + rowName(row), body,
      [{ label: "Cancel" }]);
    S.bakeDialog = { dialog: dialog, row: row };
    send({ type: "bake_plan", group: row.group });
  }

  function onBakePlan(plan) {
    var open = S.bakeDialog;
    if (!open || S.dialog !== open.dialog.overlay || plan.group !== open.row.group) { return; }
    renderBakePlan(open.dialog, open.row, plan);
  }

  function renderBakePlan(dialog, row, plan) {
    var body = dialog.body;
    body.innerHTML = "";
    if (!plan || plan.error || !plan.measures) {
      body.appendChild(paragraph(plan && plan.error ? plan.error : "Could not read the LoRAs in this group."));
      dialog.setActions([{ label: "Close", primary: true }]);
      return;
    }
    var names = (row.members || []).map(rowName);
    var current = plan.size || "";
    var exactSize = "r" + plan.combined_rank;
    var pick = current === exactSize ? "exact" : (levelKey(current) || S.compression || "low");
    body.appendChild(paragraph((plan.per_phase && plan.files > 1
      ? "Builds one LoRA per phase, each running in its phase only, from "
      : plan.files > 1 ? "Builds one LoRA per side, picture and sound, from " : "Builds one LoRA from ") +
      listJoin(names) + ". Each level is the smallest file that keeps that share of their combined change: " +
      "every layer gets the rank that keeps the most of it per byte. The originals are not touched, and " +
      (row.shrink ? "Unshrink" : "Unbake") + " goes back to them."));
    body.appendChild(paragraph("Now: WanGP loads " + plural(names.length, "file", "files") + ", " +
      megabytes(plan.current_bytes) + " of LoRA weights in all.", "lb-muted"));
    if (current && current !== exactSize && !levelKey(current)) {
      var bake = row.bake || {};
      body.appendChild(paragraph("Baked now at rank " + bake.rank + " for every layer" +
        (bake.kept !== undefined && bake.kept !== null ? ", keeping " + keptText(bake) + " of their combined change" : "") +
        ". A level fits each layer's rank to what it holds instead.", "lb-muted"));
    }
    var progress = paragraph(measureNote(null), "lb-muted lb-measure");
    body.appendChild(progress);
    var options = document.createElement("div");
    options.className = "lb-opts";
    options.setAttribute("role", "radiogroup");
    options.setAttribute("aria-label", "Compression");
    var rows = {};
    (S.levels || []).forEach(function (level) {
      var option = optionRow("lb-bake-pick", level.key, level.key === pick, level.label, "Measuring…", [],
        function () { pick = level.key; });
      option.dataset.level = level.key;
      rows[level.key] = option;
      options.appendChild(option);
    });
    var exact = optionRow("lb-bake-pick", "exact", pick === "exact",
      "Exact · keeps everything" + (current === exactSize ? " · now" : ""),
      "Every LoRA as it is: the memory they take loaded separately. Only worth it to hand someone one file.",
      [megabytes(plan.current_bytes)], function () { pick = "exact"; });
    exact.dataset.level = "exact";
    options.appendChild(exact);
    body.appendChild(options);
    var matched = paragraph("", "lb-fine lb-matched");
    matched.hidden = true;
    body.appendChild(matched);
    body.appendChild(paragraph("The share is of the weight change the LoRAs make together, measured exactly " +
      "before anything is built; how it looks is for Compare to tell.", "lb-fine"));

    watchMeasures(dialog, { group: plan.measures }, function (found) {
      var group = found.group;
      progress.textContent = measureNote(group);
      progress.hidden = !!group && group.state === "done";
      if (!group || group.state !== "done") { return; }
      (group.levels || []).forEach(function (level) {
        var option = rows[level.key];
        if (!option) { return; }
        setOption(option, level.label + " · keeps " + keptShare(level.kept) +
          (current === "q" + level.quality ? " · now" : ""),
          savesText(level.bytes, plan.current_bytes), [megabytes(level.bytes)]);
      });
      var old = group.matched || {};
      matched.textContent = "Matching the highest rank (" + old.rank + ") in every layer, as bakes were sized " +
        "before: keeps " + keptShare(old.kept) + ", " + megabytes(old.bytes) + ".";
      matched.hidden = false;
    }, function () { send({ type: "bake_plan", group: row.group }); });

    dialog.setActions([
      { label: "Cancel" },
      { label: row.baked ? "Rebuild" : "Bake", primary: true, run: function () {
        if (pick === "exact") {
          send({ type: "bake", group: row.group, rank: plan.combined_rank });
          return;
        }
        var level = levelFor(pick);
        // The level picked is the one Shrink and Bake use from now on.
        send({ type: "batch", actions: [{ type: "compression", value: pick },
          { type: "bake", group: row.group, quality: level ? level.quality : undefined }] });
      } }
    ]);
    var checked = body.querySelector("input:checked");
    if (checked) { checked.focus(); }
  }

  /* Every built file this stack uses, by the id the stack holds it by. */
  function stackFileIds() {
    var ids = [];
    S.rows.forEach(function (row) {
      ids.push(row.id);
      if (row.sound_track) { ids.push(row.sound_track.id); }
      (row.bake_ids || (row.bake_id ? [row.bake_id] : [])).forEach(function (id) { ids.push(id); });
      (row.members || []).forEach(function (member) {
        (member.entries || [member.id]).forEach(function (id) { ids.push(id); });
      });
    });
    return ids;
  }

  function openBuiltDialog() {
    var body = document.createElement("div");
    body.appendChild(paragraph("Reading the built files…", "lb-muted"));
    var dialog = openDialog("Built files", body, [{ label: "Close", primary: true }]);
    loadBuilt(dialog, "");
  }

  function loadBuilt(dialog, action, ids) {
    var request = { kind: "built", in_use: stackFileIds() };
    if (action) { request.action = action; }
    if (ids) { request.ids = ids; }
    requestMedia(request, function (reply) {
      if (action) { send({ type: "ready" }); }          // the status bar's count
      if (S.dialog !== dialog.overlay) { return; }
      renderBuilt(dialog, reply);
    });
  }

  function renderBuilt(dialog, reply) {
    var body = dialog.body;
    body.innerHTML = "";
    if (!reply || reply.error) {
      body.appendChild(paragraph(reply && reply.error ? reply.error : "Could not read the built files."));
      dialog.setActions([{ label: "Close", primary: true }]);
      return;
    }
    var intro = paragraph("");
    intro.appendChild(document.createTextNode("Stored in "));
    intro.appendChild(codeText(reply.folder + "/"));
    intro.appendChild(document.createTextNode(reply.linked
      ? " and linked into this model's LoRA folder as "
      : " and kept in this model's LoRA folder as "));
    intro.appendChild(codeText(reply.link));
    intro.appendChild(document.createTextNode(", so WanGP loads them like any other LoRA."));
    body.appendChild(intro);

    var files = reply.files || [];
    if (!files.length) {
      body.appendChild(paragraph("Nothing is built for this model yet.", "lb-muted"));
    } else {
      var wrap = document.createElement("div");
      wrap.className = "lb-table-wrap";
      var table = document.createElement("table");
      table.className = "lb-table";
      var headRow = table.createTHead().insertRow();
      ["File", "Built from", "Size", "Used by", ""].forEach(function (label) {
        var cell = document.createElement("th");
        cell.scope = "col";
        cell.textContent = label;
        headRow.appendChild(cell);
      });
      var tbody = table.createTBody();
      files.forEach(function (file) {
        var line = tbody.insertRow();
        var name = line.insertCell();
        name.className = "lb-t-file";
        name.appendChild(codeText(text(file.id).split("/").pop()));
        name.title = file.id;
        var from = line.insertCell();
        from.textContent = builtFrom(file) +
          (file.kind === "bake" && file.kept !== null && file.kept !== undefined ? " · keeps " + keptText(file) : "");
        var size = line.insertCell();
        size.className = "lb-t-num";
        size.textContent = megabytes(file.bytes);
        var used = line.insertCell();
        if ((file.used_by || []).length) {
          used.textContent = file.used_by.join(", ");
        } else {
          used.appendChild(span("lb-muted", "nothing"));
        }
        var act = line.insertCell();
        if (file.deletable) {
          var remove = makeButton("Delete", "lb-btn lb-built-delete", function () {
            remove.disabled = true;
            loadBuilt(dialog, "delete", [file.id]);
          }, "Delete this file; its recipe is kept, so it is built again if anything names it");
          act.appendChild(remove);
        }
      });
      wrap.appendChild(table);
      body.appendChild(wrap);
    }
    var kept = reply.recipes || [];
    if (kept.length) {
      var book = document.createElement("details");
      book.className = "lb-built-recipes";
      book.appendChild(document.createElement("summary")).textContent =
        "Recipes kept for " + plural(kept.length, "deleted file", "deleted files");
      var list = document.createElement("ul");
      kept.forEach(function (recipe) {
        var item = document.createElement("li");
        item.appendChild(codeText(text(recipe.id).split("/").pop()));
        item.appendChild(document.createTextNode(" · " + builtFrom(recipe)));
        list.appendChild(item);
      });
      book.appendChild(list);
      body.appendChild(book);
    }
    body.appendChild(paragraph("Deleting a file keeps its recipe: when this stack, a profile or a video's " +
      "settings names it again, it is built again from its originals. This stack's own files are not offered: " +
      "they would be built again at once. Delete unused leaves the files saved profiles use, too.", "lb-fine"));
    var unused = reply.unused || 0;
    var deletable = reply.deletable || 0;
    dialog.setActions([
      { label: "Delete unused (" + unused + ")", left: true, disabled: !unused, keepOpen: true,
        run: function (button) { button.disabled = true; loadBuilt(dialog, "delete_unused"); } },
      { label: "Delete all but this stack's (" + deletable + ")", left: true, disabled: !deletable, keepOpen: true,
        run: function (button) { button.disabled = true; loadBuilt(dialog, "delete_all"); } },
      { label: "Close", primary: true }
    ]);
  }

  /* What a built file holds, in words: a copy's original and mode, or a
     bake's members. */
  function builtFrom(file) {
    if (file.kind === "bake") {
      var phase = /\.p([1-3])\.safetensors$/.exec(file.id || "");
      return (file.shrink ? "Shrunk file" : "Group bake") +
        (/\.sound\.safetensors$/.test(file.id) ? " (sound side)" : "") +
        (phase ? " (phase " + phase[1] + " only)" : "") +
        ", " + (file.quality ? levelWords(file.quality) : "rank " + file.rank) + ": " + listJoin(file.members || []);
    }
    return (file.label || "") + " · " + (MODE_LABEL[file.mode] || file.mode || "");
  }

  function paintBuiltLink() {
    if (!el.built) { return; }
    var built = S.built || {};
    el.built.hidden = !built.count;
    el.built.textContent = "Built files: " + (built.count || 0) + " · " + megabytes(built.bytes);
  }

  /* ------------------------------------------------------------- builds */

  /* While this stack waits for files, a bar above the rows says so and
     warns -- the panel never blocks Generate. */
  function paintBuildBar(live) {
    var bar = el.buildBar;
    if (!bar) { return; }
    var builds = S.builds || {};
    if (!builds.waiting) {
      bar.hidden = true;
      bar.innerHTML = "";
      return;
    }
    var status = live || builds;
    var failed = Object.keys(builds.failed || {});
    bar.hidden = false;
    bar.innerHTML = "";
    bar.className = "lb-buildbar" + (status.running ? " lb-buildbar-running" : " lb-buildbar-stuck");
    var line = document.createElement("div");
    line.className = "lb-buildbar-row";
    var mark = span("lb-warn-ic", "!");
    mark.setAttribute("aria-hidden", "true");
    line.appendChild(mark);
    var words = span("lb-buildbar-text");
    var strong = document.createElement("b");
    words.appendChild(strong);
    line.appendChild(words);
    bar.appendChild(line);

    if (status.running) {
      var queued = Array.isArray(status.queued) ? status.queued.length : (status.queued || 0);
      var done = status.finished || 0;
      var current = status.current;
      if (current) {
        strong.textContent = "Building " + (done + 1) + " of " + (done + 1 + queued);
        words.appendChild(document.createTextNode(" · " + current.label + " · " + (current.pct || 0) + "%"));
      } else {
        strong.textContent = "Waiting to build " + plural(builds.waiting, "file", "files");
      }
      words.appendChild(document.createElement("br"));
      words.appendChild(document.createTextNode(GENERATE_WARNING));
      if (current) { bar.appendChild(progressBar("", current.pct)); }
      return;
    }
    if (failed.length) {
      strong.textContent = "Could not build " + plural(failed.length, "file", "files");
      words.appendChild(document.createTextNode(": " + builds.failed[failed[0]]));
      words.appendChild(document.createElement("br"));
      words.appendChild(document.createTextNode("If you generate now, WanGP reports " +
        (failed.length === 1 ? "it" : "them") + " as missing."));
      line.appendChild(makeButton("Retry", "lb-btn", function () {
        send({ type: "batch", actions: failed.map(function (key) { return { type: "build_retry", id: key }; }) });
      }));
      return;
    }
    var lost = builds.lost || {};
    var lostIds = Object.keys(lost);
    if (lostIds.length) {
      var names = [];
      lostIds.forEach(function (key) {
        (lost[key] || []).forEach(function (name) { if (names.indexOf(name) < 0) { names.push(name); } });
      });
      strong.textContent = "Cannot build " + plural(lostIds.length, "file", "files");
      words.appendChild(document.createTextNode(": " + names.slice(0, 3).join(", ") +
        (names.length > 3 ? " and " + (names.length - 3) + " more" : "") +
        (names.length === 1 ? " is" : " are") + " not in WanGP's LoRA folder."));
      words.appendChild(document.createElement("br"));
      words.appendChild(document.createTextNode("Put " + (names.length === 1 ? "it" : "them") +
        " anywhere in the LoRA folder and press Refresh. If you generate now, WanGP reports " +
        (lostIds.length === 1 ? "the file" : "the files") + " as missing."));
      return;
    }
    strong.textContent = plural(builds.waiting, "file is", "files are") + " not built yet";
    words.appendChild(document.createElement("br"));
    words.appendChild(document.createTextNode("If you generate now, WanGP reports " +
      (builds.waiting === 1 ? "it" : "them") + " as missing."));
  }

  function buildSignature(status) {
    var failures = status.failures !== undefined ? status.failures : Object.keys(status.failed || {}).length;
    return [status.generation, failures, status.current ? status.current.key : ""].join("|");
  }

  function pollBuildsSoon(delay) {
    clearTimeout(S.buildTimer);
    S.buildTimer = null;
    var builds = S.builds;
    if (!builds || !builds.running || !builds.waiting) { return; }
    S.buildTimer = setTimeout(pollBuilds, delay || 900);
  }

  /* Progress is read on the media channel; only a change in what is built
     asks for a payload, which is what redraws the rows. */
  function pollBuilds() {
    S.buildTimer = null;
    if (!S.ready || !el.rows || !document.body.contains(el.rows)) { return; }
    requestMedia({ kind: "builds" }, function (reply) {
      if (!S.builds) { return; }
      if (!reply || reply.kind !== "builds" || reply.error) { pollBuildsSoon(3000); return; }
      if (!reply.running || buildSignature(reply) !== buildSignature(S.builds)) {
        // A sync in flight brings a fresh payload of its own.
        if (!S.inFlight) { send({ type: "ready" }); }
        pollBuildsSoon(3000);                        // in case no payload comes
        return;
      }
      paintBuildProgress(reply);
      pollBuildsSoon();
    }, 5000);
  }

  function paintBuildProgress(live) {
    paintBuildBar(live);
    var current = live.current;
    if (!current || !el.rows) { return; }
    var pct = (current.pct || 0) + "%";
    el.rows.querySelectorAll('[data-build-pct="' + cssEscape(current.key) + '"]').forEach(function (node) {
      node.textContent = pct;
    });
    el.rows.querySelectorAll('[data-build-bar="' + cssEscape(current.key) + '"]').forEach(function (node) {
      node.style.width = pct;
    });
  }

  /* ------------------------------------------------------ context menu */

  function openMenu(x, y, items) {
    closeMenu();
    menu = document.createElement("div");
    menu.className = "lb-menu-portal";
    items.forEach(function (item) {
      if (item.separator) { menu.appendChild(document.createElement("hr")); return; }
      var button = document.createElement("button");
      button.type = "button";
      button.textContent = item.label;
      button.disabled = !!item.disabled || !!item.note;
      // A note says something; it does nothing.
      if (item.note) { button.className = "lb-menu-note"; }
      button.addEventListener("click", function () { closeMenu(); item.run(); });
      menu.appendChild(button);
    });
    document.body.appendChild(menu);

    var rect = menu.getBoundingClientRect();
    menu.style.left = Math.min(x, window.innerWidth - rect.width - 8) + "px";
    menu.style.top = Math.min(y, window.innerHeight - rect.height - 8) + "px";
    var first = menu.querySelector("button:not(:disabled)");
    if (first) { first.focus(); }

    // The click that opened this menu is still bubbling toward document. Arming
    // the dismiss listener synchronously would let that same click close the
    // menu again, which is why the "..." button appeared dead while right-click
    // (a contextmenu event) worked.
    setTimeout(function () {
      document.addEventListener("click", closeMenu, { once: true });
    }, 0);
    document.addEventListener("keydown", onMenuKey);
    window.addEventListener("scroll", closeMenu, { once: true, passive: true });
  }

  function onMenuKey(event) {
    if (event.key === "Escape") { closeMenu(); }
  }

  function closeMenu() {
    if (!menu) { return; }
    document.removeEventListener("keydown", onMenuKey);
    menu.remove();
    menu = null;
  }

  /* ---------------------------------------------------- paste a stack */

  /* A whole stack as text, one "name: x<multiplier>" line per LoRA, loaded in
     place of the user's LoRAs the way recalling a profile is. Python reads the
     names and the multipliers; this box only collects the text and says what
     came of it. Enter loads, Shift+Enter starts a new line, Escape closes. */
  var PASTE_EXAMPLE = "Detail_Tweaker: x0.8;0.5\nCamera_Pan: x1,1,0.875,0.875,0.25,0.25;0";

  function togglePaste() {
    if (S.paste) { closePaste(true); return; }
    openPaste();
  }

  function openPaste() {
    closeMenu();
    var pop = document.createElement("div");
    pop.className = "lb-paste " + NS;
    pop.setAttribute("role", "dialog");
    pop.setAttribute("aria-label", "Paste a LoRA stack");
    pop.innerHTML =
      '<div class="lb-paste-head">' +
        '<span class="lb-paste-title">Paste a LoRA stack</span>' +
        '<button type="button" class="lb-btn lb-icon" data-lb="paste-close" aria-label="Close">\u00D7</button>' +
      '</div>' +
      '<textarea class="lb-paste-text" data-lb="paste-text" rows="6" wrap="off" spellcheck="false" ' +
        'autocomplete="off" aria-label="LoRA stack, one name: x multiplier per line"></textarea>' +
      '<div class="lb-paste-hint">One LoRA per line, as <code>name: x multiplier</code>. ' +
        '<kbd>Enter</kbd> loads it in place of the current stack; ' +
        '<kbd>Shift</kbd>+<kbd>Enter</kbd> starts a new line.</div>' +
      '<div class="lb-paste-report" data-lb="paste-report" aria-live="polite"></div>' +
      '<div class="lb-paste-actions">' +
        '<button type="button" class="lb-btn" data-lb="paste-copy">Copy current stack</button>' +
        '<button type="button" class="lb-btn lb-primary" data-lb="paste-load">Load</button>' +
      '</div>';
    document.body.appendChild(pop);

    var pick = function (name) { return pop.querySelector('[data-lb="' + name + '"]'); };
    var paste = {
      node: pop, text: pick("paste-text"), report: pick("paste-report"),
      copy: pick("paste-copy"), load: pick("paste-load"), busy: false, seq: 0, timer: null
    };
    S.paste = paste;

    paste.text.placeholder = PASTE_EXAMPLE;
    paste.text.value = S.pasteDraft;
    paste.text.addEventListener("input", function () { S.pasteDraft = paste.text.value; });
    paste.text.addEventListener("keydown", function (event) {
      if (event.key !== "Enter" || event.shiftKey || event.altKey) { return; }
      if (event.isComposing || event.keyCode === 229) { return; }   // an IME is choosing
      event.preventDefault();
      event.stopPropagation();
      submitPaste();
    });
    pop.addEventListener("keydown", function (event) {
      if (event.key !== "Escape") { return; }
      event.preventDefault();
      event.stopPropagation();
      closePaste(true);
    });
    pick("paste-close").addEventListener("click", function () { closePaste(true); });
    paste.load.addEventListener("click", submitPaste);
    paste.copy.addEventListener("click", function () {
      if (!S.stackText) { return; }
      var count = S.stackText.split("\n").length;
      copyText(S.stackText, "the current stack (" + count + (count === 1 ? " LoRA)" : " LoRAs)"));
    });

    document.addEventListener("pointerdown", onPastePointer, true);
    window.addEventListener("resize", positionPaste);
    window.addEventListener("scroll", positionPaste, true);
    paintPaste();
    positionPaste();
    // Anything already there is selected, so a paste replaces it.
    paste.text.focus();
    paste.text.select();
  }

  function closePaste(restoreFocus) {
    var paste = S.paste;
    if (!paste) { return; }
    clearTimeout(paste.timer);
    document.removeEventListener("pointerdown", onPastePointer, true);
    window.removeEventListener("resize", positionPaste);
    window.removeEventListener("scroll", positionPaste, true);
    paste.node.remove();
    S.paste = null;
    paintPaste();
    if (restoreFocus && el.paste && document.body.contains(el.paste)) { el.paste.focus(); }
  }

  /* A press anywhere else closes the box; what was typed waits for it. The
     button that opened it toggles it itself. */
  function onPastePointer(event) {
    var paste = S.paste;
    if (!paste || paste.node.contains(event.target)) { return; }
    if (el.paste && el.paste.contains(event.target)) { return; }
    closePaste(false);
  }

  /* Under the button that opened it, kept on screen: above the button when
     there is no room below, and inside the window either way. */
  function positionPaste() {
    var paste = S.paste;
    if (!paste) { return; }
    var pop = paste.node;
    var width = Math.min(560, window.innerWidth - 16);
    pop.style.width = width + "px";
    var height = pop.getBoundingClientRect().height;
    var anchor = el.paste && document.body.contains(el.paste) ? el.paste.getBoundingClientRect() : null;
    var left = (window.innerWidth - width) / 2;
    var top = 80;
    if (anchor && anchor.width) {
      left = anchor.right - width;
      top = anchor.bottom + 6;
      if (top + height > window.innerHeight - 8 && anchor.top - height - 6 >= 8) {
        top = anchor.top - height - 6;
      }
    }
    left = Math.max(8, Math.min(left, window.innerWidth - width - 8));
    top = Math.max(8, Math.min(top, window.innerHeight - height - 8));
    pop.style.left = Math.round(left) + "px";
    pop.style.top = Math.round(top) + "px";
  }

  /* What the button and the box show, from the latest payload. */
  function paintPaste() {
    if (el.paste) {
      el.paste.setAttribute("aria-expanded", S.paste ? "true" : "false");
      el.paste.classList.toggle("lb-on", !!S.paste);
    }
    var paste = S.paste;
    if (!paste) { return; }
    paste.copy.disabled = !S.stackText;
    paste.copy.title = S.stackText
      ? "Copy the LoRAs that are on, in this format"
      : "No LoRAs are on";
    paste.load.disabled = paste.busy;
    paste.load.textContent = paste.busy ? "Loading..." : "Load";
  }

  function submitPaste() {
    var paste = S.paste;
    if (!paste || paste.busy) { return; }
    var text = paste.text.value;
    if (!text.trim()) {
      showPasteReport(null, "Paste a stack first: one name: x multiplier per line.");
      return;
    }
    // Edits not yet sent were made to the stack this replaces; landing after
    // it, they would change the LoRAs just pasted.
    clearTimeout(S.syncTimer);
    S.pendingValues = {};
    S.pasteSeq += 1;
    paste.seq = S.pasteSeq;
    paste.busy = true;
    showPasteReport(null, "");
    paintPaste();
    send({ type: "stack_paste", text: text, seq: paste.seq });
    clearTimeout(paste.timer);
    paste.timer = setTimeout(function () {
      if (S.paste !== paste || !paste.busy) { return; }
      paste.busy = false;
      paintPaste();
      showPasteReport(null, "WanGP did not answer. Try again.", true);
    }, 15000);
  }

  /* The answer to a paste: a clean load closes the box, anything to say keeps
     it open with the text, so a line can be fixed and loaded again. */
  function onPasteReport(report) {
    var paste = S.paste;
    if (!paste || !report || report.seq !== paste.seq) { return; }
    clearTimeout(paste.timer);
    paste.busy = false;
    paintPaste();
    if (report.ok && !(report.notes || []).length) {
      S.pasteDraft = "";
      closePaste(true);
      return;
    }
    if (report.ok) { S.pasteDraft = ""; }
    showPasteReport(report);
  }

  function showPasteReport(report, message, warn) {
    var paste = S.paste;
    if (!paste) { return; }
    var box = paste.report;
    box.innerHTML = "";
    box.classList.toggle("lb-warn", !!warn || !!(report && !report.ok));
    if (!report) {
      box.textContent = message || "";
      return;
    }
    var summary = document.createElement("div");
    summary.className = "lb-paste-summary";
    summary.textContent = report.loaded
      ? "Loaded " + report.loaded + " of " + report.lines + (report.lines === 1 ? " LoRA." : " LoRAs.")
      : "Nothing was loaded.";
    box.appendChild(summary);

    // textContent throughout: every name here came from the clipboard.
    var list = document.createElement("ul");
    (report.problems || []).forEach(function (problem) {
      var item = document.createElement("li");
      var where = document.createElement("strong");
      where.textContent = "Line " + problem.line;
      item.appendChild(where);
      item.appendChild(document.createTextNode(" \u2014 " + problem.reason));
      item.title = problem.text;
      list.appendChild(item);
    });
    (report.notes || []).forEach(function (note) {
      var item = document.createElement("li");
      item.className = "lb-paste-note";
      item.textContent = note;
      list.appendChild(item);
    });
    if (list.childNodes.length) { box.appendChild(list); }
    positionPaste();
  }

  /* ----------------------------------------------------------- compare */

  /* Two recipes side by side: the video picked in WanGP's gallery on the
   * left, read-only, and the newest video's on the right, to edit and apply.
   * Each LoRA is one row across both, its name once, and each side says
   * whether it applies more (the "more" colour), less (the "less" colour) or
   * the same -- for one strength, or step by step where either side runs per
   * step, one strength counting as that value at every step. A LoRA a side
   * does not have, or has switched off, counts as 0 there.
   *
   * Edits stay in the browser until Apply: then the right side, as edited,
   * becomes WanGP's LoRAs and multipliers. */

  var CMP_ACCEPT = ".mp4,.mov,.m4v,.mkv,.webm,.json";
  var CMP_VIDEO = /\.(mp4|mov|m4v|mkv|webm)$/i;

  function openCompare() {
    if (S.cmp) { return; }
    S.cmp = {
      changes: {}, added: {}, picked: {}, target: null, playing: false,
      muted: { left: false, right: true }, files: { left: null, right: null }, notes: { left: "", right: "" },
      ticket: 0, showResult: false, applying: false, promptOpen: false, rightKey: null, fileSeq: 0,
      opened: false, node: null, parts: null, videos: {}, trayPaint: null
    };
    send({ type: "compare_open" });
  }

  function closeCompare(silent) {
    var cmp = S.cmp;
    if (!cmp) { return; }
    S.cmp = null;
    document.removeEventListener("keydown", onCompareKey);
    ["left", "right"].forEach(function (which) {
      if (cmp.videos[which]) { cmp.videos[which].pause(); }
      if (cmp.files[which] && cmp.files[which].url) { URL.revokeObjectURL(cmp.files[which].url); }
    });
    if (cmp.node) {
      cmp.node.remove();
      lockScroll(false);
    }
    if (!silent) { send({ type: "compare_close" }); }
    if (el.compare && document.body.contains(el.compare)) { el.compare.focus(); }
  }

  function onCompareKey(event) {
    if (event.key !== "Escape" || !S.cmp || S.modal || S.dialog) { return; }
    if (S.cmp.applying && S.cmp.parts) {
      S.cmp.applying = false;
      paintCmpFoot();
      S.cmp.parts.apply.focus();
      return;
    }
    closeCompare();
  }

  /* What a side shows, as one string: another one is another recipe. */
  function cmpSideKey(view, which) {
    var side = view[which];
    var file = side.source === "file" ? S.cmp.files[which] : null;
    return [side.source, side.index, side.name, file ? file.seq : ""].join("|");
  }

  function cmpResetDraft(cmp) {
    cmp.changes = {};
    cmp.added = {};
    cmp.picked = {};
    cmp.target = null;
    cmp.showResult = false;
  }

  function paintCompare() {
    var cmp = S.cmp;
    if (!cmp) { return; }
    var view = S.compareView;
    if (!view) {
      // Asked for, not answered yet -- or closed on the other side.
      if (cmp.opened) { closeCompare(true); }
      return;
    }
    cmp.opened = true;
    // Edits belong to the recipe they were made on: another video on the
    // right starts again from its own.
    var rightKey = cmpSideKey(view, "right");
    if (cmp.rightKey !== null && cmp.rightKey !== rightKey) { cmpResetDraft(cmp); }
    cmp.rightKey = rightKey;
    if (!cmp.node) { buildCompare(); }
    paintCmpMedia(view);
    paintCmpLegend(view);
    paintCmpRows();
    paintCmpTray();
    paintCmpFoot();
  }

  function buildCompare() {
    var cmp = S.cmp;
    var overlay = document.createElement("div");
    overlay.className = "lb-modal-overlay lb-cmp-overlay " + NS;
    overlay.addEventListener("click", function (event) {
      if (event.target === overlay) { closeCompare(); }
    });
    var box = document.createElement("section");
    box.className = "lb-cmp";
    box.setAttribute("role", "dialog");
    box.setAttribute("aria-modal", "true");
    box.setAttribute("aria-label", "Compare LoRAs");

    // The title, the transport and the close button share one line: the
    // rows need the height.
    var head = document.createElement("div");
    head.className = "lb-cmp-head";
    var title = document.createElement("h2");
    title.textContent = "Compare";
    head.appendChild(title);
    var play = makeButton("Play both", "lb-btn lb-cmp-play", function () { cmpPlay(false); });
    var restart = makeButton("", "lb-btn lb-cmp-restart", function () { cmpPlay(true); }, "Restart both");
    restart.setAttribute("aria-label", "Restart both from the start");
    restart.appendChild(cmpIcon("restart"));
    head.appendChild(play);
    head.appendChild(restart);
    var close = makeButton("×", "lb-btn lb-cmp-close", function () { closeCompare(); }, "Close compare");
    close.setAttribute("aria-label", "Close compare");
    head.appendChild(close);
    box.appendChild(head);

    var media = document.createElement("div");
    media.className = "lb-cmp-media";
    var left = cmpColumn("left");
    var right = cmpColumn("right");
    media.appendChild(left);
    media.appendChild(right);
    box.appendChild(media);

    var legend = document.createElement("div");
    legend.className = "lb-cmp-legend";
    box.appendChild(legend);

    var rows = document.createElement("div");
    rows.className = "lb-cmp-rows";
    box.appendChild(rows);

    var tray = document.createElement("div");
    tray.className = "lb-cmp-tray";
    tray.hidden = true;
    box.appendChild(tray);

    // Apply asks what to take from the right: its LoRA values, its prompt,
    // or both.
    var choices = document.createElement("div");
    choices.className = "lb-cmp-choices";
    choices.hidden = true;
    choices.setAttribute("role", "group");
    choices.setAttribute("aria-label", "Apply to your settings");
    choices.appendChild(span("lb-cmp-choices-label", "Apply the right side's"));
    var choiceButtons = {};
    [["loras", "LoRA values"], ["prompt", "Prompt"], ["both", "Both"]].forEach(function (choice) {
      var button = makeButton(choice[1], "lb-btn lb-cmp-choice", function () { cmpApply(choice[0]); },
        choice[0] === "both" ? "Its prompt and its LoRA values" : "Only its " + choice[1].toLowerCase());
      button.dataset.what = choice[0];
      choices.appendChild(button);
      choiceButtons[choice[0]] = button;
    });
    box.appendChild(choices);

    var foot = document.createElement("div");
    foot.className = "lb-cmp-foot";
    var status = span("lb-cmp-status");
    status.setAttribute("role", "status");
    var reset = makeButton("Reset", "lb-btn", function () {
      cmpResetDraft(cmp);
      paintCompare();
    }, "Back to the right side's own recipe");
    var apply = makeButton("Apply…", "lb-btn lb-primary lb-cmp-apply", function () {
      cmp.applying = !cmp.applying;
      paintCmpFoot();
      if (cmp.applying) { choiceButtons.loras.focus(); }
    }, "Put the right side's LoRA values, prompt, or both, in your settings");
    foot.appendChild(status);
    foot.appendChild(reset);
    foot.appendChild(apply);
    box.appendChild(foot);

    overlay.appendChild(box);
    document.body.appendChild(overlay);
    document.addEventListener("keydown", onCompareKey);
    lockScroll(true);
    cmp.node = overlay;
    cmp.parts = {
      left: left, right: right, play: play, legend: legend, rows: rows, tray: tray,
      status: status, reset: reset, apply: apply, choices: choices, choiceButtons: choiceButtons
    };
    close.focus();
  }

  function cmpApply(what) {
    var cmp = S.cmp;
    var added = Object.keys(cmp.added).map(function (key) {
      var entry = cmp.added[key];
      return { id: entry.add_id || entry.source, phases: entry.phases, on: entry.on };
    });
    cmp.ticket += 1;
    cmp.showResult = true;
    cmp.applying = false;
    send({ type: "compare_apply", what: what, changes: cmp.changes, added: added, ticket: cmp.ticket });
    paintCmpFoot();
    cmp.parts.apply.focus();
  }

  var CMP_ICONS = {
    prev: '<path d="M10 3 L5 8 L10 13"/>',
    next: '<path d="M6 3 L11 8 L6 13"/>',
    sound: '<path d="M2.5 6 H5 L8 3.5 V12.5 L5 10 H2.5 Z"/><path d="M10.5 5.5 A3 3 0 0 1 10.5 10.5 M12.5 3.5 A6 6 0 0 1 12.5 12.5"/>',
    muted: '<path d="M2.5 6 H5 L8 3.5 V12.5 L5 10 H2.5 Z"/><path d="M10.5 6 L14 9.5 M14 6 L10.5 9.5"/>',
    restart: '<path d="M3.5 8 A4.5 4.5 0 1 0 5 4.6 M3.5 2.5 V5.5 H6.5"/>',
    use: '<path d="M3 8 H13 M9 4 L13 8 L9 12"/>'
  };

  function cmpIcon(name) {
    var holder = span("lb-ic lb-cmp-ic");
    holder.setAttribute("aria-hidden", "true");
    holder.innerHTML = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" ' +
      'stroke-linecap="round" stroke-linejoin="round">' + (CMP_ICONS[name] || "") + "</svg>";
    return holder;
  }

  function cmpIconButton(name, label, onClick) {
    var button = makeButton("", "lb-btn lb-cmp-icon", onClick, label);
    button.setAttribute("aria-label", label);
    button.appendChild(cmpIcon(name));
    return button;
  }

  /* A side's column: what it is, its video, and its controls. The video is
     rebuilt only when the side shows another one, so playback carries on
     through every edit. A file dropped anywhere on it takes its place. */
  function cmpColumn(which) {
    var col = document.createElement("div");
    col.className = "lb-cmp-col lb-cmp-" + which;
    var label = document.createElement("div");
    label.className = "lb-cmp-label";
    var screen = document.createElement("div");
    screen.className = "lb-cmp-screen";
    var controls = document.createElement("div");
    controls.className = "lb-cmp-controls";
    col.appendChild(label);
    col.appendChild(screen);
    col.appendChild(controls);
    col.addEventListener("dragover", function (event) {
      event.preventDefault();
      col.classList.add("lb-cmp-over");
    });
    col.addEventListener("dragleave", function (event) {
      if (!col.contains(event.relatedTarget)) { col.classList.remove("lb-cmp-over"); }
    });
    col.addEventListener("drop", function (event) {
      event.preventDefault();
      col.classList.remove("lb-cmp-over");
      var files = event.dataTransfer && event.dataTransfer.files;
      if (files && files.length) { cmpLoadFile(which, files[0]); }
    });
    return col;
  }

  /* Where a gallery file plays from: the copy WanGP's own gallery shows --
     Gradio serves it, whatever WanGP's folders are -- found by its name. */
  function galleryUrl(name) {
    var wanted = String(name || "");
    var found = "";
    if (!wanted) { return ""; }
    document.querySelectorAll("#gallery video, #gallery img, #gallery source").forEach(function (node) {
      if (found || node.closest(".lb-cmp-overlay")) { return; }
      var source = node.currentSrc || node.src || node.getAttribute("src") || "";
      var tail = source.split("?")[0].split("#")[0].split("/").pop();
      try { tail = decodeURIComponent(tail); } catch (error) { /* left as it is */ }
      if (source && tail === wanted) { found = source; }
    });
    return found;
  }

  function cmpMedia(view, which) {
    var side = view[which];
    var file = S.cmp.files[which];
    if (side.source === "file" && file) {
      return { key: "file:" + file.seq + ":" + file.name, urls: file.url ? [file.url] : [], kind: file.url ? "video" : "none" };
    }
    if (side.source === "gallery" && side.url) {
      var urls = [galleryUrl(side.name), side.url].filter(function (url, index, all) {
        return url && all.indexOf(url) === index;
      });
      return { key: "gallery:" + side.index + ":" + side.url, urls: urls, kind: side.kind };
    }
    return { key: side.source + ":none", urls: [], kind: "none" };
  }

  /* Play from the first address that works; say so when none does. */
  function cmpLoad(node, urls, screen) {
    var at = 0;
    node.addEventListener("error", function () {
      at += 1;
      if (at < urls.length) {
        node.src = urls[at];
        return;
      }
      if (!screen.querySelector(".lb-cmp-blank")) {
        screen.appendChild(span("lb-cmp-blank lb-cmp-failed", "This video could not be loaded here."));
      }
    });
    node.src = urls[0];
  }

  function cmpHeading(view, which) {
    var side = view[which];
    if (side.source === "file") { return "Your file"; }
    if (side.source === "current") { return "Your settings now"; }
    if (side.source === "none") { return which === "left" ? "Left video" : "Right video"; }
    return side.index === view.count - 1 ? "Newest video" : "Gallery video";
  }

  function cmpSub(view, which) {
    var side = view[which];
    if (side.source === "gallery") { return (side.index + 1) + " of " + view.count + " · " + side.name; }
    if (side.source === "file") { return side.name; }
    if (side.source === "current") { return "No video in the gallery yet"; }
    return "Drop or browse a video";
  }

  /* Where a side goes back to from a file or a cleared one: the left to
     the video selected in the gallery, the right to the newest. */
  function cmpHome(view, which) {
    return which === "left" ? view.selected : view.count - 1;
  }

  function paintCmpMedia(view) {
    ["left", "right"].forEach(function (which) {
      var cmp = S.cmp;
      var side = view[which];
      var col = cmp.parts[which];
      var label = col.querySelector(".lb-cmp-label");
      var screen = col.querySelector(".lb-cmp-screen");
      var controls = col.querySelector(".lb-cmp-controls");
      var media = cmpMedia(view, which);
      var heading = cmpHeading(view, which);

      // What the side is.
      label.innerHTML = "";
      var words = document.createElement("div");
      words.className = "lb-cmp-words";
      words.appendChild(document.createElement("strong")).textContent = heading;
      // A file being read for a side showing a video says how it went here;
      // an empty side says so in its drop zone.
      var caption = side.source !== "none" && cmp.notes[which] ? cmp.notes[which] : cmpSub(view, which);
      words.appendChild(span("lb-cmp-sub", caption)).title = caption;
      label.appendChild(words);
      if (which === "right" && cmpEdits() > 0) { label.appendChild(span("lb-cmp-badge", "Edited")); }
      if (side.source !== "none") {
        var clear = makeButton("×", "lb-btn lb-cmp-icon lb-cmp-clear", function () { cmpClear(which); },
          "Clear this video, to drop or browse another");
        clear.setAttribute("aria-label", clear.title);
        label.appendChild(clear);
      }

      // Its video, rebuilt only when it is another one.
      if (screen.dataset.key !== media.key) {
        screen.dataset.key = media.key;
        screen.innerHTML = "";
        cmp.videos[which] = null;
        if (media.kind === "video" && media.urls.length) {
          var video = document.createElement("video");
          video.loop = true;
          video.playsInline = true;
          video.preload = "metadata";
          video.muted = !!cmp.muted[which];
          video.setAttribute("aria-label", heading);
          // A phone shows nothing of a video it has not played: a frame in,
          // there is a picture to compare before anything plays.
          video.addEventListener("loadedmetadata", function () {
            if (!S.cmp || S.cmp.playing || video.currentTime > 0) { return; }
            try { video.currentTime = Math.min(0.05, (video.duration || 0.1) / 2); } catch (error) { /* not seekable */ }
          });
          screen.appendChild(video);
          cmpLoad(video, media.urls, screen);
          cmp.videos[which] = video;
          if (cmp.playing) {
            var started = video.play();
            if (started && started.catch) { started.catch(function () {}); }
          }
        } else if (media.kind === "image" && media.urls.length) {
          var image = document.createElement("img");
          image.alt = heading;
          screen.appendChild(image);
          cmpLoad(image, media.urls, screen);
        } else if (side.source === "none") {
          screen.appendChild(cmpDropZone(which));
        } else {
          screen.appendChild(span("lb-cmp-blank", side.source === "current" ? "Your settings as WanGP has them"
            : (side.source === "file" ? "Settings only, no video" : "No video")));
        }
      }
      if (side.source === "none") {
        var note = screen.querySelector(".lb-cmp-drop-note");
        if (note) { note.textContent = cmp.notes[which] || "MP4, MOV, MKV or WebM, or a settings JSON"; }
      }

      // Its controls: the gallery either way, or a file.
      controls.innerHTML = "";
      if (side.source === "none") {
        var browse = document.createElement("label");
        browse.className = "lb-btn lb-cmp-browse";
        browse.textContent = "Browse…";
        var input = document.createElement("input");
        input.type = "file";
        input.accept = CMP_ACCEPT;
        input.className = "lb-cmp-file";
        input.setAttribute("aria-label", "Browse for a video for the " + which + " side");
        input.addEventListener("change", function () {
          if (input.files && input.files[0]) { cmpLoadFile(which, input.files[0]); }
        });
        browse.appendChild(input);
        controls.appendChild(browse);
        if (view.count) {
          controls.appendChild(cmpIconButton("restart",
            which === "left" ? "Back to the video selected in the gallery" : "Back to the newest video", function () {
              cmpPick(which, cmpHome(view, which));
            }));
        }
      } else if (side.source === "gallery" && view.count) {
        var at = side.index;
        controls.appendChild(cmpIconButton("prev", "Previous video in the gallery", function () {
          cmpPick(which, (at - 1 + view.count) % view.count);
        }));
        controls.appendChild(cmpIconButton("next", "Next video in the gallery", function () {
          cmpPick(which, (at + 1) % view.count);
        }));
      } else if (view.count) {
        controls.appendChild(cmpIconButton("restart",
          which === "left" ? "Back to the video selected in the gallery" : "Back to the newest video", function () {
            cmpPick(which, cmpHome(view, which));
          }));
      }
      controls.appendChild(span("lb-grow"));
      if (cmp.videos[which]) {
        var muted = !!cmp.muted[which];
        var mute = cmpIconButton(muted ? "muted" : "sound",
          (muted ? "Unmute " : "Mute ") + "the " + which + " video", function () {
            cmp.muted[which] = !cmp.muted[which];
            if (cmp.videos[which]) { cmp.videos[which].muted = cmp.muted[which]; }
            paintCmpMedia(S.compareView);
          });
        mute.setAttribute("aria-pressed", muted ? "true" : "false");
        controls.appendChild(mute);
      }
    });
    var anyVideo = !!(S.cmp.videos.left || S.cmp.videos.right);
    S.cmp.parts.play.disabled = !anyVideo;
    S.cmp.parts.play.textContent = S.cmp.playing ? "Pause both" : "Play both";
  }

  function cmpDropZone(which) {
    var zone = document.createElement("div");
    zone.className = "lb-cmp-drop";
    zone.appendChild(document.createElement("strong")).textContent = "Drop a video here";
    zone.appendChild(span("lb-cmp-drop-note", S.cmp.notes[which] || "MP4, MOV, MKV or WebM, or a settings JSON"));
    return zone;
  }

  function cmpPick(which, index) {
    S.cmp.notes[which] = "";
    send({ type: "compare_pick", side: which, index: index });
  }

  function cmpClear(which) {
    var cmp = S.cmp;
    if (cmp.videos[which]) { cmp.videos[which].pause(); }
    if (cmp.files[which] && cmp.files[which].url) { URL.revokeObjectURL(cmp.files[which].url); }
    cmp.files[which] = null;
    cmp.notes[which] = "";
    send({ type: "compare_clear", side: which });
  }

  function cmpPlay(restart) {
    var cmp = S.cmp;
    var videos = ["left", "right"].map(function (which) { return cmp.videos[which]; }).filter(Boolean);
    if (!videos.length) { return; }
    if (cmp.playing && !restart) {
      videos.forEach(function (video) { video.pause(); });
      cmp.playing = false;
    } else {
      videos.forEach(function (video) {
        if (restart) { video.currentTime = 0; }
        var started = video.play();
        if (started && started.catch) { started.catch(function () {}); }
      });
      cmp.playing = true;
    }
    cmp.parts.play.textContent = cmp.playing ? "Pause both" : "Play both";
  }

  /* --------------------------------------------- reading a dropped file */

  /* WanGP writes the settings a video was made with into the file: an MP4's
     comment tag, a Matroska file's COMMENT tag. They are read here, in the
     browser, reading only the bytes that hold them. */
  function cmpLoadFile(which, file) {
    var cmp = S.cmp;
    if (!cmp || !file) { return; }
    cmp.notes[which] = "Reading " + file.name + "…";
    paintCompare();
    readFileSettings(file).then(function (settings) {
      if (S.cmp !== cmp) { return; }
      if (!settings) {
        cmp.notes[which] = "No saved settings found in " + file.name + ".";
        paintCompare();
        return;
      }
      if (cmp.files[which] && cmp.files[which].url) { URL.revokeObjectURL(cmp.files[which].url); }
      cmp.fileSeq += 1;
      cmp.files[which] = {
        name: file.name, seq: cmp.fileSeq, url: CMP_VIDEO.test(file.name) ? URL.createObjectURL(file) : ""
      };
      cmp.notes[which] = "";
      send({ type: "compare_file", side: which, name: file.name, settings: settings });
    }, function () {
      if (S.cmp !== cmp) { return; }
      cmp.notes[which] = "Could not read " + file.name + ".";
      paintCompare();
    });
  }

  function readFileSettings(file) {
    var name = String(file.name || "").toLowerCase();
    var reading = /\.json$/.test(name) ? file.text()
      : /\.(mp4|mov|m4v)$/.test(name) ? mp4Comment(file)
        : /\.(mkv|webm)$/.test(name) ? mkvComment(file)
          : Promise.resolve("");
    return reading.then(parseSettingsText);
  }

  function parseSettingsText(text) {
    var cleaned = String(text || "").replace(/^﻿/, "").replace(/[\u0000\s]+$/, "");
    if (!cleaned) { return null; }
    try {
      var value = JSON.parse(cleaned);
      return value && typeof value === "object" && !Array.isArray(value) && !value._wangp_metadata_reserved
        ? value : null;
    } catch (error) {
      return null;
    }
  }

  function fileBytes(file, start, length) {
    return file.slice(start, Math.min(file.size, start + length)).arrayBuffer().then(function (buffer) {
      return new Uint8Array(buffer);
    });
  }

  function fourcc(bytes, at) {
    return String.fromCharCode(bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]);
  }

  /* The text of an MP4's comment tag: moov > udta > meta > ilst > ©cmt >
     data, walking box headers and skipping everything else, the video
     included, by its size. */
  async function mp4Comment(file) {
    var budget = 4000;
    async function walk(start, end, inside) {
      var position = start;
      while (position + 8 <= end && budget-- > 0) {
        var head = await fileBytes(file, position, 16);
        if (head.length < 8) { return ""; }
        var view = new DataView(head.buffer);
        var size = view.getUint32(0);
        var type = fourcc(head, 4);
        var header = 8;
        if (size === 1) {
          if (head.length < 16) { return ""; }
          size = view.getUint32(8) * 4294967296 + view.getUint32(12);
          header = 16;
        } else if (size === 0) {
          size = end - position;
        }
        if (size < header || position + size > end) { return ""; }
        var found = await inside(type, position + header, position + size);
        if (found) { return found; }
        position += size;
      }
      return "";
    }
    async function boxes(type, body, end) {
      if (type === "moov" || type === "udta" || type === "ilst") { return walk(body, end, boxes); }
      if (type === "meta") {
        // A full box in an MP4 (four bytes of version and flags), not always
        // in a QuickTime file: its first child, hdlr, says which.
        var probe = await fileBytes(file, body, 12);
        return walk(probe.length >= 12 && fourcc(probe, 8) === "hdlr" ? body + 4 : body, end, boxes);
      }
      if (type === "©cmt") {
        return walk(body, end, async function (child, start, stop) {
          if (child !== "data" || stop - start < 8 || stop - start > 4194312) { return ""; }
          var bytes = await fileBytes(file, start + 8, stop - start - 8);
          return new TextDecoder("utf-8").decode(bytes);
        });
      }
      return "";
    }
    return walk(0, file.size, boxes);
  }

  var MKV_COMMENT = [0x45, 0xA3, 0x87, 0x43, 0x4F, 0x4D, 0x4D, 0x45, 0x4E, 0x54];

  function findBytes(haystack, needle, from) {
    var index = haystack.indexOf(needle[0], from || 0);
    while (index >= 0 && index <= haystack.length - needle.length) {
      var match = true;
      for (var offset = 1; offset < needle.length && match; offset += 1) {
        match = haystack[index + offset] === needle[offset];
      }
      if (match) { return index; }
      index = haystack.indexOf(needle[0], index + 1);
    }
    return -1;
  }

  function ebmlSize(bytes, at) {
    var first = bytes[at];
    var mask = 0x80;
    var length = 1;
    while (length <= 8 && !(first & mask)) {
      mask >>= 1;
      length += 1;
    }
    if (length > 8 || at + length > bytes.length) { return null; }
    var value = first & (mask - 1);
    for (var index = 1; index < length; index += 1) { value = value * 256 + bytes[at + index]; }
    return { value: value, length: length };
  }

  /* A Matroska file's COMMENT tag, found the way WanGP finds it: its name,
     then its string. Tags sit at either end, so those are read first. */
  async function mkvComment(file) {
    var chunk = 8 * 1024 * 1024;
    // The head, then back from the end: every byte, each read overlapping the
    // next by enough to hold the tag's name.
    var starts = [0];
    for (var at = file.size - chunk; at > chunk; at -= chunk) { starts.push(at); }
    if (file.size > chunk) { starts.push(chunk); }
    for (var index = 0; index < starts.length; index += 1) {
      var bytes = await fileBytes(file, starts[index], chunk + 64);
      var at = findBytes(bytes, MKV_COMMENT, 0);
      while (at >= 0) {
        var tail = await fileBytes(file, starts[index] + at + MKV_COMMENT.length, 8192 + 16);
        var value = findBytes(tail, [0x44, 0x87], 0);
        if (value >= 0) {
          var size = ebmlSize(tail, value + 2);
          if (size && size.value <= 4194304) {
            var begin = starts[index] + at + MKV_COMMENT.length + value + 2 + size.length;
            return new TextDecoder("utf-8").decode(await fileBytes(file, begin, size.value));
          }
        }
        at = findBytes(bytes, MKV_COMMENT, at + 1);
      }
    }
    return "";
  }

  /* -------------------------------------------------- the two recipes */

  function cmpEdits() {
    var cmp = S.cmp;
    return cmp ? Object.keys(cmp.changes).length + Object.keys(cmp.added).length : 0;
  }

  function cmpName(entry) {
    var item = S.byId[entry.source];
    return item ? displayName(item) : entry.name;
  }

  /* The right side as edited: each entry with its changes, then LoRAs taken
     from the left. */
  function cmpRight(view) {
    var cmp = S.cmp;
    var recipe = view.right.recipe;
    var list = (recipe ? recipe.entries : []).map(function (entry) {
      var change = cmp.changes[entry.key];
      if (!change) { return entry; }
      return Object.assign({}, entry, {
        phases: change.phases || entry.phases,
        on: change.on !== undefined ? change.on : entry.on,
        edited: true
      });
    });
    Object.keys(cmp.added).forEach(function (key) { list.push(cmp.added[key]); });
    return list;
  }

  /* One row per LoRA either side has. ``unedited``: the right as its recipe
     has it, before any edit here. */
  function cmpRowsData(view, unedited) {
    var left = view.left.recipe ? view.left.recipe.entries : [];
    var right = unedited ? (view.right.recipe ? view.right.recipe.entries : []) : cmpRight(view);
    var keys = [];
    var byLeft = {};
    var byRight = {};
    left.forEach(function (entry) {
      byLeft[entry.key] = entry;
      keys.push(entry.key);
    });
    right.forEach(function (entry) {
      byRight[entry.key] = entry;
      if (!byLeft[entry.key]) { keys.push(entry.key); }
    });
    return keys.map(function (key) {
      return { key: key, left: byLeft[key] || null, right: byRight[key] || null };
    });
  }

  /* ``values`` over ``count`` steps, the way WanGP spreads a list. */
  function stretch(values, count) {
    var out = [];
    for (var index = 0; index < count; index += 1) {
      out.push(values[Math.min(values.length - 1, Math.floor(index * values.length / count))]);
    }
    return out;
  }

  function zeros(count) {
    var out = [];
    for (var index = 0; index < count; index += 1) { out.push(0); }
    return out;
  }

  function cmpRel(a, b) {
    if (Math.abs(a - b) < 1e-6) { return 0; }
    return a > b ? 1 : -1;
  }

  /* The phases a row shows -- the right side's, where it has the LoRA -- and
     in each, both sides' values over as many steps as either runs per step.
     ``left``/``right`` are what each applies (0 where it is missing or off);
     ``leftShown``/``rightShown`` what each holds, to print. */
  function cmpSegments(view, row) {
    var leftRecipe = view.left.recipe;
    var rightRecipe = view.right.recipe;
    var count = row.right && rightRecipe ? rightRecipe.phases : (leftRecipe ? leftRecipe.phases : 1);
    var segments = [];
    function listOf(entry, phase) {
      if (!entry || !entry.phases) { return null; }
      return entry.phases[phase] || entry.phases[entry.phases.length - 1];
    }
    for (var phase = 0; phase < count; phase += 1) {
      var leftRan = !!(leftRecipe && phase < leftRecipe.phases);
      var rightList = listOf(row.right, phase);
      var leftList = leftRan ? listOf(row.left, phase) : null;
      var steps = rightList && rightList.length > 1 ? rightList.length
        : (leftList && leftList.length > 1 ? leftList.length : 1);
      var segment = {
        label: count > 1 ? "P" + (phase + 1) : "",
        steps: steps,
        perStep: steps > 1,
        rightPerStep: !!(rightList && rightList.length > 1),
        leftPerStep: !!(leftList && leftList.length > 1),
        leftShown: leftList ? stretch(leftList, steps) : null,
        rightShown: rightList ? stretch(rightList, steps) : null,
        leftRan: leftRan
      };
      // What each applies: nothing where it is missing or off.
      segment.left = !leftRan ? null
        : (!row.left || !row.left.on) ? zeros(steps)
          : (leftList ? stretch(leftList, steps) : null);
      segment.right = (!row.right || !row.right.on) ? zeros(steps)
        : (rightList ? stretch(rightList, steps) : null);
      // A side that cannot be read, or a missing video, compares to nothing.
      segment.compared = !!(view.left.recipe && rightRecipe && segment.left && segment.right) &&
        !(row.left && !row.left.phases) && !(row.right && !row.right.phases);
      segments.push(segment);
    }
    return segments;
  }

  function relClass(rel) {
    return rel > 0 ? "lb-c-more" : (rel < 0 ? "lb-c-less" : "lb-c-same");
  }

  function relArrow(rel) {
    return rel > 0 ? "▲" : (rel < 0 ? "▼" : "");
  }

  function cmpValue(value) {
    return fmt(value).replace("-", "−");
  }

  /* Rows are rebuilt on every edit; what had the focus gets it back. */
  function focusKey(node, key) {
    node.dataset.focus = key;
    return node;
  }

  /* Whether a row differs between the sides: in what either applies at any
     step, or in its mode. Nothing differs where a side has no recipe. */
  function cmpRowChanged(view, row, segments) {
    if (!view.left.recipe || !view.right.recipe) { return false; }
    if (row.left && row.right) {
      if ((row.left.mode || "") !== (row.right.mode || "")) { return true; }
      if (!row.left.phases || !row.right.phases) {
        return !!(row.left.phases || row.right.phases) || row.left.raw !== row.right.raw;
      }
    }
    return !(segments || cmpSegments(view, row)).every(function (segment) {
      return segment.compared && segment.left.every(function (value, index) {
        return cmpRel(segment.right[index], value) === 0;
      });
    });
  }

  function cmpPromptChanged(view) {
    return !!(view.left.recipe && view.right.recipe) && cmpPrompt(view, "left") !== cmpPrompt(view, "right");
  }

  /* What differs first, what is the same last -- decided when the two sides
     are picked, so a row being edited does not move away under the finger. */
  function cmpOrder(view) {
    var cmp = S.cmp;
    var pair = cmpSideKey(view, "left") + "||" + cmpSideKey(view, "right");
    if (!cmp.order || cmp.order.pair !== pair) {
      var rank = {};
      cmpRowsData(view, true).forEach(function (row, index) {
        rank[row.key] = { index: index, changed: cmpRowChanged(view, row) };
      });
      cmp.order = { pair: pair, rank: rank, prompt: cmpPromptChanged(view) };
    }
    return cmp.order;
  }

  /* The group a row is shown in: the right side's, where it has the LoRA --
     the side you edit -- else the left's. */
  function cmpGroupOf(row) {
    if (row.right) { return row.right.group || ""; }
    return (row.left && row.left.group) || "";
  }

  /* ``rows`` with each group's rows moved up to its first one. */
  function cmpKeepGroupsTogether(rows) {
    var out = [];
    var done = {};
    rows.forEach(function (row) {
      var letter = cmpGroupOf(row);
      if (!letter) { out.push(row); return; }
      if (done[letter]) { return; }
      done[letter] = true;
      rows.forEach(function (other) { if (cmpGroupOf(other) === letter) { out.push(other); } });
    });
    return out;
  }

  /* A group's frame: its letter, what kind of group it is, and how many of
     the LoRAs here are in it -- its rows go inside. */
  function cmpGroupFrame(view, letter, rows) {
    var members = rows.filter(function (row) { return cmpGroupOf(row) === letter; });
    var sample = members.map(function (row) { return row.right || row.left; })[0] || {};
    var frame = document.createElement("div");
    frame.className = "lb-cmp-group";
    frame.dataset.group = letter;
    frame.setAttribute("role", "group");
    var head = document.createElement("div");
    head.className = "lb-cmp-group-head";
    head.appendChild(span("lb-cmp-group-letter", letter));
    var title = sample.shrunk ? "Shrunk group " + letter : "Group " + letter;
    head.appendChild(span("lb-cmp-group-title", title));
    var words = [members.length + (members.length === 1 ? " LoRA" : " LoRAs")];
    var tracks = {};
    members.forEach(function (row) {
      var link = (row.right && row.right.link) || "";
      if (link) { tracks[link.split("|")[1]] = true; }
    });
    if (sample.shrunk) {
      words.push("shrunk into one file");
    } else {
      if (sample.baked) { words.push("baked into one file"); }
      words.push(tracks.picture || tracks.sound ? "a strength for picture, one for sound" : "one strength for all");
    }
    if (members.some(function (row) { return row.right && row.right.link; }) && view.right.recipe) {
      words.push("change one, they all change");
    }
    // Where the other side groups these LoRAs otherwise, say so.
    var side = members.some(function (row) { return row.right; }) ? "left" : "right";
    if (view[side].recipe) {
      var there = members.filter(function (row) { return row[side] && row[side].group; });
      if (!there.length) {
        words.push("not grouped on the " + side);
      } else if (there.some(function (row) { return row[side].group !== letter; }) || there.length < members.length) {
        words.push("grouped differently on the " + side);
      }
    }
    var detail = span("lb-cmp-group-detail", words.join(" · "));
    head.appendChild(detail);
    frame.setAttribute("aria-label", title + ": " + words.join(", "));
    frame.appendChild(head);
    return frame;
  }

  function paintCmpRows() {
    var cmp = S.cmp;
    var view = S.compareView;
    var holder = cmp.parts.rows;
    var scroll = holder.scrollTop;
    var active = document.activeElement;
    var focused = active && holder.contains(active) && active.dataset ? active.dataset.focus : "";
    holder.innerHTML = "";
    var order = cmpOrder(view);
    var rows = cmpRowsData(view);
    var place = function (row) {
      return order.rank[row.key] || { index: 1e6, changed: true };
    };
    rows.sort(function (a, b) { return place(a).index - place(b).index; });
    // A group's LoRAs stay together, where its first one is, and on the side
    // of the divider any one of them puts it: they change together.
    rows = cmpKeepGroupsTogether(rows);
    var groupChanged = {};
    rows.forEach(function (row) {
      var letter = cmpGroupOf(row);
      if (letter && place(row).changed) { groupChanged[letter] = true; }
    });
    var differs = function (row) {
      var letter = cmpGroupOf(row);
      return letter ? !!groupChanged[letter] : place(row).changed;
    };
    var changed = rows.filter(differs);
    var same = rows.filter(function (row) { return !differs(row); });
    var prompt = cmpPromptRow(view);
    var put = function (node) {
      holder.appendChild(node);
      if (node === prompt) { cmpFitPrompt(prompt); }
    };
    // Each run of one group's rows goes in a frame of its own.
    var putRows = function (list) {
      var frame = null;
      var framed = "";
      list.forEach(function (row) {
        var letter = cmpGroupOf(row);
        if (!letter) {
          framed = "";
          put(cmpRow(view, row));
          return;
        }
        if (letter !== framed) {
          frame = cmpGroupFrame(view, letter, rows);
          holder.appendChild(frame);
          framed = letter;
        }
        frame.appendChild(cmpRow(view, row));
      });
    };
    if (prompt && order.prompt) { put(prompt); }
    putRows(changed);
    var restCount = same.length + (prompt && !order.prompt ? 1 : 0);
    if (restCount && (changed.length || (prompt && order.prompt))) {
      var divider = document.createElement("div");
      divider.className = "lb-cmp-divider";
      divider.setAttribute("role", "separator");
      divider.appendChild(span("", "The same on both sides"));
      divider.appendChild(span("lb-cmp-divider-count", String(restCount)));
      holder.appendChild(divider);
    }
    if (prompt && !order.prompt) { put(prompt); }
    putRows(same);
    if (!rows.length) {
      holder.appendChild(paragraph(view.left.recipe || view.right.recipe
        ? "Neither recipe has a LoRA." : "Nothing to compare yet.", "lb-cmp-empty"));
    }
    holder.scrollTop = scroll;
    if (focused) {
      var again = holder.querySelector('[data-focus="' + cssEscape(focused) + '"]');
      if (again) { again.focus(); }
    }
  }

  /* ------------------------------------------------------- the prompts */

  function cmpPrompt(view, which) {
    var recipe = view[which].recipe;
    return recipe && typeof recipe.prompt === "string" && recipe.prompt.trim() ? recipe.prompt : "";
  }

  function cmpWhere(view, which) {
    var source = view[which].source;
    return source === "current" ? "your settings" : (source === "file" ? "this file" : "this video");
  }

  /* Which words of each prompt the other does not have, by their longest
     common run of words. Each side is a list of words and the spaces between
     them; ``null`` where the prompts are too long to weigh word by word. */
  var CMP_DIFF_LIMIT = 250000;

  function cmpWordDiff(left, right) {
    var split = function (value) { return value.split(/(\s+)/).filter(function (part) { return part !== ""; }); };
    var leftParts = split(left);
    var rightParts = split(right);
    var words = function (parts) {
      var out = [];
      parts.forEach(function (part, index) { if (!/^\s+$/.test(part)) { out.push(index); } });
      return out;
    };
    var a = words(leftParts);
    var b = words(rightParts);
    if ((a.length + 1) * (b.length + 1) > CMP_DIFF_LIMIT) { return null; }
    var width = b.length + 1;
    var table = new Uint16Array((a.length + 1) * width);
    for (var i = a.length - 1; i >= 0; i -= 1) {
      for (var j = b.length - 1; j >= 0; j -= 1) {
        table[i * width + j] = leftParts[a[i]] === rightParts[b[j]]
          ? table[(i + 1) * width + j + 1] + 1
          : Math.max(table[(i + 1) * width + j], table[i * width + j + 1]);
      }
    }
    var leftMarked = {};
    var rightMarked = {};
    var x = 0;
    var y = 0;
    while (x < a.length || y < b.length) {
      if (x < a.length && y < b.length && leftParts[a[x]] === rightParts[b[y]]) {
        x += 1;
        y += 1;
      } else if (y >= b.length || (x < a.length && table[(x + 1) * width + y] >= table[x * width + y + 1])) {
        leftMarked[a[x]] = true;
        x += 1;
      } else {
        rightMarked[b[y]] = true;
        y += 1;
      }
    }
    var shape = function (parts, marked) {
      return parts.map(function (part, index) { return { text: part, differs: !!marked[index] }; });
    };
    return { left: shape(leftParts, leftMarked), right: shape(rightParts, rightMarked) };
  }

  /* Both prompts, a few lines each until opened, with the words they do
     not share marked. Read only: Apply takes the right one. */
  function cmpPromptRow(view) {
    var cmp = S.cmp;
    var left = cmpPrompt(view, "left");
    var right = cmpPrompt(view, "right");
    if (!left && !right) { return null; }
    var diff = left && right && left !== right ? cmpWordDiff(left, right) : null;
    var node = document.createElement("div");
    node.className = "lb-cmp-row lb-cmp-prompt-row" + (cmp.promptOpen ? " lb-cmp-open" : "");
    node.dataset.key = "#prompt";
    var head = document.createElement("div");
    head.className = "lb-cmp-row-head";
    head.appendChild(span("lb-cmp-name", "Prompt"));
    var note = !left ? "Only on the right" : (!right ? "Only on the left" : (left === right ? "The same" : "Differs"));
    if (diff) {
      var count = diff.right.filter(function (part) { return part.differs; }).length +
        diff.left.filter(function (part) { return part.differs; }).length;
      if (!count) { note = "Differs in spacing"; }
    }
    head.appendChild(span("lb-cmp-note", note));
    var toggle = focusKey(makeButton(cmp.promptOpen ? "Show less" : "Show all", "lb-btn lb-cmp-more", function () {
      cmp.promptOpen = !cmp.promptOpen;
      paintCmpRows();
    }), "#prompt");
    toggle.setAttribute("aria-expanded", cmp.promptOpen ? "true" : "false");
    head.appendChild(toggle);
    node.appendChild(head);
    var cells = document.createElement("div");
    cells.className = "lb-cmp-cells";
    ["left", "right"].forEach(function (which) {
      var text = which === "left" ? left : right;
      var cell = document.createElement("div");
      cell.className = "lb-cmp-cell lb-cmp-cell-" + which + " lb-cmp-prompt" +
        (which === "right" && cmpPromptChanged(view) ? " lb-cmp-changed" : "");
      if (!text) {
        cell.classList.add("lb-cmp-missing");
        cell.appendChild(span("lb-cmp-missing-text", view[which].recipe ? "No prompt" : "No settings"));
      } else {
        var body = document.createElement("div");
        body.className = "lb-cmp-prompt-text";
        (diff ? diff[which] : [{ text: text, differs: false }]).forEach(function (part) {
          if (part.differs) {
            var mark = document.createElement("mark");
            mark.className = "lb-cmp-word";
            mark.textContent = part.text;
            body.appendChild(mark);
          } else {
            body.appendChild(document.createTextNode(part.text));
          }
        });
        // A tap on a prompt opens or closes both; selecting its text does not.
        body.addEventListener("click", function () {
          var selection = window.getSelection ? String(window.getSelection()) : "";
          if (selection) { return; }
          if (!cmp.promptOpen && !node.classList.contains("lb-cmp-cut")) { return; }
          cmp.promptOpen = !cmp.promptOpen;
          paintCmpRows();
        });
        cell.appendChild(body);
      }
      cells.appendChild(cell);
    });
    node.appendChild(cells);
    return node;
  }

  /* Show all only where a closed prompt is cut short. */
  function cmpFitPrompt(node) {
    if (S.cmp.promptOpen) { return; }
    var cut = Array.prototype.some.call(node.querySelectorAll(".lb-cmp-prompt-text"), function (body) {
      return body.scrollHeight > body.clientHeight + 1;
    });
    node.classList.toggle("lb-cmp-cut", cut);
    var toggle = node.querySelector(".lb-cmp-more");
    if (toggle) { toggle.hidden = !cut; }
  }

  function cmpRow(view, row) {
    var segments = cmpSegments(view, row);
    var node = document.createElement("div");
    node.className = "lb-cmp-row";
    node.dataset.key = row.key;
    var head = document.createElement("div");
    head.className = "lb-cmp-row-head";
    head.appendChild(span("lb-cmp-name", cmpName(row.left || row.right)));
    head.appendChild(span("lb-cmp-note", cmpNote(view, row, segments)));
    node.appendChild(head);
    var cells = document.createElement("div");
    cells.className = "lb-cmp-cells";
    cells.appendChild(cmpCell(view, row, segments, "left"));
    var right = cmpCell(view, row, segments, "right");
    // Gold: something about this LoRA differs, whichever way.
    if (cmpRowChanged(view, row, segments)) { right.classList.add("lb-cmp-changed"); }
    cells.appendChild(right);
    node.appendChild(cells);
    return node;
  }

  function cmpNote(view, row, segments) {
    if (!row.left && view.left.recipe) { return "Only on the right"; }
    if (!row.right && view.right.recipe) { return "Only on the left"; }
    var anyStep = segments.some(function (segment) { return segment.perStep; });
    var bothStep = segments.some(function (segment) { return segment.leftPerStep && segment.rightPerStep; });
    var text = !anyStep ? "One strength" : (bothStep ? "Per step" : "One strength vs per step");
    var same = segments.every(function (segment) {
      return segment.compared && segment.left.every(function (value, index) {
        return cmpRel(segment.right[index], value) === 0;
      });
    });
    return same ? text + " · same" : text;
  }

  function cmpBadges(entry) {
    var words = [];
    if (entry.system) { words.push("WanGP's"); }
    if (entry.mode) { words.push(entry.mode); }
    if (entry.shrunk) {
      words.push("Shrunk " + entry.group);
    } else if (entry.group) {
      words.push("Group " + entry.group + (entry.baked ? ", baked" : ""));
    }
    if (entry.added) { words.push("Added"); }
    return words;
  }

  function cmpCell(view, row, segments, which) {
    var cmp = S.cmp;
    var entry = row[which];
    var other = which === "left" ? "right" : "left";
    var cell = document.createElement("div");
    cell.className = "lb-cmp-cell lb-cmp-cell-" + which;
    var recipe = view[which].recipe;

    if (!recipe) {
      cell.classList.add("lb-cmp-missing");
      cell.appendChild(span("lb-cmp-missing-text", view[which].source === "none" ? "No video yet" : "No settings to compare"));
      return cell;
    }
    // Whether this side is ahead or behind, where every compared value agrees.
    var rels = [];
    segments.forEach(function (segment) {
      if (!segment.compared) { return; }
      segment[which].forEach(function (value, index) { rels.push(cmpRel(value, segment[other][index])); });
    });
    var overall = rels.length && rels.every(function (rel) { return rel === rels[0]; }) ? rels[0] : 0;
    cell.classList.add(relClass(overall));

    if (!entry) {
      cell.classList.add("lb-cmp-missing");
      cell.appendChild(span("lb-cmp-missing-text", "Not in " + cmpWhere(view, which)));
      return cell;
    }
    if (!entry.on) { cell.classList.add("lb-cmp-off"); }
    var editable = which === "right" && !entry.system && !entry.shrunk && !!entry.phases;

    // One line: the right's switch, the values, the left's "use this value".
    var main = document.createElement("div");
    main.className = "lb-cmp-main";
    if (editable) { main.appendChild(cmpSwitch(entry)); }
    if (!entry.phases) {
      // Syntax the panel keeps as it is: shown, not compared.
      main.appendChild(codeText(entry.raw));
    } else {
      var line = document.createElement("div");
      line.className = "lb-cmp-segs";
      segments.forEach(function (segment, phase) {
        line.appendChild(cmpSegment(view, row, segment, phase, which, editable, segments.length));
      });
      main.appendChild(line);
    }
    if (which === "left" && cmpCanUse(view, row)) {
      var use = focusKey(cmpIconButton("use", "Use this value on the right", function () { cmpUseLeft(view, row); }), row.key + "#use");
      use.classList.add("lb-cmp-use");
      main.appendChild(use);
    }
    cell.appendChild(main);

    // What else to know, under the values, where it moves nothing out of line.
    var words = cmpBadges(entry);
    if (!entry.on) { words.unshift(editable ? "Off, counts as 0" : "Off"); }
    if (words.length) {
      var tags = document.createElement("div");
      tags.className = "lb-cmp-tags";
      words.forEach(function (word) {
        tags.appendChild(span("lb-cmp-tag" + (/^(Group|Shrunk) /.test(word) ? " lb-cmp-tag-group" : ""), word));
      });
      cell.appendChild(tags);
    }
    return cell;
  }

  function cmpSegment(view, row, segment, phase, which, editable, total) {
    var cmp = S.cmp;
    var other = which === "left" ? "right" : "left";
    var box = document.createElement("div");
    box.className = "lb-cmp-seg" + (segment.perStep ? " lb-cmp-seg-steps" : "");
    if (segment.label) { box.appendChild(span("lb-cmp-seg-label", segment.label)); }
    var shown = segment[which + "Shown"];
    if (which === "left" && !segment.leftRan) {
      box.appendChild(span("lb-cmp-notrun", "Not run"));
      return box;
    }
    if (!shown) {
      box.appendChild(span("lb-cmp-notrun", "—"));
      return box;
    }
    var rels = shown.map(function (value, index) {
      return segment.compared ? cmpRel(segment[which][index], segment[other][index]) : 0;
    });

    if (!segment.perStep) {
      var rel = rels[0];
      var text = cmpValue(shown[0]);
      if (editable) {
        var single = total === 1;
        var wrap = document.createElement("div");
        wrap.className = "lb-cmp-flat" + (single ? " lb-cmp-flat-nudge" : "");
        if (single) {
          wrap.appendChild(focusKey(makeButton("−", "lb-btn lb-cmp-nudge", function () { cmpNudge(row.right, phase, -S.nudgeStep); },
            "Lower " + cmpName(row.right) + " by " + fmt(S.nudgeStep)), row.key + "#" + phase + "#down"));
        }
        var value = focusKey(makeButton(text, "lb-btn lb-cmp-val " + relClass(rel), function () { cmpTarget(row.right, phase); },
          "Set " + cmpName(row.right) + (segment.label ? " " + segment.label : "")), row.key + "#" + phase + "#value");
        if (rel) { value.appendChild(span("lb-cmp-arrow", relArrow(rel))); }
        wrap.appendChild(value);
        if (single) {
          wrap.appendChild(focusKey(makeButton("+", "lb-btn lb-cmp-nudge", function () { cmpNudge(row.right, phase, S.nudgeStep); },
            "Raise " + cmpName(row.right) + " by " + fmt(S.nudgeStep)), row.key + "#" + phase + "#up"));
        }
        box.appendChild(wrap);
      } else {
        var number = span("lb-cmp-val " + relClass(rel), text);
        if (rel) { number.appendChild(span("lb-cmp-arrow", relArrow(rel))); }
        box.appendChild(number);
      }
      return box;
    }

    var strip = document.createElement("div");
    strip.className = "lb-cmp-bars";
    var key = row.key + "#" + phase;
    var picked = editable ? (cmp.picked[key] || []) : [];
    shown.forEach(function (value, index) {
      var bar = document.createElement(editable ? "button" : "span");
      if (editable) {
        bar.type = "button";
        bar.setAttribute("aria-pressed", picked.indexOf(index) >= 0 ? "true" : "false");
        focusKey(bar, key + "@" + index);
      }
      bar.className = "lb-cmp-bar " + relClass(rels[index]) + (picked.indexOf(index) >= 0 ? " lb-bar-on" : "");
      bar.dataset.step = String(index);
      bar.title = "Step " + (index + 1) + ": " + fmt(value) +
        (rels[index] > 0 ? ", more" : (rels[index] < 0 ? ", less" : (segment.compared ? ", the same" : "")));
      if (editable) { bar.setAttribute("aria-label", bar.title); }
      var up = span("lb-cmp-up");
      up.appendChild(document.createElement("i")).style.height = (Math.max(0, Math.min(1, value)) * 100) + "%";
      var down = span("lb-cmp-down");
      down.appendChild(document.createElement("i")).style.height = (Math.max(0, Math.min(1, -value)) * 100) + "%";
      bar.appendChild(up);
      bar.appendChild(span("lb-cmp-zero"));
      bar.appendChild(down);
      strip.appendChild(bar);
    });
    if (!editable) { strip.setAttribute("aria-hidden", "true"); }
    box.appendChild(strip);
    if (editable) {
      if (segment.rightPerStep) {
        cmpWireBars(strip, row.right, phase, picked);
        box.appendChild(span("lb-cmp-picked", !picked.length ? "Tap or drag across steps"
          : picked.length === 1 ? "Step " + (picked[0] + 1) + " selected" : picked.length + " steps selected"));
      } else {
        // One strength, shown per step against the other side: one value to set.
        strip.addEventListener("click", function () { cmpTarget(row.right, phase); });
        box.appendChild(span("lb-cmp-picked", "One strength, " + cmpValue(segment.rightShown[0]) + " every step"));
      }
    } else if (!(which === "left" ? segment.leftPerStep : segment.rightPerStep)) {
      box.appendChild(span("lb-cmp-picked", "One strength, " + cmpValue(shown[0]) + " every step"));
    }
    return box;
  }

  function cmpSwitch(entry) {
    var on = !!entry.on;
    var power = document.createElement("button");
    power.type = "button";
    power.className = "lb-switch" + (on ? " lb-on" : "");
    power.setAttribute("role", "switch");
    power.setAttribute("aria-checked", on ? "true" : "false");
    power.setAttribute("aria-label", "Apply " + cmpName(entry) + " on the right");
    power.title = on ? "On - switch off and it counts as 0" : "Off - counts as 0";
    power.addEventListener("click", function () { cmpChange(entry, { on: !on }); cmpRepaint(); });
    return focusKey(power, entry.key + "#switch");
  }

  /* Tap bars to select steps on the right, or drag across them; a finger that
     moves up or down is scrolling. */
  function cmpWireBars(strip, entry, phase, picked) {
    var chosen = picked.slice();
    var key = entry.key + "#" + phase;
    var mark = function (bar, on) {
      var step = Number(bar.dataset.step);
      var at = chosen.indexOf(step);
      if (on && at < 0) { chosen.push(step); }
      if (!on && at >= 0) { chosen.splice(at, 1); }
      bar.classList.toggle("lb-bar-on", on);
      bar.setAttribute("aria-pressed", on ? "true" : "false");
    };
    var done = function (steps) {
      S.cmp.picked[key] = steps.slice().sort(function (a, b) { return a - b; });
      S.cmp.target = { key: entry.key, phase: phase };
      cmpRepaint(true);
    };
    strip.addEventListener("pointerdown", function (event) {
      var first = event.target.closest(".lb-cmp-bar");
      if (!first || event.button > 0) { return; }
      var touch = event.pointerType === "touch";
      var on = chosen.indexOf(Number(first.dataset.step)) < 0;
      var startX = event.clientX;
      var seen = {};
      var started = false;
      var begin = function () {
        if (started) { return; }
        started = true;
        seen[first.dataset.step] = true;
        mark(first, on);
      };
      if (!touch) {
        event.preventDefault();
        begin();
      }
      try { strip.setPointerCapture(event.pointerId); } catch (error) { /* not every pointer can be */ }
      var move = function (moved) {
        if (!started) {
          if (Math.abs(moved.clientX - startX) < 6) { return; }
          begin();
        }
        var under = document.elementFromPoint(moved.clientX, moved.clientY);
        var bar = under && under.closest ? under.closest(".lb-cmp-bar") : null;
        if (bar && strip.contains(bar) && !seen[bar.dataset.step]) {
          seen[bar.dataset.step] = true;
          mark(bar, on);
        }
      };
      var finish = function (meant) {
        strip.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        window.removeEventListener("pointercancel", cancel);
        if (meant) {
          begin();
          done(chosen);
        } else {
          done(picked);
        }
      };
      var up = function () { finish(true); };
      var cancel = function () { finish(started && !touch); };
      strip.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
      window.addEventListener("pointercancel", cancel);
    });
    strip.addEventListener("click", function (event) {
      var bar = event.target.closest(".lb-cmp-bar");
      if (!bar || event.detail !== 0) { return; }            // a pointer already did it
      mark(bar, chosen.indexOf(Number(bar.dataset.step)) < 0);
      done(chosen);
    });
  }

  /* ------------------------------------------------- editing the right */

  /* One edit, to an entry and every member of its group: a group moves as one. */
  function cmpChange(entry, patch) {
    var cmp = S.cmp;
    var targets = [entry];
    if (entry.link && !entry.added) {
      targets = cmpRight(S.compareView).filter(function (each) { return each.link === entry.link && !each.added; });
    }
    targets.forEach(function (target) {
      if (target.added) {
        if (patch.phases) { cmp.added[target.key].phases = patch.phases.map(function (list) { return list.slice(); }); }
        if (patch.on !== undefined) { cmp.added[target.key].on = patch.on; }
        return;
      }
      var change = cmp.changes[target.key] || {};
      if (patch.phases) { change.phases = patch.phases.map(function (list) { return list.slice(); }); }
      if (patch.on !== undefined) { change.on = patch.on; }
      cmp.changes[target.key] = change;
    });
    cmp.showResult = false;
  }

  function cmpCurrent(key) {
    return cmpRight(S.compareView).filter(function (entry) { return entry.key === key; })[0] || null;
  }

  function cmpTarget(entry, phase) {
    S.cmp.target = { key: entry.key, phase: phase };
    paintCmpTray(true);
    var number = S.cmp.parts.tray.querySelector("input.lb-number");
    if (number && !number.disabled) { number.focus(); }
  }

  /* The steps a target sets: the selected ones of a phase run per step, else
     its one value. */
  function cmpTargets(entry, phase) {
    var list = entry.phases[phase] || [];
    if (list.length > 1) { return S.cmp.picked[entry.key + "#" + phase] || []; }
    return [0];
  }

  function cmpSetValues(key, phase, value) {
    var entry = cmpCurrent(key);
    if (!entry || !entry.phases) { return; }
    var number = round4(Number(value));
    if (!isFinite(number) || number < S.valueMin || number > S.valueMax) { return; }
    var phases = entry.phases.map(function (list) { return list.slice(); });
    cmpTargets(entry, phase).forEach(function (step) {
      if (step < phases[phase].length) { phases[phase][step] = number; }
    });
    cmpChange(entry, { phases: phases });
    cmpRepaint();
  }

  function cmpNudge(entry, phase, delta) {
    var current = cmpCurrent(entry.key);
    if (!current || !current.phases) { return; }
    var phases = current.phases.map(function (list) { return list.slice(); });
    cmpTargets(current, phase).forEach(function (step) {
      var next = round4(phases[phase][step] + delta);
      if (next >= S.valueMin && next <= S.valueMax) { phases[phase][step] = next; }
    });
    cmpChange(current, { phases: phases });
    cmpRepaint();
  }

  /* The left's values, in the right's phases, on the right: added where the
     right does not have the LoRA, switched on where it is off. */
  function cmpUseLeft(view, row) {
    var cmp = S.cmp;
    var count = view.right.recipe ? view.right.recipe.phases : 1;
    var lists = [];
    for (var phase = 0; phase < count; phase += 1) {
      lists.push((row.left.phases[phase] || row.left.phases[row.left.phases.length - 1]).slice());
    }
    if (row.right && !row.right.added) {
      cmpChange(row.right, { phases: lists, on: true });
    } else {
      cmp.added[row.key] = {
        key: row.key, source: row.left.source, name: row.left.name, add_id: row.left.add_id,
        mode: "", group: "", link: "", system: false, added: true, on: true, phases: lists, raw: ""
      };
    }
    cmp.showResult = false;
    cmpRepaint();
  }

  function cmpCanUse(view, row) {
    if (!view.right.recipe || !row.left || !row.left.phases || row.left.system) { return false; }
    if (!row.right) { return true; }
    if (row.right.system || row.right.shrunk || !row.right.phases) { return false; }
    return !row.right.on || JSON.stringify(row.left.phases) !== JSON.stringify(row.right.phases);
  }

  function cmpRepaint(tray) {
    if (!S.cmp) { return; }
    paintCmpRows();
    if (tray) {
      paintCmpTray(true);
    } else if (S.cmp.trayPaint) {
      S.cmp.trayPaint();
    }
    paintCmpFoot();
    paintCmpMedia(S.compareView);
  }

  /* The selected steps', or the one strength's, slider, number and -/+:
     the editor's own control. */
  function paintCmpTray(force) {
    var cmp = S.cmp;
    var tray = cmp.parts.tray;
    var target = cmp.target;
    var entry = target ? cmpCurrent(target.key) : null;
    var trayKey = entry ? entry.key + "#" + target.phase + "#" + (cmp.picked[entry.key + "#" + target.phase] || []).join(".") : "";
    if (!force && trayKey && trayKey === cmp.trayKey && cmp.trayPaint) {
      cmp.trayPaint();
      return;
    }
    cmp.trayKey = trayKey;
    tray.innerHTML = "";
    cmp.trayPaint = null;
    if (!entry || !entry.phases || entry.system) {
      cmp.target = null;
      tray.hidden = true;
      return;
    }
    tray.hidden = false;
    var phase = target.phase;
    var list = entry.phases[phase] || [];
    var perStep = list.length > 1;
    var head = document.createElement("div");
    head.className = "lb-cmp-tray-head";
    var what = document.createElement("span");
    what.className = "lb-cmp-tray-what";
    what.appendChild(document.createElement("strong")).textContent = cmpName(entry);
    var count = S.compareView.right.recipe ? S.compareView.right.recipe.phases : 1;
    var described = span("lb-muted");
    what.appendChild(document.createTextNode(" "));
    what.appendChild(described);
    head.appendChild(what);
    head.appendChild(makeButton("Done", "lb-btn lb-cmp-done", function () {
      cmp.target = null;
      paintCmpTray(true);
    }, "Close the tray"));
    tray.appendChild(head);

    var valuesNow = function () {
      var current = cmpCurrent(entry.key);
      if (!current || !current.phases) { return []; }
      var now = current.phases[phase] || [];
      return cmpTargets(current, phase).filter(function (step) { return step < now.length; })
        .map(function (step) { return now[step]; });
    };
    var describe = function () {
      var picks = cmpTargets(entry, phase);
      described.textContent = (count > 1 ? "P" + (phase + 1) + ", " : "") + (perStep
        ? (!picks.length ? "tap steps to select them"
          : picks.length === 1 ? "step " + (picks[0] + 1) : picks.length + " steps")
        : "one strength");
    };
    var values = valuesNow();
    var range = rangeNote();
    var weight = buildWeightLine({
      value: values.length ? values[0] : 0,
      label: cmpName(entry) + " on the right",
      commit: function (value) {
        cmpSetValues(entry.key, phase, value);
        range.paint([value]);
      },
      nudge: function (delta) { cmpNudge(entry, phase, delta); },
      settle: function () {},
      disabled: perStep && !values.length
    });
    weight.node.classList.add("lb-cmp-weight");
    tray.appendChild(weight.node);
    tray.appendChild(range.node);
    cmp.trayPaint = function () {
      var now = valuesNow();
      describe();
      if (!now.length) { return; }
      if (now.every(function (value) { return value === now[0]; })) { weight.paint(now[0]); } else { weight.mixed(now[0]); }
      range.paint(now);
    };
    if (!values.length) {
      weight.number.value = "";
      weight.number.placeholder = "–";
    }
    cmp.trayPaint();
  }

  function paintCmpLegend(view) {
    var legend = S.cmp.parts.legend;
    legend.innerHTML = "";
    var run = function (recipe) {
      if (!recipe) { return ""; }
      var steps = recipe.steps.length ? recipe.steps.join(" + ") + " steps"
        : (recipe.total_steps ? recipe.total_steps + " steps" : "");
      return [steps, recipe.phases > 1 ? recipe.phases + " phases" : "One Phase"].filter(Boolean).join(", ");
    };
    var left = run(view.left.recipe);
    var right = run(view.right.recipe);
    var text = left && right ? (left === right ? "Both " + left : "Left: " + left + " · Right: " + right)
      : (left || right);
    if (view.left.recipe && view.right.recipe && view.left.model_type && view.right.model_type &&
        view.left.model_type !== view.right.model_type) {
      text += " · different models";
    }
    if (text) { legend.appendChild(span("lb-cmp-run", text)); }
    legend.appendChild(span("lb-cmp-key lb-c-more", "▲ more weight"));
    legend.appendChild(span("lb-cmp-key lb-c-less", "▼ less weight"));
    legend.appendChild(span("lb-cmp-key lb-c-same", "grey: the same"));
  }

  function paintCmpFoot() {
    var cmp = S.cmp;
    var view = S.compareView;
    var parts = cmp.parts;
    var edits = cmpEdits();
    var recipe = view.right.recipe;
    var result = view.result;
    var text;
    var warn = false;
    if (cmp.showResult) {
      // What Apply did, once its answer is in.
      if (result && result.ticket === cmp.ticket) {
        text = result.text;
        warn = !!result.warn;
      } else {
        text = "Applying\u2026";
      }
    } else if (edits) {
      text = plural(edits, "LoRA", "LoRAs") + " edited";
    } else {
      text = recipe ? "Edit the right side, then apply it" : "The right side has no settings";
    }
    parts.status.textContent = text;
    parts.status.classList.toggle("lb-warn", warn);
    parts.reset.disabled = !edits;
    parts.apply.disabled = !recipe;
    if (!recipe) { cmp.applying = false; }
    parts.apply.setAttribute("aria-expanded", cmp.applying ? "true" : "false");
    parts.choices.hidden = !cmp.applying;
    var prompt = cmpPrompt(view, "right");
    var noPrompt = !prompt ? "The right side has no prompt"
      : (view.prompt_writable === false ? "This WanGP build does not let the panel set the prompt" : "");
    var buttons = parts.choiceButtons;
    buttons.loras.disabled = !recipe;
    buttons.prompt.disabled = !!noPrompt;
    buttons.both.disabled = !!noPrompt || !recipe;
    buttons.prompt.title = noPrompt || "Only its prompt";
    buttons.both.title = noPrompt || "Its prompt and its LoRA values";
  }

  /* ----------------------------------------------------------- shrink */

  /* Shrink bakes the stack down into as few files as run the same: one for
     everything at one strength, each baked in at its strength, and one per
     schedule several LoRAs share. The plan comes from the plugin -- it reads
     the files -- and nothing changes until Shrink is pressed. */
  function openShrinkDialog() {
    var body = document.createElement("div");
    body.appendChild(paragraph("Working out what can be baked together…", "lb-muted"));
    S.shrinkDialog = openDialog("Shrink the stack", body, [{ label: "Cancel" }]);
    send({ type: "shrink_plan" });
  }

  function onShrinkPlan(plan) {
    var dialog = S.shrinkDialog;
    if (!dialog || S.dialog !== dialog.overlay) { return; }
    renderShrinkPlan(dialog, plan);
  }

  function unshrinkButton(row) {
    var button = makeButton("Unshrink", "lb-btn lb-unshrink", function () {
      send({ type: "unshrink", group: row.group });
    }, "Load these LoRAs separately again, each at the strength it had");
    return button;
  }

  function shrinkName(piece) {
    var item = S.byId[piece.source];
    return item ? displayName(item) : (piece.name || piece.source);
  }

  function shrinkWhat(bundle) {
    if (bundle.kind === "flat") { return bundle.phased ? "One strength in each phase" : "At one strength"; }
    return bundle.phased ? "Sharing a schedule, a file per phase" : "Sharing a schedule";
  }

  /* How many files a bundle becomes: one, or one per phase. */
  function shrinkFiles(bundle) {
    return Math.max(1, (bundle.files || []).length);
  }

  /* What a LoRA brings to its file: one strength, or phase by phase. */
  function shrinkStrength(bundle, piece) {
    var weights = piece.weights || [];
    if (bundle.phased) {
      return weights.map(function (value, index) { return phaseName(index).toLowerCase() + " " + fmt(value); }).join(", ");
    }
    return bundle.kind === "flat" ? "at " + fmt(piece.weight !== undefined ? piece.weight : (weights[0] || 1)) : "";
  }

  /* How many files a bundle becomes, in words. */
  function shrinkFileText(bundle) {
    if (!bundle.phased) { return "1 file"; }
    if (shrinkFiles(bundle) > 1) { return plural(shrinkFiles(bundle), "file", "files") + ", one per phase"; }
    return "1 file, " + phaseName(((bundle.files || [])[0] || { phase: 1 }).phase - 1).toLowerCase() + " only";
  }

  function renderShrinkPlan(dialog, plan) {
    var body = dialog.body;
    body.innerHTML = "";
    if (plan.error) {
      body.appendChild(paragraph(plan.error));
      dialog.setActions([{ label: "Close", primary: true }]);
      return;
    }
    var bundles = plan.bundles || [];
    var kept = plan.kept || [];
    var loras = bundles.reduce(function (sum, bundle) { return sum + bundle.loras; }, 0);
    var made = bundles.reduce(function (sum, bundle) { return sum + shrinkFiles(bundle); }, 0);
    var phased = bundles.some(function (bundle) { return bundle.phased; });
    // The level picked here survives the plan being asked for again.
    var pick = dialog.shrinkPick || levelKey(plan.size) || S.compression || "low";
    var found = {};
    var heads = [];
    var rows = {};
    var leadText = null;
    var progress = null;
    var matched = null;
    var more = null;
    if (!bundles.length) {
      body.appendChild(paragraph("Nothing to shrink: no two LoRAs run at one strength, or share a schedule."));
    } else {
      var lead = paragraph("", "lb-shrink-lead");
      lead.appendChild(document.createElement("strong")).textContent =
        plural(loras, "LoRA", "LoRAs") + " into " + plural(made, "file", "files");
      leadText = lead.appendChild(document.createTextNode(""));
      body.appendChild(lead);
      body.appendChild(paragraph("LoRAs at one strength are baked in at that strength, and their file runs at 1. " +
        "LoRAs that share a schedule are baked in at 1, and their file runs the schedule. Each file is the smallest " +
        "that keeps the share you pick of its LoRAs' combined change: every layer gets the rank that keeps the " +
        "most of it per byte.", "lb-fine"));
      if (phased) {
        body.appendChild(paragraph("Where LoRAs' strengths differ from phase to phase, each phase gets a file of its " +
          "own, baked at that phase's strengths. A phase's file runs in that phase only (at 0 in every other), so " +
          "no phase's file can apply in another phase, and the LoRAs need not match phase for phase.", "lb-fine"));
      }

      var levels = document.createElement("section");
      levels.className = "lb-shrink-levels";
      levels.appendChild(paragraph("", "lb-shrink-levels-head")).appendChild(document.createElement("strong"))
        .textContent = "Compression";
      progress = levels.appendChild(paragraph(measureNote(null), "lb-muted lb-measure"));
      var options = document.createElement("div");
      options.className = "lb-opts";
      options.setAttribute("role", "radiogroup");
      options.setAttribute("aria-label", "Compression");
      (S.levels || []).forEach(function (level) {
        var option = optionRow("lb-shrink-pick", level.key, level.key === pick, level.label, "Measuring…", [],
          function () {
            pick = level.key;
            dialog.shrinkPick = pick;
            repaint();
          });
        option.dataset.level = level.key;
        rows[level.key] = option;
        options.appendChild(option);
      });
      levels.appendChild(options);
      matched = levels.appendChild(paragraph("", "lb-fine lb-matched"));
      matched.hidden = true;
      more = levels.appendChild(paragraph("", "lb-fine lb-shrink-more"));
      more.hidden = true;
      body.appendChild(levels);

      bundles.forEach(function (bundle) {
        var box = document.createElement("section");
        box.className = "lb-shrink-file";
        var head = document.createElement("div");
        head.className = "lb-shrink-head";
        head.appendChild(document.createElement("strong")).textContent = shrinkWhat(bundle);
        heads.push(head.appendChild(span("lb-muted lb-shrink-size", "")));
        box.appendChild(head);
        if (bundle.phased) {
          (bundle.files || []).forEach(function (file) {
            var runs = paragraph("", "lb-shrink-runs lb-shrink-phase");
            runs.appendChild(document.createTextNode(phaseName(file.phase - 1) + "'s file runs "));
            runs.appendChild(codeText(file.token));
            runs.appendChild(span("lb-muted", " · " + phaseName(file.phase - 1).toLowerCase() + " only"));
            box.appendChild(runs);
          });
        } else if (bundle.kind !== "flat") {
          var runs = paragraph("", "lb-shrink-runs");
          runs.appendChild(document.createTextNode("Runs "));
          runs.appendChild(codeText(bundle.token));
          box.appendChild(runs);
        }
        var list = document.createElement("ul");
        list.className = "lb-shrink-list";
        (bundle.members || []).forEach(function (piece) {
          var item = document.createElement("li");
          item.appendChild(span("lb-shrink-name", shrinkName(piece)));
          var mode = piece.mode && piece.mode !== "normal" ? (MODE_LABEL[piece.mode] || piece.mode) : "";
          var detail = [mode, shrinkStrength(bundle, piece)].filter(Boolean).join(" · ");
          if (detail) { item.appendChild(span("lb-shrink-detail", detail)); }
          list.appendChild(item);
        });
        box.appendChild(list);
        body.appendChild(box);
      });
    }

    /* The picked level in a measured set, or null while it is measured. */
    function chosen(name) {
      var set = found[name];
      if (!set || set.state !== "done") { return null; }
      return (set.levels || []).filter(function (level) { return level.key === pick; })[0] || null;
    }

    function repaint() {
      if (!bundles.length) { return; }
      var all = found.all && found.all.state === "done" ? found.all : null;
      var level = chosen("all");
      var now = all ? all.exact.bytes : 0;
      leadText.textContent = " · WanGP loads " + plural(plan.files_after, "file", "files") + " instead of " +
        plan.files_before + (level ? ", about " + megabytes(level.bytes) + " of LoRA weights instead of " +
        megabytes(now) : "") + ".";
      (S.levels || []).forEach(function (entry) {
        var option = rows[entry.key];
        var measured = all ? (all.levels || []).filter(function (item) { return item.key === entry.key; })[0] : null;
        if (!option) { return; }
        setOption(option, entry.label + (measured ? " · keeps " + keptShare(measured.kept) : ""),
          measured ? savesText(measured.bytes, now) : "Measuring…", measured ? [megabytes(measured.bytes)] : []);
      });
      if (all) {
        matched.textContent = "Matching the highest-rank LoRA in every layer, as Shrink did before: keeps " +
          keptShare(all.matched.kept) + ", " + megabytes(all.matched.bytes) + ".";
        matched.hidden = false;
      }
      more.hidden = !(level && level.bytes > now);
      more.textContent = "At this level the files take more memory than the LoRAs they replace" +
        (phased ? " (a file per phase holds every LoRA once per phase)" : "") + ". Each step still runs one file " +
        "where it ran several.";
      bundles.forEach(function (bundle, index) {
        var mine = chosen("b" + index);
        heads[index].textContent = plural(bundle.loras, "LoRA", "LoRAs") + " → " + shrinkFileText(bundle) +
          (mine ? " · keeps " + keptShare(mine.kept) + " · " + megabytes(mine.bytes) : "");
      });
    }

    if (kept.length) {
      var rest = document.createElement("details");
      rest.className = "lb-shrink-kept";
      if (!bundles.length) { rest.open = true; }
      rest.appendChild(document.createElement("summary")).textContent =
        plural(kept.length, "LoRA stays", "LoRAs stay") + " as " + (kept.length === 1 ? "it is" : "they are");
      var reasons = document.createElement("ul");
      reasons.className = "lb-shrink-list";
      kept.forEach(function (piece) {
        var item = document.createElement("li");
        item.appendChild(span("lb-shrink-name", shrinkName(piece)));
        item.appendChild(span("lb-shrink-detail", piece.reason || ""));
        reasons.appendChild(item);
      });
      rest.appendChild(reasons);
      body.appendChild(rest);
    }
    if (bundles.length) {
      body.appendChild(paragraph("The originals stay where they are. Each shrunk file is built in the background; " +
        "until it is, WanGP reports it missing if you generate. Unshrink, on each shrunk row, loads the LoRAs " +
        "separately again.", "lb-fine"));
      repaint();
      var sets = { all: [] };
      bundles.forEach(function (bundle, index) {
        var keys = (bundle.files || []).map(function (file) { return file.measure; }).filter(Boolean);
        sets["b" + index] = keys;
        sets.all = sets.all.concat(keys);
      });
      watchMeasures(dialog, sets, function (measured) {
        found = measured;
        progress.textContent = measureNote(measured.all);
        progress.hidden = !!measured.all && measured.all.state === "done";
        repaint();
      }, function () { send({ type: "shrink_plan" }); });
      dialog.setActions([
        { label: "Cancel" },
        { label: "Shrink " + plural(loras, "LoRA", "LoRAs"), primary: true, run: function () {
          var level = levelFor(pick);
          // The level picked is the one Shrink and Bake use from now on.
          send({ type: "batch", actions: [{ type: "compression", value: pick },
            { type: "shrink", quality: level ? level.quality : undefined }] });
        } }
      ]);
      var go = dialog.overlay.querySelector(".lb-dialog-foot .lb-primary");
      if (go) { go.focus(); }
    } else {
      dialog.setActions([{ label: "Close", primary: true }]);
    }
  }

  /* --------------------------------------------------------- inspect */

  /* A near-full-screen view of the Civitai catalogue the enrichment script
     wrote beside the LoRA: description, trigger words, and the media gallery
     with the prompt that produced each item. Media is fetched one item at a
     time so opening the view is instant even for a large gallery. */
  function openInspect(id) {
    closeMenu();
    closeInspect();

    var overlay = document.createElement("div");
    overlay.className = "lb-modal-overlay " + NS;
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-modal", "true");
    overlay.innerHTML =
      '<div class="lb-modal">' +
        '<div class="lb-modal-head">' +
          '<div class="lb-modal-title" data-lb="title">Loading...</div>' +
          '<button type="button" class="lb-btn lb-icon" data-lb="close" aria-label="Close">\u00D7</button>' +
        '</div>' +
        '<div class="lb-modal-body">' +
          '<div class="lb-modal-side" data-lb="side"></div>' +
          '<div class="lb-modal-media" data-lb="media"></div>' +
        '</div>' +
      '</div>';
    document.body.appendChild(overlay);
    S.modal = overlay;

    overlay.querySelector('[data-lb="close"]').addEventListener("click", closeInspect);
    overlay.addEventListener("click", function (event) {
      if (event.target === overlay) { closeInspect(); }
    });
    document.addEventListener("keydown", onInspectKey);

    requestMedia({ kind: "inspect", id: id }, function (detail) {
      if (S.modal !== overlay) { return; }
      renderInspect(overlay, id, detail);
    });
  }

  function onInspectKey(event) {
    if (event.key === "Escape") { closeInspect(); }
  }

  function closeInspect() {
    if (!S.modal) { return; }
    document.removeEventListener("keydown", onInspectKey);
    releaseVideos(S.modal);
    S.modal.remove();
    S.modal = null;
  }

  function renderInspect(overlay, id, detail) {
    var title = overlay.querySelector('[data-lb="title"]');
    var side = overlay.querySelector('[data-lb="side"]');
    var media = overlay.querySelector('[data-lb="media"]');

    side.innerHTML = "";
    releaseVideos(media);
    media.innerHTML = "";

    // A hard error means the LoRA itself could not be resolved, so there is
    // nothing to fetch for either.
    if (!detail || detail.error) {
      title.textContent = (S.byId[id] || {}).name || id;
      side.textContent = (detail && detail.error) || "This LoRA could not be read.";
      return;
    }

    title.textContent = detail.civitai_name || detail.name || id;

    side.appendChild(inspectFacts(detail));
    side.appendChild(fetchSection(overlay, id, detail));
    if ((detail.trained_words || []).length) {
      side.appendChild(inspectWords(detail.trained_words));
    }
    if (detail.description) {
      side.appendChild(inspectBlock("Description", detail.description));
    }
    if (detail.version_description) {
      side.appendChild(inspectBlock("Version notes", detail.version_description));
    }

    if (!(detail.media || []).length) {
      var empty = document.createElement("div");
      empty.className = "lb-empty";
      empty.textContent = detail.has_catalogue
        ? "No media has been downloaded for this LoRA."
        : "No catalogue folder yet. Fetch from Civitai to build one.";
      media.appendChild(empty);
      return;
    }
    detail.media.forEach(function (item) {
      media.appendChild(inspectMediaCard(id, item));
    });
  }

  /* Fetching identifies the LoRA by the SHA-256 of the file itself, so it works
     for any model family Civitai knows -- there is nothing model-specific to
     configure. It can take a while on a LoRA with ten videos, so the request
     gets its own generous timeout and the button reports progress in place. */
  function fetchNote(detail) {
    if (!detail.has_catalogue) { return "Looks this file up on Civitai by its checksum."; }
    var missing = detail.missing || [];
    if (missing.length) {
      // A catalogue with pictures but no prompts still reads as finished
      // otherwise, so name what is actually absent.
      return "Missing: " + missing.join(", ") + ". Fetching adds it.";
    }
    return "This catalogue is complete. Fetching refreshes it.";
  }

  function fetchSection(overlay, id, detail) {
    var section = document.createElement("div");
    section.className = "lb-modal-section lb-fetch";

    var button = document.createElement("button");
    button.type = "button";
    button.className = "lb-btn lb-fetch-btn";
    button.textContent = detail.has_catalogue
      ? "Update from Civitai"
      : "Fetch info from Civitai";
    section.appendChild(button);

    var note = document.createElement("div");
    note.className = "lb-fetch-note";
    note.textContent = detail.note || fetchNote(detail);
    section.appendChild(note);

    button.addEventListener("click", function () {
      if (button.disabled) { return; }
      button.disabled = true;
      button.textContent = "Fetching from Civitai...";
      note.textContent = "This can take a while for a LoRA with several videos.";

      requestMedia({ kind: "fetch", id: id }, function (response) {
        if (S.modal !== overlay) { return; }
        if (!response) {
          button.disabled = false;
          button.textContent = "Fetch info from Civitai";
          note.textContent = "The fetch did not finish in time. It may still be running.";
          return;
        }
        if (!response.ok) {
          button.disabled = false;
          button.textContent = "Try again";
          note.textContent = response.message || response.error || "The fetch failed.";
          return;
        }
        // A new preview and a new Civitai name only reach the grid on the next
        // payload, and the thumbnail for this tile was cached as "none".
        delete S.thumbs[id];
        delete S.requested[id];
        send({ type: "ready" });
        // Carry the outcome into the rebuilt panel; the note line is the only
        // place it would otherwise be visible.
        response.note = response.message || "";
        renderInspect(overlay, id, response);
        // Ten minutes: a LoRA with ten videos is a real download. The bridge is
        // serialised, so nothing else is answered until this returns.
      }, 600000);
    });

    return section;
  }

  function inspectFacts(detail) {
    var wrap = document.createElement("div");
    wrap.className = "lb-modal-facts";
    [["File", detail.name], ["Version", detail.version_name],
     ["Creator", detail.creator], ["Base model", detail.base_model]]
      .forEach(function (pair) {
        if (!pair[1]) { return; }
        var row = document.createElement("div");
        var key = document.createElement("span");
        key.className = "lb-fact-key";
        key.textContent = pair[0];
        var value = document.createElement("span");
        value.textContent = pair[1];
        row.appendChild(key);
        row.appendChild(value);
        wrap.appendChild(row);
      });

    if (detail.civitai_url) {
      var link = document.createElement("a");
      link.className = "lb-modal-link";
      link.href = detail.civitai_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = "Open on Civitai";
      wrap.appendChild(link);
    }
    return wrap;
  }

  function inspectWords(words) {
    var section = document.createElement("div");
    section.className = "lb-modal-section";

    var head = document.createElement("div");
    head.className = "lb-modal-section-head";
    head.appendChild(sectionTitle("Trigger words"));
    head.appendChild(copyButton(words.join(", "), "Copy all"));
    section.appendChild(head);

    var list = document.createElement("div");
    list.className = "lb-words";
    words.forEach(function (word) {
      var chip = document.createElement("button");
      chip.type = "button";
      chip.className = "lb-word";
      chip.textContent = word;
      chip.title = "Copy \"" + word + "\"";
      chip.addEventListener("click", function () { copyText(word); });
      list.appendChild(chip);
    });
    section.appendChild(list);
    return section;
  }

  function inspectBlock(label, text) {
    var section = document.createElement("div");
    section.className = "lb-modal-section";
    var head = document.createElement("div");
    head.className = "lb-modal-section-head";
    head.appendChild(sectionTitle(label));
    head.appendChild(copyButton(text, "Copy"));
    section.appendChild(head);

    var body = document.createElement("div");
    body.className = "lb-modal-text";
    body.textContent = text;          // never innerHTML: this is remote content
    section.appendChild(body);
    return section;
  }

  function sectionTitle(label) {
    var node = document.createElement("div");
    node.className = "lb-modal-section-title";
    node.textContent = label;
    return node;
  }

  function copyButton(text, label) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "lb-btn lb-copy";
    button.textContent = label;
    button.addEventListener("click", function () {
      copyText(text);
      var previous = button.textContent;
      button.textContent = "Copied";
      setTimeout(function () { button.textContent = previous; }, 1200);
    });
    return button;
  }

  function inspectMediaCard(id, item) {
    var card = document.createElement("figure");
    card.className = "lb-media-card";

    var frame = document.createElement("div");
    frame.className = "lb-media-frame";
    var spinner = document.createElement("div");
    spinner.className = "lb-media-loading";
    spinner.textContent = item.kind === "video" ? "Loading video..." : "Loading...";
    frame.appendChild(spinner);
    card.appendChild(frame);

    if (item.prompt || item.negative_prompt) {
      card.appendChild(mediaPrompt("Prompt", item.prompt));
      if (item.negative_prompt) {
        card.appendChild(mediaPrompt("Negative", item.negative_prompt));
      }
    }

    function say(text) {
      var line = document.createElement("div");
      line.className = "lb-media-loading";
      line.textContent = text;
      return line;
    }

    function badge(reply) {
      var old = frame.querySelector(".lb-media-badge");
      if (old) { old.remove(); }
      if (reply && reply.converted) {
        var mark = span("lb-media-badge", "Converted");
        mark.title = reply.note || "";
        frame.appendChild(mark);
      }
    }

    var request = { kind: "media", id: id, index: item.index };
    requestMedia(request, function (response) {
      if (!document.body.contains(card)) { return; }
      frame.innerHTML = "";
      if (!response || !response.data) {
        frame.appendChild(say((response && response.error) || "Unavailable"));
        return;
      }
      if (response.media_kind === "video") {
        var video = document.createElement("video");
        video.controls = true;
        video.loop = true;
        video.muted = true;
        video.playsInline = true;
        var waiting = null;
        playVideoReply(video, response, request, {
          wait: function () {
            video.hidden = true;
            waiting = frame.appendChild(say("Converting this video so your browser can play it..."));
          },
          ready: function (reply) {
            if (waiting) { waiting.remove(); }
            video.hidden = false;
            badge(reply);
          },
          fail: function (message) {
            releaseVideo(video);
            frame.innerHTML = "";
            frame.appendChild(say(message));
          }
        });
        frame.appendChild(video);
        badge(response);
      } else {
        var image = document.createElement("img");
        image.loading = "lazy";
        image.alt = item.prompt || "";
        image.src = response.data;
        frame.appendChild(image);
      }
    }, item.kind === "video" ? VIDEO_WAIT : undefined);
    return card;
  }

  function mediaPrompt(label, text) {
    if (!text) { return document.createElement("span"); }
    var block = document.createElement("figcaption");
    block.className = "lb-media-prompt";

    var head = document.createElement("div");
    head.className = "lb-modal-section-head";
    head.appendChild(sectionTitle(label));
    head.appendChild(copyButton(text, "Copy"));
    block.appendChild(head);

    var body = document.createElement("div");
    body.className = "lb-modal-text lb-prompt-text";
    body.textContent = text;
    block.appendChild(body);
    return block;
  }

  /* ---------------------------------------------------------- payload */

  function apply(json) {
    try {
      applyPayload(json);
    } catch (error) {
      // Any render failure must hand the native controls back rather than
      // stranding the user with neither UI.
      console.error("[LoRA Browser] render failed", error);
      S.ready = false;
      hideNative(false);
      setStatus("LoRA Browser could not render; native controls restored.", true);
    }
  }

  function applyPayload(json) {
    if (!json) { return; }
    var payload;
    try { payload = JSON.parse(json); } catch (error) {
      console.error("[LoRA Browser] bad payload", error);
      return;
    }
    if (payload.error) {
      setStatus(payload.error, true);
      hideNative(false);
      S.ready = false;
      return;
    }
    if (!mount()) { return; }
    // The answer to a paste is about the paste, even when a newer payload
    // overtook the one carrying it.
    if (payload.paste_report) { onPasteReport(payload.paste_report); }
    if (payload.levels) { S.levels = payload.levels; }
    if (payload.compression) { S.compression = payload.compression; }
    if (payload.shrink_plan) { onShrinkPlan(payload.shrink_plan); }
    if (payload.bake_plan) { onBakePlan(payload.bake_plan); }
    // Ignore a stale async response that lost the race with a newer sync.
    if (payload.revision !== undefined && payload.revision < S.revision) { return; }

    var previousModel = S.modelKey;
    S.revision = payload.revision || 0;
    S.modelKey = payload.model_key || "";
    S.phases = payload.phases || { capacity: 1, effective: 1 };
    S.phaseLabels = payload.phase_labels || ["Strength"];
    S.items = payload.items || [];
    var previousRows = S.rows || [];
    S.rows = payload.active || [];
    carryRowState(previousRows, S.rows);
    S.triggers = payload.triggers || [];
    S.profiles = payload.profiles || [];
    S.profilesIncomplete = payload.profiles_incomplete || [];
    S.activeProfile = payload.active_profile || "";
    S.canDisableAll = !!payload.can_disable_all;
    S.canEnableAll = !!payload.can_enable_all;
    S.canShrink = payload.can_shrink !== false;
    S.stackText = payload.stack_text || "";
    S.signature = payload.signature || "";
    S.sliderMin = payload.slider_min !== undefined ? payload.slider_min : 0;
    S.sliderMax = payload.slider_max !== undefined ? payload.slider_max : 1;
    S.sliderStep = payload.slider_step || 0.05;
    S.nudgeStep = payload.nudge_step || 0.01;
    S.valueMin = payload.value_min !== undefined ? payload.value_min : -10;
    S.valueMax = payload.value_max !== undefined ? payload.value_max : 10;
    S.valueDecimals = payload.value_decimals || 4;
    S.steps = payload.steps || 0;
    S.phaseSteps = payload.phase_steps || [];
    S.schedulingEnabled = payload.scheduling_enabled !== false;
    S.schedulingDisabledReason = payload.scheduling_disabled_reason || "";
    S.defaultProfile = payload.default_profile || "";
    S.civitaiKeySet = !!payload.civitai_key_set;
    if (payload.sort_mode) { S.sortMode = payload.sort_mode; }
    S.ltx = payload.ltx || null;
    if (S.ltx) {
      var told = S.ltx.filter || "all";
      // A payload from before a click on the filter does not undo it.
      if (!S.ltxPending || told === S.ltxPending) {
        S.ltxFilter = told;
        S.ltxPending = "";
      }
    }
    if (payload.name_mode) { S.nameMode = payload.name_mode; }
    // The view is the panel's own from here on: a payload overtaken by a click
    // on List or Cards must not flip it back.
    if (!S.ready && payload.stack_view) { S.view = payload.stack_view === "cards" ? "cards" : "list"; }
    S.avSupported = !!payload.av_supported;
    S.builds = payload.builds || null;
    S.built = payload.built || { count: 0, bytes: 0 };

    if (previousModel && previousModel !== S.modelKey) {
      // The model changed: previews and per-LoRA UI state no longer apply.
      S.thumbs = {};
      S.requested = {};
      S.pendingThumbs = [];
      S.linked = {};
      S.selectedPhaseById = {};
      S.pickedSteps = {};
      S.fullKey = "";
      S.playingTile = null;
      S.openRow = "";
      S.selected = {};
      closeInspect();
      closeSheet();
      closeDialog();
    }

    S.byId = {};
    S.items.forEach(function (item) { S.byId[item.id] = item; });
    S.rows.forEach(function (row) {
      tracksOf(row).forEach(function (track) {
        if (S.linked[track.id] === undefined && track.linked) { S.linked[track.id] = true; }
      });
    });

    if (payload.zoom_px && !S.ready) { S.applyZoom(payload.zoom_px, false); }
    else { S.applyZoom(S.zoomPx, false); }

    // A payload is the answer to whatever was in flight. Once nothing is left
    // queued, WanGP's value is the truth again and local intent is dropped;
    // while edits are still outstanding they keep winning, so a value the user
    // has just set does not flicker back to the one before it.
    if (settleSync()) { S.localValues = {}; }

    // The step counter moved: bring every phase's steps to the new count before
    // anything is drawn from it. Python decides what that means per schedule
    // and answers with a payload where nothing is out of sync any more, so this
    // settles after one round rather than looping.
    if (payload.schedules_out_of_sync && !S.inFlight && !S.dragging) {
      send({ type: "schedule_resync" });
    }

    renderHeader();
    renderGrid();
    // Not forced: the row key knows when structure changed, and rebuilding on a
    // value-only payload would take focus out of a field being typed into.
    renderRows();
    paintTriggers(true);
    // The compare view follows the payload while it is open; one the panel
    // does not know about (a reload) is closed on the other side too.
    S.compareView = payload.compare || null;
    if (S.cmp) {
      paintCompare();
    } else if (S.compareView) {
      send({ type: "compare_close" });
    }
    paintBulk();
    paintBuildBar();
    paintBuiltLink();
    pollBuildsSoon();
    setStatus(payload.status || "Synced to WanGP state", !!payload.status_warn);
    maybeApplyDefaultProfile();

    if (!S.ready) {
      S.ready = true;
      el.root.dataset.ready = "true";
      console.log("[LoRA Browser] ready: " + S.items.length + " LoRAs, " + S.rows.length + " active");
      // Only now is it safe to take the native controls out of the layout.
      hideNative(true);
      send({ type: "ready" });
    }
  }

  function renderHeader() {
    // A switched-off LoRA is listed but not applied, so it is not "active";
    // a group's row counts each LoRA in it.
    var loras = function (row) { return row.kind === "group" ? (row.members || []).length || 1 : 1; };
    var activeCount = 0;
    var offCount = 0;
    S.rows.forEach(function (row) {
      if (isOn(row)) { activeCount += loras(row); } else { offCount += loras(row); }
    });
    el.count.textContent = activeCount === 1 ? "1 active" : activeCount + " active";
    el.phase.textContent = S.phases.effective > 1 ? S.phases.effective + " phases" : "One phase";
    el.activeTitle.textContent = "Active LoRAs (" + activeCount + ")" + (offCount ? " \u00B7 " + offCount + " off" : "");
    el.disableAll.disabled = !S.canDisableAll;
    el.enableAll.disabled = !S.canEnableAll;
    el.shrink.disabled = !S.canShrink;
    el.shrink.title = S.canShrink
      ? "Bake the stack down into as few files as run the same, so it takes less memory"
      : "The stack is already shrunk: unshrink it before shrinking again";
    el.viewSwitch.querySelectorAll("button").forEach(function (button) {
      button.setAttribute("aria-checked", button.dataset.view === S.view ? "true" : "false");
    });
    el.select.setAttribute("aria-pressed", S.selecting ? "true" : "false");
    el.select.classList.toggle("lb-on", S.selecting);
    el.select.disabled = !S.rows.length && !S.selecting;
    el.av.hidden = !S.avSupported;
    paintCollapseAll();
    paintPaste();

    el.sort.value = S.sortMode;
    paintLtx();
    el.naming.setAttribute("aria-pressed", S.nameMode === "civitai" ? "true" : "false");
    el.naming.title = S.nameMode === "civitai"
      ? "Showing Civitai names - click for filenames"
      : "Showing filenames - click for Civitai names";

    var current = S.activeProfile || "";
    el.profiles.innerHTML = "";
    var blank = document.createElement("option");
    blank.value = "";
    blank.textContent = S.profiles.length ? "Stack profiles..." : "No stack profiles";
    el.profiles.appendChild(blank);
    S.profiles.forEach(function (name) {
      var option = document.createElement("option");
      option.value = name;
      // The default for this model is marked so the dropdown alone tells you,
      // and so is a profile this model cannot supply every LoRA for -- it can
      // still be recalled, it just arrives short.
      var label = name;
      if (name === S.defaultProfile) { label += "  \u2605"; }
      if (S.profilesIncomplete.indexOf(name) !== -1) {
        label += "  \u26A0";
        option.title = "Some LoRAs in this profile are not available here";
      }
      option.textContent = label;
      el.profiles.appendChild(option);
    });
    el.profiles.value = current;
  }

  /* A default profile is applied only when arriving at a model with an empty
     stack, so it can never overwrite LoRAs that a preset or an import just
     put in place. */
  function maybeApplyDefaultProfile() {
    if (!S.defaultProfile || S.rows.length) { return; }
    if (S.autoDefaultApplied[S.modelKey]) { return; }
    S.autoDefaultApplied[S.modelKey] = true;
    setStatus("Applying default profile '" + S.defaultProfile + "'...");
    send({ type: "profile_recall", name: S.defaultProfile });
  }

  /* ---------------------------------------------------------- triggers */

  /* The Triggers bar: each trigger word of the LoRAs that run, marked by
     whether WanGP's prompt has it, and a press on one that is missing puts it
     at the start of the prompt -- WanGP's own prompt box, written as if typed
     there, so Generate reads it and nothing else is touched. */

  //: WanGP's two prompt boxes: its prompt wizard's, and the plain one. Both
  //: forms WanGP builds (Generate and Edit) use the same ids.
  var PROMPT_IDS = ["wangp-prompt-wizard", "wangp-prompt-advanced"];
  var PROMPT_SELECTOR = '[id="wangp-prompt-wizard"], [id="wangp-prompt-advanced"]';

  /* The nearest ancestor of the panel that holds a prompt box: the form this
     panel is in, so the Edit form's panel writes the Edit form's prompt. */
  function promptHolder() {
    var root = el && el.root;
    for (var node = root ? root.parentElement : null; node; node = node.parentElement) {
      if (node.querySelector && node.querySelector(PROMPT_SELECTOR)) { return node; }
    }
    return null;
  }

  /* Whether Gradio has put the block out of the page: version 5 marks a
     hidden block (and its form) "hidden" and a hidden column "hide". */
  function hiddenUnder(node, top) {
    for (; node && node !== top; node = node.parentElement) {
      if (node.classList && (node.classList.contains("hidden") || node.classList.contains("hide"))) { return true; }
    }
    return false;
  }

  /* The box generation reads: the wizard's while WanGP's prompt wizard is on,
     the plain one otherwise; the plain one when neither can be told. */
  function promptBox() {
    var holder = promptHolder();
    if (!holder) { return null; }
    var plain = null;
    for (var i = 0; i < PROMPT_IDS.length; i += 1) {
      var block = holder.querySelector('[id="' + PROMPT_IDS[i] + '"]');
      var box = block ? block.querySelector("textarea") : null;
      if (!box) { continue; }
      if (!hiddenUnder(block, holder)) { return box; }
      if (PROMPT_IDS[i] === "wangp-prompt-advanced") { plain = box; }
    }
    return plain;
  }

  /* A line WanGP reads as a prompt: not empty, not a comment (#) and not one
     of its wizard's variable lines (!). Each such line is a prompt of its own. */
  function promptLine(line) {
    var trimmed = String(line || "").trim();
    return !!trimmed && trimmed.charAt(0) !== "#" && trimmed.charAt(0) !== "!";
  }

  function promptLines(value) {
    return String(value || "").replace(/\r/g, "").split("\n");
  }

  function escapePattern(value) { return String(value).replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }

  /* Whether a line holds the word as words of their own, whatever their case:
     "rain" is not in "rainslick". */
  function lineHas(line, word) {
    return new RegExp("(^|[^0-9A-Za-z_])" + escapePattern(word) + "(?=$|[^0-9A-Za-z_])", "i").test(line);
  }

  /* "present" in every prompt line, "partial" in some, "missing" in none. */
  function triggerState(value, word) {
    var lines = promptLines(value).filter(promptLine);
    var held = lines.filter(function (line) { return lineHas(line, word); }).length;
    if (!lines.length || !held) { return "missing"; }
    return held === lines.length ? "present" : "partial";
  }

  /* The prompt with the word at the start of every prompt line that lacks
     it: WanGP reads each line as a prompt, and a trigger leads its prompt.
     Comments and the wizard's variable lines are left as they are; a prompt
     with no line to put it in gets the word as a line of its own. */
  function withTrigger(value, word) {
    var any = false;
    var lines = promptLines(value).map(function (line) {
      if (!promptLine(line)) { return line; }
      any = true;
      if (lineHas(line, word)) { return line; }
      return word + ", " + line.replace(/^\s+/, "");
    });
    if (any) { return lines.join("\n"); }
    return String(value || "").trim() ? lines.concat([word]).join("\n") : word;
  }

  /* Written as a person's typing is: the value, then the input event Gradio
     listens for, so the component -- and the next Generate -- has it. */
  function writePrompt(box, value) {
    var setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(box), "value");
    if (setter && setter.set) { setter.set.call(box, value); } else { box.value = value; }
    box.dispatchEvent(new Event("input", { bubbles: true }));
  }

  function addTrigger(word) {
    var box = promptBox();
    if (!box) {
      setStatus("WanGP's prompt box was not found, so “" + word + "” was not added.", true);
      return false;
    }
    var before = box.value;
    var after = withTrigger(before, word);
    if (after === before) {
      setStatus("“" + word + "” is already in the prompt.");
    } else {
      writePrompt(box, after);
      setStatus("Put “" + word + "” at the start of the prompt.");
    }
    paintTriggers(true);
    return after !== before;
  }

  var TRIGGER_TITLES = {
    present: "In the prompt",
    partial: "In some of the prompt's lines - press to put it at the start of the others",
    missing: "Not in the prompt - press to put it at the start",
    unknown: "WanGP's prompt box was not found"
  };

  /* Drawn again only when the words, the prompt or the names changed:
     ``force`` after a payload, a look on the timer otherwise. */
  function paintTriggers(force) {
    if (!el || !el.triggers) { return; }
    var list = S.triggers || [];
    var box = list.length ? promptBox() : null;
    var value = box ? box.value : null;
    var key = JSON.stringify([value, S.nameMode]);
    if (!force && key === S.triggersKey) { return; }
    S.triggersKey = key;
    el.triggers.innerHTML = "";
    el.triggers.hidden = !list.length;
    if (!list.length) { return; }

    el.triggers.appendChild(span("lb-trig-label", "Triggers"));
    var missing = 0;
    list.forEach(function (lora) {
      var name = displayName(lora);
      (lora.words || []).forEach(function (word) {
        var state = box ? triggerState(value, word) : "unknown";
        var chip;
        if (state === "missing" || state === "partial") {
          missing += 1;
          chip = makeButton("", "lb-trig lb-trig-" + state, function () { addTrigger(word); });
          chip.setAttribute("aria-label", "Add " + word + " to the start of the prompt");
          chip.appendChild(span("lb-trig-add", "+"));
        } else {
          chip = span("lb-trig lb-trig-" + state);
          if (state === "present") { chip.appendChild(span("lb-trig-tick", "✓")); }
        }
        chip.insertBefore(span("lb-trig-word", word), chip.firstChild);
        chip.dataset.word = word;
        chip.dataset.lora = lora.id;
        chip.dataset.state = state;
        chip.title = TRIGGER_TITLES[state] + " · " + name;
        el.triggers.appendChild(chip);
      });
    });
    el.triggers.dataset.missing = String(missing);
  }

  /* --------------------------------------------------------- diagnose */

  /* Everything needed to tell "panel never built" from "panel built but is
     not on screen" apart, without the user having to paste a script. */
  function diagnose() {
    var root = byId(IDS.root);
    var report = {
      instance: INSTANCE,
      ready: S.ready,
      mounted: S.mounted,
      items: S.items.length,
      activeRows: S.rows.length,
      forceNative: S.forceNative,
      layoutBroken: S.layoutBroken,
      root: null,
      chain: [],
      firstHidden: null,
      nativeControls: []
    };
    if (root) {
      var rect = root.getBoundingClientRect();
      var wrap = root.querySelector(".lb-grid-wrap");
      report.root = {
        id: root.id,
        width: Math.round(rect.width),
        height: Math.round(rect.height),
        onScreen: !!root.offsetParent,
        tiles: root.querySelectorAll(".lb-tile").length,
        gridHeight: wrap ? Math.round(wrap.getBoundingClientRect().height) : -1,
        cssApplied: wrap ? getComputedStyle(wrap).overflowY !== "visible" : false
      };
      var node = root, depth = 0;
      while (node && depth < 14) {
        var styles = getComputedStyle(node);
        var height = Math.round(node.getBoundingClientRect().height);
        var label = node.tagName.toLowerCase() + (node.id ? "#" + node.id : "") +
          "." + String(node.className || "").split(" ").filter(Boolean).slice(0, 2).join(".") +
          "[display=" + styles.display + ",h=" + height + "]";
        report.chain.push(label);
        if (!report.firstHidden && (styles.display === "none" || styles.visibility === "hidden" ||
            styles.opacity === "0" || (node !== root && height === 0))) {
          report.firstHidden = label;
        }
        node = node.parentElement;
        depth += 1;
      }
    }
    [IDS.nativeChoices, IDS.nativeMultipliers].forEach(function (id) {
      var node = byId(id);
      report.nativeControls.push(id + "=" + (node ? (node.offsetParent ? "visible" : "hidden") : "NOT FOUND"));
    });
    return report;
  }

  /* A panel that exists but collapsed to nothing is the worst failure mode:
     the user sees an empty tab. Detect it, say so loudly, and give the native
     controls back rather than leaving them with no LoRA UI. */
  function auditLayout() {
    if (!S.ready) { return; }
    var root = byId(IDS.root);
    if (!root) { return; }
    var block = root.closest(".block") || root.parentElement;
    var blockHeight = block ? block.getBoundingClientRect().height : 0;
    // The LoRAs tab is simply not open: zero height is expected, not a fault.
    if (blockHeight === 0) { return; }

    // The panel has padding and a border, so a collapsed one still measures
    // ~24px -- the content area is the honest signal. The grid always has
    // height when healthy, even with no results (it shows an empty state).
    var wrap = root.querySelector(".lb-grid-wrap");
    var wrapHeight = wrap ? wrap.getBoundingClientRect().height : 0;
    var collapsed = wrapHeight <= 4 || root.getBoundingClientRect().height < 48;
    if (collapsed === S.layoutBroken) { return; }

    S.layoutBroken = collapsed;
    if (collapsed) {
      console.warn("[LoRA Browser] panel rendered but has no height; restoring native controls.",
                   JSON.stringify(diagnose()));
    } else {
      console.log("[LoRA Browser] panel layout recovered.");
    }
    hideNative(S.ready);
  }

  /* ------------------------------------------------------------- boot */

  function boot() {
    if (!mount()) { return; }
    hideNative(S.ready);
    // MutationObserver catches most wipes instantly; this is the backstop for
    // anything that replaces the anchor without us seeing the mutation.
    if (!integrityTimer) {
      // The Triggers bar follows WanGP's prompt too: a settings file, a
      // preset or the queue's Load set the box without an event of its own,
      // so a second's look at the box -- a read, and nothing drawn unless it
      // changed -- is what keeps the marks true.
      integrityTimer = setInterval(function () { checkIntegrity(); auditLayout(); paintTriggers(false); }, 1000);
    }
    if (!S.promptHeard) {
      // Typing in the prompt marks the triggers at once.
      S.promptHeard = true;
      document.addEventListener("input", function (event) {
        var target = event.target;
        if (target && target.closest && target.closest(PROMPT_SELECTOR)) { paintTriggers(false); }
      }, true);
    }
  }

  window.wgpLoraBrowser[INSTANCE] = {
    apply: apply, applyMedia: applyMedia, boot: boot, diagnose: diagnose, state: S,
    addTrigger: addTrigger
  };

  /* One word in the browser console reports every instance. */
  window.wgpLoraBrowserDiagnose = function () {
    var all = Object.keys(window.wgpLoraBrowser).map(function (key) {
      return window.wgpLoraBrowser[key].diagnose();
    });
    var text = JSON.stringify({ instances: all }, null, 1);
    console.log(text);
    return text;
  };

  console.log("[LoRA Browser] frontend installed for instance " + INSTANCE);

  // Show the shell straight away rather than waiting for the first payload.
  boot();

  // Gradio does not guarantee that this script is installed before the first
  // payload lands in the bridge textbox, so pick up whatever is already there
  // instead of sitting idle until the next native change event.
  (function bootstrap(attempt) {
    var host = byId(IDS.payload);
    var field = host && host.querySelector("textarea, input");
    if (field && field.value) { apply(field.value); return; }
    if (attempt < 20) { setTimeout(function () { bootstrap(attempt + 1); }, 150); }
  })(0);
})();
