/* Queue history: the buttons in the list, and a refresh while tasks are live.
   The list is a gr.HTML the server re-renders; each button calls
   wgpQueueHistory(ns, action, value), which writes the action into a hidden
   textbox and clicks a hidden button, as WanGP's own queue does. */
(function () {
  var NS = "__NS__";
  var LIST = "__LIST_ID__";
  var ACTION = "__ACTION_ID__";
  var BUTTON = "__ACTION_BTN__";
  var POLL_MS = 4000;

  if (typeof window.wgpQueueHistory !== "function") {
    window.wgpQueueHistory = function (ns, action, value) {
      var handler = window.wgpQueueHistory.handlers[ns];
      if (handler) { handler(action, value); }
    };
  }
  window.wgpQueueHistory.handlers = window.wgpQueueHistory.handlers || {};

  function byId(id) { return document.getElementById(id); }

  function setHidden(id, value) {
    var host = byId(id);
    var field = host && host.querySelector("textarea, input");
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

  var filterText = "";
  var searchFocused = false;
  var busy = false;

  function root() {
    var host = byId(LIST);
    return host ? host.querySelector(".lbh") : null;
  }

  function send(action, value) {
    // The time makes every action a new value, so the same one twice runs twice.
    if (setHidden(ACTION, JSON.stringify({ action: action, uid: value || "", t: Date.now() }))) {
      busy = true;
      clickHidden(BUTTON);
      setTimeout(function () { busy = false; }, 1500);
    }
  }

  function applyFilter() {
    var list = root();
    if (!list) { return; }
    var words = filterText.toLowerCase().split(/\s+/).filter(Boolean);
    list.querySelectorAll(".lbh-row").forEach(function (row) {
      var text = row.getAttribute("data-search") || "";
      row.hidden = !words.every(function (word) { return text.indexOf(word) >= 0; });
    });
  }

  /* A re-rendered list keeps what was typed in its search box, and the
     cursor in it. */
  function restore() {
    var list = root();
    if (!list) { return; }
    var search = list.querySelector(".lbh-search");
    if (search && search.value !== filterText) {
      search.value = filterText;
      if (searchFocused) {
        search.focus();
        try { search.setSelectionRange(filterText.length, filterText.length); } catch (error) { /* not a text input */ }
      }
    }
    applyFilter();
  }

  window.wgpQueueHistory.handlers[NS] = function (action, value) {
    if (action === "filter") {
      filterText = String(value || "");
      applyFilter();
      return;
    }
    if (action === "clear" && !window.confirm(
      "Forget every task that is no longer in the queue? Their saved settings are deleted.")) {
      return;
    }
    send(action, value);
  };

  document.addEventListener("focusin", function (event) {
    if (event.target && event.target.classList && event.target.classList.contains("lbh-search")) {
      searchFocused = !!(root() && root().contains(event.target));
    }
  });
  document.addEventListener("focusout", function (event) {
    if (event.target && event.target.classList && event.target.classList.contains("lbh-search")) {
      searchFocused = false;
    }
  });

  var observed = null;
  function watch() {
    var host = byId(LIST);
    if (!host || host === observed) { return; }
    observed = host;
    new MutationObserver(restore).observe(host, { childList: true, subtree: true });
    restore();
  }

  // While a task is queued or running and the list is on screen, read the
  // queue again now and then, so Running turns into Done without a click.
  setInterval(function () {
    watch();
    var list = root();
    if (!list || busy || document.hidden || !list.offsetParent) { return; }
    if (list.getAttribute("data-live") === "1") { send("refresh", ""); }
  }, POLL_MS);
  watch();
})();
