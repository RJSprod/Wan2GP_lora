/* Queue History: the buttons in the list, and a refresh while tasks are
   live.  The list is a gr.HTML the server re-renders; each button
   calls wgpQueueHistory(ns, action, value), which writes the action into a
   hidden textbox and clicks a hidden button -- as WanGP's own queue does
   with updateAndTrigger(). */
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

  window.wgpQueueHistory.handlers[NS] = function (action, value) {
    if (action === "clear" && !window.confirm(
      "Remove every task that is no longer in the queue from the history? Their saved settings are deleted.")) {
      return;
    }
    send(action, value);
  };

  // While a task is queued or running and the list is on screen, read the
  // queue again now and then, so Running turns into Done without a click.
  setInterval(function () {
    var list = root();
    if (!list || busy || document.hidden || !list.offsetParent) { return; }
    if (list.getAttribute("data-live") === "1") { send("refresh", ""); }
  }, POLL_MS);
})();
