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
  // "Queue with current setup" goes through its own button: WanGP saves its
  // form first, so the plugin reads the settings as they are now.
  var SETUP = "__SETUP_BTN__";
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

  /* ------------------------------------------------ the page stays put

     Loading a task's settings refills WanGP's whole form, and while it does,
     the page can jump -- to the top, as the form above shrinks and grows back.
     The row that was clicked is held where it was on screen until the page
     has settled, so a run of tasks can be loaded one after another without
     scrolling back. The same goes for the queue changing above the list when
     a task is queued again or removed. The list scrolls on its own once it is
     long, and a redrawn list starts at its top: it is put back where it was
     first, then the page is moved for what is left. Scrolling yourself lets
     go at once. */
  var HOLD_WAIT = 10000;   // how long the page may take to start moving
  var HOLD_CALM = 1500;    // how long it must stay still afterwards
  var HOLD_MAX = 20000;
  var hold = null;

  function entryFor(uid) {
    var list = root();
    if (!list || !uid) { return null; }
    var rows = list.querySelectorAll("tbody.lbh-entry");
    for (var at = 0; at < rows.length; at += 1) {
      if (rows[at].getAttribute("data-uid") === uid) { return rows[at]; }
    }
    return null;
  }

  /* What scrolls the list: the nearest scrolling box around it, or the page. */
  function scroller(node) {
    for (var at = node.parentElement; at && at !== document.body && at !== document.documentElement; at = at.parentElement) {
      var style = window.getComputedStyle(at);
      if (/(auto|scroll|overlay)/.test(style.overflowY) && at.scrollHeight > at.clientHeight + 1) { return at; }
    }
    return document.scrollingElement || document.documentElement;
  }

  function letGo() {
    if (!hold) { return; }
    window.cancelAnimationFrame(hold.frame);
    document.body.style.minHeight = hold.minHeight;
    ["wheel", "touchstart", "keydown", "pointerdown"].forEach(function (type) {
      window.removeEventListener(type, letGo, true);
    });
    hold = null;
  }

  /* Keep the task `uid` (else the one after it, for a removal) where it is. */
  function holdPlace(uid, removing) {
    letGo();
    var row = entryFor(uid);
    if (!row) { return; }
    var anchor = uid;
    if (removing) {
      var next = row.nextElementSibling || row.previousElementSibling;
      anchor = next ? next.getAttribute("data-uid") : "";
      row = next;
    }
    if (!row || !anchor) { return; }
    var started = Date.now();
    var list = root();
    hold = { top: row.getBoundingClientRect().top, until: started + HOLD_WAIT, frame: 0,
             minHeight: document.body.style.minHeight, listTop: list ? list.scrollTop : 0 };
    // While the form is rebuilt the page must not get shorter than it is:
    // a shorter page cannot stay scrolled where it was, even for a moment.
    var page = document.scrollingElement || document.documentElement;
    document.body.style.minHeight = page.scrollHeight + "px";
    // Called from the button's own click, so these only hear what comes next.
    ["wheel", "touchstart", "keydown", "pointerdown"].forEach(function (type) {
      window.addEventListener(type, letGo, { capture: true, passive: true });
    });
    var nudge = function (box, to, now) {
      var before = box.scrollTop;
      box.scrollTop = to;
      if (box.scrollTop !== before) {
        hold.until = Math.max(hold.until, now + HOLD_CALM);
      }
    };
    var step = function () {
      if (!hold) { return; }
      var now = Date.now();
      if (now > hold.until || now - started > HOLD_MAX) { letGo(); return; }
      var held = entryFor(anchor);
      if (held && held.offsetParent !== null) {
        var box = root();
        if (box && Math.abs(box.scrollTop - hold.listTop) >= 1) { nudge(box, hold.listTop, now); }
        var moved = held.getBoundingClientRect().top - hold.top;
        if (Math.abs(moved) >= 1) {
          var outer = scroller(box || held);
          nudge(outer, outer.scrollTop + moved, now);
        }
      }
      hold.frame = window.requestAnimationFrame(step);
    };
    hold.frame = window.requestAnimationFrame(step);
  }

  function send(action, value, rev) {
    // The time makes every action a new value, so the same one twice runs twice.
    var request = { action: action, uid: value || "", t: Date.now() };
    if (rev !== undefined) { request.rev = rev; }
    if (setHidden(ACTION, JSON.stringify(request))) {
      busy = true;
      clickHidden(action === "requeue_setup" ? SETUP : BUTTON);
      setTimeout(function () { busy = false; }, 1500);
    }
  }

  window.wgpQueueHistory.handlers[NS] = function (action, value) {
    if (action === "clear" && !window.confirm(
      "Remove every task that is no longer in the queue from the history? Their saved settings are deleted.")) {
      return;
    }
    if (action === "load" || action === "requeue" || action === "requeue_setup" || action === "forget") {
      holdPlace(value, action === "forget");
    }
    send(action, value);
  };

  // While the list is on screen, ask now and then whether anything changed:
  // a task that started, ran or ended -- WanGP's queue table does not change
  // while a single task runs, so its redraw cannot be relied on. The list's
  // revision goes with the question, and an unchanged list is not sent again.
  setInterval(function () {
    var list = root();
    if (!list || busy || document.hidden || !list.offsetParent) { return; }
    send("refresh", "", list.getAttribute("data-rev") || "");
  }, POLL_MS);
})();
