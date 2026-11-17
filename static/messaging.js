/**
 * Chat UI: relative times, date separators, grouping, smart scroll,
 * auto-growing compose, optimistic send, references + photo attachments.
 */
(function () {
  "use strict";

  var POLL_MS = 3500;
  var GROUP_MS = 5 * 60 * 1000;
  var NEAR_BOTTOM_PX = 80;
  var EMPTY_COPY = "No messages yet — say hello";

  function esc(text) {
    var d = document.createElement("div");
    d.textContent = text == null ? "" : String(text);
    return d.innerHTML;
  }

  function parseTime(iso) {
    if (!iso) return null;
    var s = String(iso);
    if (/^\d{4}-\d{2}-\d{2}T/.test(s) && !/[zZ]|[+-]\d{2}:?\d{2}$/.test(s)) {
      s += "Z";
    }
    var d = new Date(s);
    return isNaN(d.getTime()) ? null : d;
  }

  function pad2(n) {
    return n < 10 ? "0" + n : String(n);
  }

  function clockLabel(d) {
    var h = d.getHours() % 12 || 12;
    var ampm = d.getHours() < 12 ? "AM" : "PM";
    return h + ":" + pad2(d.getMinutes()) + " " + ampm;
  }

  function startOfLocalDay(d) {
    return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  }

  function dayKey(d) {
    return d.getFullYear() + "-" + pad2(d.getMonth() + 1) + "-" + pad2(d.getDate());
  }

  function formatRelativeTime(iso) {
    var d = parseTime(iso);
    if (!d) return "";
    var now = new Date();
    var secs = Math.floor((now.getTime() - d.getTime()) / 1000);
    if (secs < 0) secs = 0;
    if (secs < 45) return "Just now";
    if (secs < 3600) return Math.max(1, Math.floor(secs / 60)) + "m ago";

    var today = startOfLocalDay(now);
    var that = startOfLocalDay(d);
    var dayDiff = Math.round((today - that) / 86400000);

    if (dayDiff === 0) {
      if (secs < 86400) return Math.floor(secs / 3600) + "h ago";
      return clockLabel(d);
    }
    if (dayDiff === 1) return "Yesterday " + clockLabel(d);
    var months = [
      "Jan", "Feb", "Mar", "Apr", "May", "Jun",
      "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    var label = months[d.getMonth()] + " " + d.getDate() + ", " + clockLabel(d);
    if (d.getFullYear() !== now.getFullYear()) {
      label = months[d.getMonth()] + " " + d.getDate() + ", " + d.getFullYear();
    }
    return label;
  }

  function formatDaySeparator(iso) {
    var d = parseTime(iso);
    if (!d) return "";
    var now = new Date();
    var dayDiff = Math.round((startOfLocalDay(now) - startOfLocalDay(d)) / 86400000);
    if (dayDiff === 0) return "Today";
    if (dayDiff === 1) return "Yesterday";
    var months = [
      "January", "February", "March", "April", "May", "June",
      "July", "August", "September", "October", "November", "December",
    ];
    if (d.getFullYear() === now.getFullYear()) {
      return months[d.getMonth()] + " " + d.getDate();
    }
    return months[d.getMonth()] + " " + d.getDate() + ", " + d.getFullYear();
  }

  function roleLabel(role) {
    if (role === "physio") return "Physiotherapist";
    if (role === "patient") return "Patient";
    return "";
  }

  function isNearBottom(el) {
    if (!el) return true;
    return el.scrollHeight - el.scrollTop - el.clientHeight <= NEAR_BOTTOM_PX;
  }

  function scrollToBottom(el, force) {
    if (!el) return;
    if (force || isNearBottom(el)) {
      el.scrollTop = el.scrollHeight;
    }
  }

  function autosize(ta) {
    if (!ta) return;
    ta.style.height = "auto";
    var next = Math.min(Math.max(ta.scrollHeight, 44), 160);
    ta.style.height = next + "px";
  }

  function showEmpty(list) {
    if (!list || list.querySelector(".chat-empty")) return;
    var p = document.createElement("p");
    p.className = "chat-empty text-secondary";
    p.id = "chat-empty";
    p.textContent = EMPTY_COPY;
    list.appendChild(p);
  }

  function clearEmpty(list) {
    var empty = list && list.querySelector(".chat-empty");
    if (empty) empty.remove();
  }

  function lastBubble(list) {
    if (!list) return null;
    var nodes = list.querySelectorAll(".chat-bubble");
    return nodes.length ? nodes[nodes.length - 1] : null;
  }

  function shouldStartGroup(prevEl, msg) {
    if (!prevEl) return true;
    var prevSender = prevEl.getAttribute("data-sender-id");
    var prevTime = parseInt(prevEl.getAttribute("data-created-ms") || "0", 10);
    var t = parseTime(msg.created_at);
    var ms = t ? t.getTime() : Date.now();
    if (String(msg.sender_id) !== String(prevSender)) return true;
    if (!prevTime || ms - prevTime > GROUP_MS) return true;
    var prevDay = prevEl.getAttribute("data-day-key");
    var day = t ? dayKey(t) : "";
    if (prevDay && day && prevDay !== day) return true;
    return false;
  }

  function ensureDaySeparator(list, msg, prevEl) {
    var t = parseTime(msg.created_at);
    if (!t) return;
    var key = dayKey(t);
    var prevDay = prevEl ? prevEl.getAttribute("data-day-key") : null;
    if (prevDay === key) return;
    var last = list.lastElementChild;
    if (
      last &&
      last.classList.contains("chat-day") &&
      last.getAttribute("data-day-key") === key
    ) {
      return;
    }
    var sep = document.createElement("div");
    sep.className = "chat-day";
    sep.setAttribute("data-day-key", key);
    sep.setAttribute("role", "separator");
    sep.innerHTML = "<span>" + esc(formatDaySeparator(msg.created_at)) + "</span>";
    list.appendChild(sep);
  }

  function referenceHtml(ref) {
    if (!ref) return "";
    var kind = ref.type === "assignment" ? "Program" : "Submission";
    var inner =
      '<span class="chat-ref-card__kind">' +
      esc(kind) +
      "</span>" +
      '<span class="chat-ref-card__title">' +
      esc(ref.title || "") +
      "</span>";
    if (ref.subtitle) {
      inner +=
        '<span class="chat-ref-card__sub">' + esc(ref.subtitle) + "</span>";
    }
    if (ref.summary) {
      inner +=
        '<span class="chat-ref-card__summary">' + esc(ref.summary) + "</span>";
    }
    if (ref.url) {
      return (
        '<a class="chat-ref-card" href="' +
        esc(ref.url) +
        '">' +
        inner +
        "</a>"
      );
    }
    return '<div class="chat-ref-card chat-ref-card--disabled">' + inner + "</div>";
  }

  function photoHtml(msg) {
    var url = msg.photo_url || msg._local_photo_url;
    if (!url) return "";
    return (
      '<a class="chat-bubble__photo" href="' +
      esc(url) +
      '" target="_blank" rel="noopener">' +
      '<img src="' +
      esc(url) +
      '" alt="Attached photo" loading="lazy">' +
      "</a>"
    );
  }

  function buildBubble(msg, opts) {
    opts = opts || {};
    var mine = !!msg.is_mine;
    var t = parseTime(msg.created_at);
    var ms = t ? t.getTime() : Date.now();
    var day = t ? dayKey(t) : "";
    var groupStart = !!opts.groupStart;
    var pending = !!opts.pending;
    var failed = !!opts.failed;

    var el = document.createElement("div");
    var classes = [
      "chat-bubble",
      mine ? "chat-bubble--mine" : "chat-bubble--theirs",
    ];
    if (!groupStart) classes.push("chat-bubble--continued");
    if (pending) classes.push("chat-bubble--pending");
    if (failed) classes.push("chat-bubble--failed");
    el.className = classes.join(" ");
    el.setAttribute("data-message-id", String(msg.id));
    el.setAttribute("data-sender-id", String(msg.sender_id || ""));
    el.setAttribute("data-created-ms", String(ms));
    el.setAttribute("data-day-key", day);
    if (pending) el.setAttribute("data-optimistic", "1");

    var metaParts = [];
    if (groupStart && !mine) {
      var name = msg.sender_name || "Them";
      var role = roleLabel(msg.sender_role);
      metaParts.push(
        '<span class="chat-bubble__sender">' +
          esc(name) +
          (role ? ' <span class="chat-bubble__role">· ' + esc(role) + "</span>" : "") +
          "</span>"
      );
    }
    if (groupStart || failed) {
      var when = failed
        ? "Failed to send"
        : formatRelativeTime(msg.created_at) || "Just now";
      metaParts.push('<span class="chat-bubble__time">' + esc(when) + "</span>");
    }

    var html = "";
    if (metaParts.length) {
      html += '<div class="chat-bubble__meta">' + metaParts.join(" ") + "</div>";
    }
    if (msg.reference) {
      html += referenceHtml(msg.reference);
    }
    if (msg.body) {
      html += '<div class="chat-bubble__body">' + esc(msg.body) + "</div>";
    }
    html += photoHtml(msg);
    if (failed) {
      html +=
        '<button type="button" class="chat-bubble__dismiss link-btn">Dismiss</button>';
    }
    el.innerHTML = html;

    if (failed) {
      var dismiss = el.querySelector(".chat-bubble__dismiss");
      if (dismiss) {
        dismiss.addEventListener("click", function () {
          var parent = el.parentElement;
          el.remove();
          if (parent && !parent.querySelector(".chat-bubble")) showEmpty(parent);
        });
      }
    }

    return el;
  }

  function appendMessage(list, msg, opts) {
    opts = opts || {};
    if (!list || !msg) return null;
    if (
      msg.id != null &&
      !opts.pending &&
      list.querySelector('[data-message-id="' + msg.id + '"]')
    ) {
      return null;
    }

    clearEmpty(list);
    var prev = lastBubble(list);
    ensureDaySeparator(list, msg, prev);
    var groupStart = shouldStartGroup(prev, msg);
    var el = buildBubble(msg, {
      groupStart: groupStart,
      pending: opts.pending,
      failed: opts.failed,
    });
    list.appendChild(el);
    return el;
  }

  function replaceOptimistic(list, tempId, realMsg) {
    var node = list.querySelector('[data-message-id="' + tempId + '"]');
    if (!node) {
      appendMessage(list, realMsg);
      return;
    }
    var wasContinued = node.classList.contains("chat-bubble--continued");
    var replacement = buildBubble(realMsg, {
      groupStart: !wasContinued,
      pending: false,
      failed: false,
    });
    node.replaceWith(replacement);
  }

  function markOptimisticFailed(list, tempId) {
    var node = list.querySelector('[data-message-id="' + tempId + '"]');
    if (!node) return;
    var msg = {
      id: tempId,
      body: (node.querySelector(".chat-bubble__body") || {}).textContent || "",
      sender_id: node.getAttribute("data-sender-id"),
      is_mine: true,
      created_at: new Date(
        parseInt(node.getAttribute("data-created-ms") || String(Date.now()), 10)
      ).toISOString(),
    };
    var wasContinued = node.classList.contains("chat-bubble--continued");
    var replacement = buildBubble(msg, {
      groupStart: !wasContinued,
      pending: false,
      failed: true,
    });
    node.replaceWith(replacement);
  }

  function renderAll(list, messages) {
    if (!list) return;
    list.innerHTML = "";
    if (!messages || !messages.length) {
      showEmpty(list);
      return;
    }
    messages.forEach(function (msg) {
      appendMessage(list, msg);
    });
  }

  function init() {
    var panel = document.getElementById("chat-panel");
    if (!panel) return;

    var pollUrl = panel.getAttribute("data-poll-url");
    var sendUrl = panel.getAttribute("data-send-url");
    var referencesUrl = panel.getAttribute("data-references-url");
    var patientId = panel.getAttribute("data-patient-id");
    var lastId = parseInt(panel.getAttribute("data-last-id") || "0", 10) || 0;
    var list = document.getElementById("chat-messages");
    var form = document.getElementById("chat-compose");
    var bodyInput = document.getElementById("chat-body");
    var bootstrap = document.getElementById("chat-bootstrap");
    var photoInput = document.getElementById("chat-photo");
    var refTypeInput = document.getElementById("chat-ref-type");
    var refIdInput = document.getElementById("chat-ref-id");
    var refBtn = document.getElementById("chat-ref-btn");
    var refPicker = document.getElementById("chat-ref-picker");
    var refPickerBody = document.getElementById("chat-ref-picker-body");
    var refClose = document.getElementById("chat-ref-close");
    var chips = document.getElementById("chat-compose-chips");
    var selectedRef = null;
    var localPhotoUrl = null;

    var initial = [];
    if (bootstrap) {
      try {
        initial = JSON.parse(bootstrap.textContent || "[]");
      } catch (e) {
        initial = [];
      }
    }

    renderAll(list, initial);
    scrollToBottom(list, true);

    function hasContent() {
      var text = (bodyInput && bodyInput.value) || "";
      var hasPhoto = photoInput && photoInput.files && photoInput.files.length > 0;
      return !!(text.trim() || hasPhoto);
    }

    function updateSendEnabled(btn) {
      if (!btn) return;
      btn.disabled = !hasContent() || btn.getAttribute("data-sending") === "1";
    }

    function renderChips() {
      if (!chips) return;
      var parts = [];
      if (selectedRef) {
        parts.push(
          '<span class="chat-chip">' +
            esc(selectedRef.type === "assignment" ? "Program" : "Submission") +
            ": " +
            esc(selectedRef.title) +
            ' <button type="button" class="chat-chip__remove" data-clear="ref" aria-label="Remove reference">×</button></span>'
        );
      }
      if (photoInput && photoInput.files && photoInput.files[0]) {
        parts.push(
          '<span class="chat-chip">' +
            esc(photoInput.files[0].name) +
            ' <button type="button" class="chat-chip__remove" data-clear="photo" aria-label="Remove photo">×</button></span>'
        );
      }
      chips.innerHTML = parts.join(" ");
      chips.hidden = parts.length === 0;
      chips.querySelectorAll("[data-clear]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          if (btn.getAttribute("data-clear") === "ref") clearReference();
          if (btn.getAttribute("data-clear") === "photo") clearPhoto();
        });
      });
    }

    function clearReference() {
      selectedRef = null;
      if (refTypeInput) refTypeInput.value = "";
      if (refIdInput) refIdInput.value = "";
      renderChips();
    }

    function clearPhoto() {
      if (photoInput) photoInput.value = "";
      if (localPhotoUrl) {
        URL.revokeObjectURL(localPhotoUrl);
        localPhotoUrl = null;
      }
      renderChips();
      updateSendEnabled(form && form.querySelector('button[type="submit"]'));
    }

    function setReference(item) {
      selectedRef = item;
      if (refTypeInput) refTypeInput.value = item.type;
      if (refIdInput) refIdInput.value = String(item.id);
      if (refPicker) refPicker.hidden = true;
      renderChips();
    }

    function renderPicker(data) {
      if (!refPickerBody) return;
      var subs = (data && data.submissions) || [];
      var assigns = (data && data.assignments) || [];
      if (!subs.length && !assigns.length) {
        refPickerBody.innerHTML =
          '<p class="text-secondary">No recent submissions or programs to attach.</p>';
        return;
      }
      var html = "";
      if (subs.length) {
        html += '<p class="chat-ref-picker__section">Submissions</p><ul class="chat-ref-picker__list">';
        subs.forEach(function (item) {
          html +=
            '<li><button type="button" class="chat-ref-picker__item" data-type="submission" data-id="' +
            esc(item.id) +
            '" data-title="' +
            esc(item.title) +
            '"><strong>' +
            esc(item.title) +
            "</strong><span>" +
            esc(item.subtitle || "") +
            (item.summary ? " · " + esc(item.summary) : "") +
            "</span></button></li>";
        });
        html += "</ul>";
      }
      if (assigns.length) {
        html += '<p class="chat-ref-picker__section">Programs</p><ul class="chat-ref-picker__list">';
        assigns.forEach(function (item) {
          html +=
            '<li><button type="button" class="chat-ref-picker__item" data-type="assignment" data-id="' +
            esc(item.id) +
            '" data-title="' +
            esc(item.title) +
            '"><strong>' +
            esc(item.title) +
            "</strong><span>" +
            esc(item.subtitle || "") +
            "</span></button></li>";
        });
        html += "</ul>";
      }
      refPickerBody.innerHTML = html;
      refPickerBody.querySelectorAll(".chat-ref-picker__item").forEach(function (btn) {
        btn.addEventListener("click", function () {
          setReference({
            type: btn.getAttribute("data-type"),
            id: parseInt(btn.getAttribute("data-id"), 10),
            title: btn.getAttribute("data-title") || "",
          });
        });
      });
    }

    function openPicker() {
      if (!refPicker || !referencesUrl) return;
      refPicker.hidden = false;
      refPickerBody.innerHTML = '<p class="text-secondary">Loading…</p>';
      fetch(referencesUrl, {
        credentials: "same-origin",
        headers: { Accept: "application/json" },
      })
        .then(function (r) {
          if (!r.ok) throw new Error("failed");
          return r.json();
        })
        .then(renderPicker)
        .catch(function () {
          refPickerBody.innerHTML =
            '<p class="text-secondary">Could not load references.</p>';
        });
    }

    function poll() {
      if (!pollUrl || document.hidden) return;
      var url =
        pollUrl +
        (pollUrl.indexOf("?") >= 0 ? "&" : "?") +
        "after=" +
        encodeURIComponent(lastId);
      fetch(url, { credentials: "same-origin", headers: { Accept: "application/json" } })
        .then(function (r) {
          if (!r.ok) throw new Error("poll failed");
          return r.json();
        })
        .then(function (data) {
          var msgs = data.messages || [];
          if (!msgs.length) return;
          var stick = isNearBottom(list);
          msgs.forEach(function (msg) {
            if (list.querySelector('[data-message-id="' + msg.id + '"]')) return;
            appendMessage(list, msg);
            if (msg.id > lastId) lastId = msg.id;
          });
          panel.setAttribute("data-last-id", String(lastId));
          if (stick) scrollToBottom(list, true);
        })
        .catch(function () {});
    }

    var timer = setInterval(poll, POLL_MS);
    document.addEventListener("visibilitychange", function () {
      if (!document.hidden) poll();
    });

    if (refBtn) refBtn.addEventListener("click", openPicker);
    if (refClose) {
      refClose.addEventListener("click", function () {
        if (refPicker) refPicker.hidden = true;
      });
    }
    if (photoInput) {
      photoInput.addEventListener("change", function () {
        if (localPhotoUrl) {
          URL.revokeObjectURL(localPhotoUrl);
          localPhotoUrl = null;
        }
        if (photoInput.files && photoInput.files[0]) {
          localPhotoUrl = URL.createObjectURL(photoInput.files[0]);
        }
        renderChips();
        updateSendEnabled(form && form.querySelector('button[type="submit"]'));
      });
    }

    if (form && bodyInput) {
      var btn = form.querySelector('button[type="submit"]');
      updateSendEnabled(btn);
      autosize(bodyInput);

      bodyInput.addEventListener("input", function () {
        autosize(bodyInput);
        updateSendEnabled(btn);
      });
      bodyInput.addEventListener("change", function () {
        updateSendEnabled(btn);
      });
      bodyInput.addEventListener("keyup", function () {
        updateSendEnabled(btn);
      });

      bodyInput.addEventListener("keydown", function (e) {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          if (hasContent()) form.requestSubmit();
        }
      });

      form.addEventListener("submit", function (e) {
        e.preventDefault();
        var text = (bodyInput.value || "").trim();
        var file =
          photoInput && photoInput.files && photoInput.files[0]
            ? photoInput.files[0]
            : null;
        if (!text && !file) return;

        var tempId = "temp-" + Date.now();
        var optimistic = {
          id: tempId,
          body: text,
          sender_id: panel.getAttribute("data-viewer-id") || "self",
          sender_name: "You",
          sender_role: "",
          is_mine: true,
          created_at: new Date().toISOString(),
          reference: selectedRef
            ? {
                type: selectedRef.type,
                id: selectedRef.id,
                title: selectedRef.title,
                subtitle: "",
                summary: null,
                url: null,
              }
            : null,
          _local_photo_url: localPhotoUrl || null,
          has_photo: !!file,
        };

        var stick = isNearBottom(list);
        appendMessage(list, optimistic, { pending: true });
        if (stick) scrollToBottom(list, true);

        bodyInput.value = "";
        autosize(bodyInput);

        var fd = new FormData();
        fd.append("body", text);
        fd.append("patient_id", patientId || "");
        fd.append("format", "json");
        if (selectedRef) {
          fd.append("reference_type", selectedRef.type);
          fd.append("reference_id", String(selectedRef.id));
        }
        if (file) fd.append("photo", file);

        clearReference();
        if (photoInput) photoInput.value = "";
        renderChips();
        if (btn) {
          btn.setAttribute("data-sending", "1");
          updateSendEnabled(btn);
        }

        fetch(sendUrl, {
          method: "POST",
          body: fd,
          credentials: "same-origin",
          headers: {
            Accept: "application/json",
            "X-Requested-With": "XMLHttpRequest",
          },
        })
          .then(function (r) {
            if (!r.ok) throw new Error("send failed");
            return r.json();
          })
          .then(function (data) {
            if (localPhotoUrl) {
              URL.revokeObjectURL(localPhotoUrl);
              localPhotoUrl = null;
            }
            var msg = data.message;
            if (msg) {
              replaceOptimistic(list, tempId, msg);
              if (msg.id > lastId) {
                lastId = msg.id;
                panel.setAttribute("data-last-id", String(lastId));
              }
              scrollToBottom(list, true);
            } else {
              markOptimisticFailed(list, tempId);
            }
            bodyInput.focus();
          })
          .catch(function () {
            markOptimisticFailed(list, tempId);
            bodyInput.focus();
          })
          .finally(function () {
            if (btn) {
              btn.removeAttribute("data-sending");
              updateSendEnabled(btn);
            }
          });
      });
    }

    window.addEventListener("beforeunload", function () {
      clearInterval(timer);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
