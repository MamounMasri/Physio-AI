/**
 * Custom exercise builder — wizard steps, progressive disclosure, safe defaults.
 */
(function () {
  var DEFAULT_LABELS = {
    joint_angle: "Joint angle range",
    axis_angle: "Lean from reference",
    line_deviation: "Alignment / drift",
    distance_ratio: "Width / step ratio",
  };

  function syncCompare(form) {
    if (!form) return;
    var op = form.querySelector(".compare-op");
    if (!op) return;
    var between = form.querySelectorAll(".compare-between");
    var thr = form.querySelectorAll(".compare-threshold");
    var isBetween = op.value === "between";
    between.forEach(function (el) { el.hidden = !isBetween; });
    thr.forEach(function (el) { el.hidden = isBetween; });
  }

  function syncGate(form) {
    if (!form) return;
    var toggle = form.querySelector(".gate-toggle");
    var fields = form.querySelector(".gate-fields");
    if (!toggle || !fields) return;
    fields.hidden = !toggle.checked;
  }

  /** Only the active primitive's inputs should submit (avoid cross-talk). */
  function setPrimitiveFieldsEnabled(form, prim) {
    form.querySelectorAll(".primitive-fields").forEach(function (block) {
      var active = block.getAttribute("data-fields") === prim;
      block.hidden = !active;
      block.querySelectorAll("input, select, textarea").forEach(function (el) {
        el.disabled = !active;
      });
    });
  }

  function wireForm(form) {
    syncCompare(form);
    syncGate(form);
    var op = form.querySelector(".compare-op");
    if (op) op.addEventListener("change", function () { syncCompare(form); });
    var gate = form.querySelector(".gate-toggle");
    if (gate) gate.addEventListener("change", function () { syncGate(form); });
  }

  document.querySelectorAll(".check-form").forEach(wireForm);

  // --- Wizard: one step visible ---
  var steps = ["a", "b", "c"];
  var panel = document.getElementById("builder-root");
  function showStep(id) {
    steps.forEach(function (s) {
      var el = document.getElementById("step-" + s);
      if (el) el.hidden = s !== id;
    });
    document.querySelectorAll(".builder-steps [data-step]").forEach(function (a) {
      a.classList.toggle("is-active", a.getAttribute("data-step") === id);
    });
    if (panel) panel.setAttribute("data-active-step", id);
    try {
      history.replaceState(null, "", "#step-" + id);
    } catch (e) { /* ignore */ }
  }
  document.querySelectorAll("[data-goto-step]").forEach(function (btn) {
    btn.addEventListener("click", function (e) {
      e.preventDefault();
      showStep(btn.getAttribute("data-goto-step"));
    });
  });
  document.querySelectorAll(".builder-steps [data-step]").forEach(function (a) {
    a.addEventListener("click", function (e) {
      e.preventDefault();
      showStep(a.getAttribute("data-step"));
    });
  });
  var hash = (location.hash || "").replace("#step-", "");
  showStep(steps.indexOf(hash) >= 0 ? hash : "a");

  // --- Collapse / expand existing check editors ---
  document.querySelectorAll(".check-card").forEach(function (card) {
    var editor = card.querySelector(".check-card__editor");
    var toggle = card.querySelector(".check-card__edit-toggle");
    if (!editor || !toggle) return;
    editor.hidden = true;
    toggle.addEventListener("click", function () {
      editor.hidden = !editor.hidden;
      toggle.textContent = editor.hidden ? "Edit" : "Hide editor";
    });
  });

  // --- Advanced toggles ---
  document.querySelectorAll("[data-advanced-toggle]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var target = document.getElementById(btn.getAttribute("data-advanced-toggle"));
      if (!target) return;
      target.hidden = !target.hidden;
      btn.textContent = target.hidden ? "Show advanced options" : "Hide advanced options";
    });
  });

  // --- Add-check: primitive picker ---
  var addForm = document.getElementById("add-check-form");
  var addPrimitive = document.getElementById("add-primitive");
  var addSeverity = document.getElementById("add-severity");
  var addLabel = document.getElementById("add-label");
  var addPanel = document.getElementById("add-check-config");

  function syncGateAdvanced(prim) {
    if (!addForm) return;
    var gateAdv = addForm.querySelector(".gate-advanced");
    if (!gateAdv) return;
    var show = prim === "joint_angle" || prim === "line_deviation";
    gateAdv.hidden = !show;
    if (!show) {
      var toggle = gateAdv.querySelector(".gate-toggle");
      if (toggle) toggle.checked = false;
      syncGate(addForm);
    }
  }

  document.querySelectorAll(".primitive-card").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var prim = btn.getAttribute("data-primitive");
      if (!addForm || !addPrimitive) return;
      if (addPanel) addPanel.hidden = false;
      addForm.hidden = false;
      addPrimitive.value = prim;
      setPrimitiveFieldsEnabled(addForm, prim);
      syncGateAdvanced(prim);
      document.querySelectorAll(".primitive-card").forEach(function (b) {
        b.classList.toggle("is-selected", b === btn);
      });
      if (prim === "distance_ratio" && addSeverity) {
        addSeverity.value = "informational";
      } else if (addSeverity) {
        addSeverity.value = "pass_fail";
      }
      // Sync label when blank or still a known default (fixes sticky wrong label)
      if (addLabel) {
        var cur = (addLabel.value || "").trim();
        var isDefault = !cur;
        Object.keys(DEFAULT_LABELS).forEach(function (k) {
          if (cur === DEFAULT_LABELS[k]) isDefault = true;
        });
        if (isDefault) addLabel.value = DEFAULT_LABELS[prim] || "Check";
      }
      syncCompare(addForm);
      if (addPanel) addPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  });

  // Start with all add-form primitive inputs disabled until a type is chosen
  if (addForm) {
    addForm.querySelectorAll(".primitive-fields input, .primitive-fields select").forEach(function (el) {
      el.disabled = true;
    });
  }

  var typeSel = document.getElementById("exercise_type");
  var signalField = document.getElementById("rep-signal-field");
  var signalSel = document.getElementById("rep_signal");
  function syncType() {
    if (!typeSel) return;
    if (signalField) signalField.hidden = typeSel.value === "hold";
    if (!signalSel) return;
    if (typeSel.value === "hold") {
      signalSel.value = "none";
    } else if (signalSel.value === "none") {
      signalSel.value = "knee_flexion";
    }
  }
  if (typeSel) {
    typeSel.addEventListener("change", syncType);
    syncType();
  }
})();
