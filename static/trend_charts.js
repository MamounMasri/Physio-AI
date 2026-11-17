/**
 * Progress trend charts (Chart.js) — teal accent, assignment-linked point styling.
 */
(function () {
  "use strict";

  var ACCENT = getComputedStyle(document.documentElement)
    .getPropertyValue("--accent")
    .trim() || "#2D6A63";
  var TEXT_SEC = getComputedStyle(document.documentElement)
    .getPropertyValue("--text-secondary")
    .trim() || "#5C635F";
  var BORDER = getComputedStyle(document.documentElement)
    .getPropertyValue("--border")
    .trim() || "#E4E4E0";

  function renderTrendChart(container, payload) {
    if (!container || !payload) return;

    var canvas = container.querySelector(".trend-chart__canvas");
    var emptyEl = container.querySelector(".trend-chart__empty");
    var needMoreEl = container.querySelector(".trend-chart__need-more");
    var metaEl = container.querySelector(".trend-chart__meta");
    if (!canvas) return;

    if (container._chart) {
      container._chart.destroy();
      container._chart = null;
    }

    canvas.hidden = true;
    if (emptyEl) emptyEl.hidden = true;
    if (needMoreEl) needMoreEl.hidden = true;

    var points = payload.points || [];
    if (points.length === 0) {
      if (emptyEl) emptyEl.hidden = false;
      if (metaEl) metaEl.textContent = "";
      return;
    }

    if (!payload.can_chart) {
      if (needMoreEl) needMoreEl.hidden = false;
      if (metaEl) {
        metaEl.textContent =
          (payload.metric && payload.metric.label ? payload.metric.label + ": " : "") +
          points[0].value +
          (payload.metric && payload.metric.unit ? payload.metric.unit : "") +
          " on " + (points[0].date || "");
      }
      return;
    }

    canvas.hidden = false;
    if (metaEl && payload.metric) {
      var dir =
        payload.metric.direction === "lower"
          ? "Lower is improvement"
          : "Higher is improvement";
      metaEl.textContent = payload.metric.label + " · " + dir;
    }

    var labels = points.map(function (p) {
      return p.label || p.date;
    });
    var values = points.map(function (p) {
      return p.value;
    });

    var linkedData = points.map(function (p, i) {
      return {
        x: labels[i],
        y: p.value,
        linked: p.linked,
      };
    });

    var datasets = [
      {
        label: payload.metric ? payload.metric.label : "Progress",
        data: values,
        borderColor: ACCENT,
        backgroundColor: ACCENT,
        borderWidth: 2,
        tension: 0.25,
        fill: false,
        pointRadius: points.map(function (p) {
          return p.linked ? 6 : 5;
        }),
        pointHoverRadius: 8,
        pointBackgroundColor: points.map(function (p) {
          return p.linked ? ACCENT : "#FFFFFF";
        }),
        pointBorderColor: points.map(function () {
          return ACCENT;
        }),
        pointBorderWidth: points.map(function (p) {
          return p.linked ? 0 : 2;
        }),
      },
    ];

    if (payload.reference && payload.reference.value != null) {
      datasets.push({
        label: payload.reference.label || "Reference",
        data: points.map(function () {
          return payload.reference.value;
        }),
        borderColor: TEXT_SEC,
        borderDash: [6, 4],
        borderWidth: 1.5,
        pointRadius: 0,
        fill: false,
      });
    }

    container._chart = new Chart(canvas, {
      type: "line",
      data: {
        labels: labels,
        datasets: datasets,
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            display: true,
            labels: {
              color: TEXT_SEC,
              font: { size: 12 },
              boxWidth: 12,
              filter: function (item) {
                return item.datasetIndex === 0 || item.text.indexOf("Reference") !== -1 || item.text.indexOf("Target") !== -1 || item.text.indexOf("threshold") !== -1 || item.text.indexOf("Goal") !== -1 || item.text.indexOf("hold") !== -1 || item.text.indexOf("depth") !== -1 || item.text.indexOf("range") !== -1;
              },
            },
          },
          tooltip: {
            callbacks: {
              afterLabel: function (ctx) {
                var p = points[ctx.dataIndex];
                if (!p) return "";
                var lines = [];
                if (p.date) lines.push("Date: " + p.date);
                if (p.linked) lines.push("Program submission");
                else lines.push("Free submission");
                return lines;
              },
            },
          },
        },
        scales: {
          x: {
            ticks: { color: TEXT_SEC, maxRotation: 45, minRotation: 0 },
            grid: { color: BORDER },
          },
          y: {
            ticks: {
              color: TEXT_SEC,
              callback: function (v) {
                var unit = payload.metric && payload.metric.unit ? payload.metric.unit : "";
                return v + unit;
              },
            },
            grid: { color: BORDER },
            title: {
              display: true,
              text: payload.metric
                ? payload.metric.label + (payload.metric.unit ? " (" + payload.metric.unit + ")" : "")
                : "",
              color: TEXT_SEC,
              font: { size: 12 },
            },
          },
        },
      },
    });
  }

  function syncMetricPicker(section, root, payload) {
    if (!section) return;
    var picker = section.querySelector(".trend-chart__picker--metric");
    var select = section.querySelector(".trend-chart__select--metric");
    if (!picker || !select) return;

    var options = payload.available_metrics || [];
    if (options.length <= 1) {
      picker.hidden = true;
      return;
    }

    var current = payload.metric_key || root.getAttribute("data-metric") || "form";
    select.innerHTML = "";
    options.forEach(function (opt) {
      var option = document.createElement("option");
      option.value = opt.key;
      option.textContent = opt.label;
      if (opt.key === current) option.selected = true;
      select.appendChild(option);
    });
    picker.hidden = false;
    root.setAttribute("data-metric", current);
  }

  function loadTrendChart(root) {
    if (!root) return;
    var url = root.getAttribute("data-url");
    var exercise = root.getAttribute("data-exercise");
    var metric = root.getAttribute("data-metric") || "form";
    if (!url) return;

    var fetchUrl = url;
    var join = url.indexOf("?") >= 0 ? "&" : "?";
    if (exercise) {
      fetchUrl += join + "exercise=" + encodeURIComponent(exercise);
      join = "&";
    }
    if (metric) {
      fetchUrl += join + "metric=" + encodeURIComponent(metric);
    }

    fetch(fetchUrl, { credentials: "same-origin" })
      .then(function (r) {
        if (!r.ok) throw new Error("Failed to load trend data");
        return r.json();
      })
      .then(function (payload) {
        var section = root.closest(".trend-section");
        syncMetricPicker(section, root, payload);
        if (payload.metric_key) {
          root.setAttribute("data-metric", payload.metric_key);
        }
        renderTrendChart(root, payload);
      })
      .catch(function () {
        var emptyEl = root.querySelector(".trend-chart__empty");
        if (emptyEl) {
          emptyEl.hidden = false;
          emptyEl.textContent = "Could not load progress data.";
        }
      });
  }

  function initTrendCharts() {
    document.querySelectorAll(".trend-section").forEach(function (section) {
      var root = section.querySelector(".trend-chart");
      if (!root) return;

      var exerciseSelect = section.querySelector(".trend-chart__select--exercise");
      if (exerciseSelect) {
        exerciseSelect.addEventListener("change", function () {
          root.setAttribute("data-exercise", exerciseSelect.value);
          root.setAttribute("data-metric", "form");
          loadTrendChart(root);
        });
        if (!root.getAttribute("data-exercise") && exerciseSelect.value) {
          root.setAttribute("data-exercise", exerciseSelect.value);
        }
      }

      var metricSelect = section.querySelector(".trend-chart__select--metric");
      if (metricSelect) {
        metricSelect.addEventListener("change", function () {
          root.setAttribute("data-metric", metricSelect.value);
          loadTrendChart(root);
        });
      }

      loadTrendChart(root);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initTrendCharts);
  } else {
    initTrendCharts();
  }

  window.PhysioTrendCharts = { renderTrendChart: renderTrendChart, loadTrendChart: loadTrendChart };
})();
