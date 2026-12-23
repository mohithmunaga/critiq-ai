/* Chart.js Light Ceramic Theme — Apple Store Palette */

window.SentimentCharts = (() => {
  const instances = {};

  const palette = {
    blue: "#0071e3",
    graphite: "#1d1d1f",
    titanium: "#86868b",
    green: "#34c759",
    red: "#ff3b30",
    grid: "rgba(0, 0, 0, 0.06)",
    tick: "#6e6e73",
  };

  function destroyIfExists(id) {
    if (instances[id]) {
      instances[id].destroy();
      delete instances[id];
    }
  }

  function baseOptions(yTitle = "") {
    return {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: {
            color: "#424245",
            boxWidth: 10,
            padding: 14,
            font: { size: 12 },
          },
        },
        tooltip: {
          backgroundColor: "#ffffff",
          borderColor: "rgba(0, 0, 0, 0.1)",
          borderWidth: 1,
          titleColor: "#1d1d1f",
          bodyColor: "#424245",
          padding: 10,
        },
      },
      scales: {
        x: {
          grid: { color: "transparent" },
          ticks: { color: palette.tick },
        },
        y: {
          grid: { color: palette.grid },
          ticks: { color: palette.tick },
          title: yTitle
            ? { display: true, text: yTitle, color: palette.tick, font: { size: 11 } }
            : { display: false },
        },
      },
    };
  }

  function renderOverviewBenchmark(models) {
    const canvas = document.getElementById("overviewBenchmarkChart");
    if (!canvas) return;
    destroyIfExists("overviewBenchmarkChart");

    const available = Object.values(models).filter((m) => m.available);
    const labels = available.map((m) => m.display_name);

    instances.overviewBenchmarkChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Accuracy (%)",
            data: available.map((m) => +(m.accuracy * 100).toFixed(2)),
            backgroundColor: palette.blue,
            borderRadius: 6,
          },
          {
            label: "F1-Score (%)",
            data: available.map((m) => +(m.f1_score * 100).toFixed(2)),
            backgroundColor: "#5856d6",
            borderRadius: 6,
          },
          {
            label: "ROC-AUC (%)",
            data: available.map((m) => +(m.roc_auc * 100).toFixed(2)),
            backgroundColor: palette.green,
            borderRadius: 6,
          },
        ],
      },
      options: {
        ...baseOptions("Score (%)"),
        scales: {
          ...baseOptions("Score (%)").scales,
          y: {
            ...baseOptions("Score (%)").scales.y,
            min: 60,
            max: 100,
          },
        },
      },
    });
  }

  function renderComparisonMetrics(models, mode = "all") {
    const canvas = document.getElementById("comparisonMetricsChart");
    if (!canvas) return;
    destroyIfExists("comparisonMetricsChart");

    const available = Object.values(models).filter((m) => m.available);
    const labels = available.map((m) => m.display_name);

    const metricConfig = {
      accuracy: { label: "Accuracy (%)", color: palette.blue },
      precision: { label: "Precision (%)", color: "#5ac8fa" },
      recall: { label: "Recall (%)", color: "#5856d6" },
      f1_score: { label: "F1-Score (%)", color: palette.green },
    };

    const keys = mode === "all" ? ["accuracy", "precision", "recall", "f1_score"] : [mode];
    const datasets = keys.map((key) => ({
      label: metricConfig[key].label,
      data: available.map((m) => +(m[key] * 100).toFixed(2)),
      backgroundColor: metricConfig[key].color,
      borderRadius: 6,
    }));

    const opts = baseOptions("Score (%)");
    opts.scales.y.min = 60;
    opts.scales.y.max = 100;

    instances.comparisonMetricsChart = new Chart(canvas, {
      type: "bar",
      data: { labels, datasets },
      options: opts,
    });
  }

  function renderComparisonSpeed(models, mode = "latency") {
    const canvas = document.getElementById("comparisonSpeedChart");
    if (!canvas) return;
    destroyIfExists("comparisonSpeedChart");

    const available = Object.values(models).filter((m) => m.available);
    const labels = available.map((m) => m.display_name);
    const colors = [palette.graphite, palette.titanium, palette.blue];

    let field = "inference_latency_ms";
    let label = "Single-Review Latency (ms)";
    let yTitle = "Milliseconds";

    if (mode === "training") {
      field = "training_duration_sec";
      label = "Training Duration (s)";
      yTitle = "Seconds";
    } else if (mode === "size") {
      field = "model_size_mb";
      label = "Model Size (MB)";
      yTitle = "Megabytes";
    }

    instances.comparisonSpeedChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label,
            data: available.map((m) => m[field] ?? 0),
            backgroundColor: available.map((_, idx) => colors[idx % colors.length]),
            borderRadius: 6,
          },
        ],
      },
      options: baseOptions(yTitle),
    });
  }

  function renderComparisonRadar(models) {
    const canvas = document.getElementById("comparisonRadarChart");
    if (!canvas) return;
    destroyIfExists("comparisonRadarChart");

    const available = Object.values(models).filter((m) => m.available);
    const colorMap = {
      logistic_regression: { border: "#1d1d1f", bg: "rgba(29, 29, 31, 0.1)" },
      lstm: { border: "#86868b", bg: "rgba(134, 134, 139, 0.14)" },
      distilbert: { border: "#0071e3", bg: "rgba(0, 113, 227, 0.14)" },
    };

    instances.comparisonRadarChart = new Chart(canvas, {
      type: "radar",
      data: {
        labels: ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        datasets: available.map((m) => {
          const c = colorMap[m.model_key] || colorMap.logistic_regression;
          return {
            label: m.display_name,
            data: [
              +(m.accuracy * 100).toFixed(2),
              +(m.precision * 100).toFixed(2),
              +(m.recall * 100).toFixed(2),
              +(m.f1_score * 100).toFixed(2),
              +(m.roc_auc * 100).toFixed(2),
            ],
            borderColor: c.border,
            backgroundColor: c.bg,
            borderWidth: 2,
            pointBackgroundColor: c.border,
            pointRadius: 3,
          };
        }),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom", labels: { color: "#424245", boxWidth: 10, padding: 12 } },
        },
        scales: {
          r: {
            min: 75,
            max: 100,
            ticks: { color: "#86868b", backdropColor: "transparent", stepSize: 5 },
            grid: { color: "rgba(0, 0, 0, 0.08)" },
            angleLines: { color: "rgba(0, 0, 0, 0.08)" },
            pointLabels: { color: "#1d1d1f", font: { size: 11 } },
          },
        },
      },
    });
  }

  function renderAnalyticsBalance(stats) {
    const canvas = document.getElementById("analyticsBalanceChart");
    if (!canvas) return;
    destroyIfExists("analyticsBalanceChart");

    instances.analyticsBalanceChart = new Chart(canvas, {
      type: "doughnut",
      data: {
        labels: ["Positive Reviews", "Negative Reviews"],
        datasets: [
          {
            data: [stats.positive_count, stats.negative_count],
            backgroundColor: [palette.green, palette.red],
            borderColor: "#ffffff",
            borderWidth: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "66%",
        plugins: {
          legend: { position: "bottom", labels: { color: "#424245", padding: 16 } },
        },
      },
    });
  }

  function renderAnalyticsLengths(stats) {
    const canvas = document.getElementById("analyticsLengthChart");
    if (!canvas) return;
    destroyIfExists("analyticsLengthChart");

    const dist = stats.length_distribution;
    instances.analyticsLengthChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels: dist.labels,
        datasets: [
          {
            label: "Positive",
            data: dist.positive,
            backgroundColor: palette.green,
            borderRadius: 4,
          },
          {
            label: "Negative",
            data: dist.negative,
            backgroundColor: palette.red,
            borderRadius: 4,
          },
        ],
      },
      options: baseOptions("Reviews"),
    });
  }

  function renderTopWords(wordsList, mode = "overall") {
    const canvas = document.getElementById("analyticsTopWordsChart");
    if (!canvas) return;
    destroyIfExists("analyticsTopWordsChart");

    const top15 = (wordsList || []).slice(0, 15);
    const colorMap = {
      overall: palette.blue,
      positive: palette.green,
      negative: palette.red,
    };

    const opts = baseOptions();
    opts.indexAxis = "y";

    instances.analyticsTopWordsChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels: top15.map((w) => w.word),
        datasets: [
          {
            label: "Frequency",
            data: top15.map((w) => w.count),
            backgroundColor: colorMap[mode] || colorMap.overall,
            borderRadius: 4,
          },
        ],
      },
      options: opts,
    });
  }

  function renderGlobalWeights(canvasId, features, label, color) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    destroyIfExists(canvasId);

    const items = (features || []).slice(0, 15);
    const opts = baseOptions();
    opts.indexAxis = "y";

    instances[canvasId] = new Chart(canvas, {
      type: "bar",
      data: {
        labels: items.map((f) => f.term),
        datasets: [
          {
            label,
            data: items.map((f) => f.weight),
            backgroundColor: color,
            borderRadius: 4,
          },
        ],
      },
      options: opts,
    });
  }

  return {
    renderOverviewBenchmark,
    renderComparisonMetrics,
    renderComparisonSpeed,
    renderComparisonRadar,
    renderAnalyticsBalance,
    renderAnalyticsLengths,
    renderTopWords,
    renderGlobalWeights,
  };
})();
