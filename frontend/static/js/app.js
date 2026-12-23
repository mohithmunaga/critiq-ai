/* CritiQ AI Controller — Apple Store Edition */

(() => {
  const SUBTITLES = {
    overview: "Trained on 24,902 clean IMDB reviews and evaluated on 25,000 held-out test reviews.",
    studio: "Analyze any review using Logistic Regression, LSTM, or Fine-Tuned DistilBERT.",
    comparison: "Full experimental comparison across accuracy, precision, recall, F1, latency, and size.",
    analytics: "Dataset balance, length histograms, top corpus words, and preprocessing audit.",
    explainability: "Per-word TF-IDF contributions and DistilBERT gradient token attributions.",
    history: "Searchable SQLite audit log of saved sentiment analyses.",
    about: "Compare Classical ML, Deep Learning LSTM, and DistilBERT Transformer architectures.",
  };

  const state = {
    studioMode: "compare",
    metricsData: null,
    analyticsData: null,
    healthData: null,
  };

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function formatNumber(n) {
    return typeof n === "number" ? n.toLocaleString() : "—";
  }

  function formatPct(val) {
    return typeof val === "number" ? `${(val * 100).toFixed(2)}%` : "—";
  }

  function setMetricValue(el, endNum, suffix = "", decimals = 0) {
    if (!el || typeof endNum !== "number" || Number.isNaN(endNum)) return;
    el.textContent =
      decimals > 0
        ? `${endNum.toFixed(decimals)}${suffix}`
        : `${Math.round(endNum).toLocaleString()}${suffix}`;
  }

  function bindInteractiveEffects() {
    document.querySelectorAll("[data-tilt]").forEach((card) => {
      card.addEventListener("pointermove", (e) => {
        const rect = card.getBoundingClientRect();
        const px = (e.clientX - rect.left) / rect.width;
        const py = (e.clientY - rect.top) / rect.height;
        const rx = (0.5 - py) * 4;
        const ry = (px - 0.5) * 5;
        card.style.transform = `perspective(1000px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)`;
      });
      card.addEventListener("pointerleave", () => {
        card.style.transform = "perspective(1000px) rotateX(0deg) rotateY(0deg)";
      });
    });
  }

  function animatePageEntrance(pageEl) {
    if (!window.gsap || !pageEl) return;
    const targets = pageEl.querySelectorAll(".store-card, .hero-showcase");
    window.gsap.fromTo(
      targets,
      { opacity: 0.45, y: 10 },
      { opacity: 1, y: 0, duration: 0.32, stagger: 0.035, ease: "power2.out", clearProps: "transform" }
    );
  }

  function navigateTo(pageKey) {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.page === pageKey);
    });
    let activePage = null;
    document.querySelectorAll(".page").forEach((sec) => {
      const isTarget = sec.id === `page-${pageKey}`;
      sec.classList.toggle("active", isTarget);
      if (isTarget) activePage = sec;
    });
    const sub = document.getElementById("page-subtitle");
    if (sub) sub.textContent = SUBTITLES[pageKey] || SUBTITLES.overview;
    document.getElementById("nav-links").classList.remove("open");

    animatePageEntrance(activePage);
    if (pageKey === "overview" && window.Sentiment3D) {
      setTimeout(() => window.Sentiment3D.resize(), 60);
    }
    if (pageKey === "history") {
      loadHistory();
    }
  }

  function sync3DMood(sentiment, confidence, comparison = null) {
    if (window.Sentiment3D) {
      if (comparison && window.Sentiment3D.setComparison) {
        window.Sentiment3D.setComparison(comparison);
      } else {
        window.Sentiment3D.setMood(sentiment);
      }
    }
    const label = document.getElementById("stage-status-text");
    if (label && !comparison) {
      label.textContent =
        sentiment === "idle"
          ? "Benchmark Space · Drag to orbit"
          : `Last Verdict: ${sentiment} (${Number(confidence).toFixed(1)}%)`;
    }
  }

  async function runStageQuickProbe(rawText) {
    const text = (rawText || "").trim();
    if (text.length < 2) return;
    const input = document.getElementById("stage-probe-input");
    const btn = document.getElementById("stage-send-btn");
    if (input) input.value = text;
    if (btn) btn.disabled = true;
    if (window.Sentiment3D) window.Sentiment3D.pulseInference();

    try {
      const { ok, data } = await fetchJson("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, save_history: false }),
      });
      if (!ok || !data.success) {
        throw new Error(data.error || "Live comparison failed");
      }
      const comp = data.comparison;
      if (window.Sentiment3D && window.Sentiment3D.setComparison) {
        window.Sentiment3D.setComparison(comp);
      }
    } catch (err) {
      const label = document.getElementById("stage-status-text");
      if (label) label.textContent = err.message || "Could not reach backend";
      if (window.Sentiment3D) window.Sentiment3D.resetToBenchmark();
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function fetchJson(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok && !data.error) {
      throw new Error(`HTTP ${resp.status}`);
    }
    return { ok: resp.ok, status: resp.status, data };
  }

  async function loadHealth() {
    try {
      const { data } = await fetchJson("/api/health");
      state.healthData = data;
      const dot = document.getElementById("global-health-dot");
      const label = document.getElementById("global-health-label");
      dot.className = `status-dot ${data.models_loaded === 3 ? "ok" : data.models_loaded > 0 ? "" : "err"}`;
      label.textContent = `${data.models_loaded}/${data.total_models} Ready`;

      const overviewList = document.getElementById("overview-readiness-list");
      overviewList.innerHTML = "";

      Object.entries(data.models).forEach(([key, info]) => {
        const ready = Boolean(info.available);
        overviewList.insertAdjacentHTML(
          "beforeend",
          `<div class="readiness-item">
             <div>
               <strong>${escapeHtml(info.display_name || key)}</strong>
               <div class="card-sub">${escapeHtml(info.framework || "—")} &middot; ${escapeHtml(info.device || "CPU")}</div>
             </div>
             <span class="status-pill ${ready ? "ready" : "down"}">${ready ? "Ready" : "Offline"}</span>
           </div>`
        );
      });
    } catch (err) {
      document.getElementById("global-health-label").textContent = "Offline";
    }
  }

  async function loadMetrics() {
    try {
      const { ok, data } = await fetchJson("/api/metrics");
      if (!ok || !data.evaluated) {
        document.getElementById("comparison-meta-sub").textContent =
          data.error || "Evaluation metrics not generated yet.";
        return;
      }
      state.metricsData = data;

      const models = data.models || {};
      const available = Object.values(models).filter((m) => m.available);

      if (available.length > 0) {
        const best = available.reduce((a, b) => (b.accuracy > a.accuracy ? b : a));
        const fastest = available.reduce((a, b) =>
          b.inference_latency_ms < a.inference_latency_ms ? b : a
        );
        setMetricValue(document.getElementById("kpi-best-acc"), best.accuracy * 100, "%", 2);
        document.getElementById("kpi-best-model").textContent = `${best.display_name} (${best.category})`;
        setMetricValue(document.getElementById("kpi-fastest-lat"), fastest.inference_latency_ms, " ms", 3);
        document.getElementById("kpi-fastest-model").textContent = `${fastest.display_name} per review`;

        window.SentimentCharts.renderOverviewBenchmark(models);
        if (window.Sentiment3D && window.Sentiment3D.setBenchmarks) {
          window.Sentiment3D.setBenchmarks(models);
        }
        window.SentimentCharts.renderComparisonMetrics(
          models,
          document.getElementById("metric-chart-selector").value
        );
        window.SentimentCharts.renderComparisonSpeed(
          models,
          document.getElementById("speed-chart-selector").value
        );
        window.SentimentCharts.renderComparisonRadar(models);
      }

      document.getElementById("comparison-meta-sub").textContent =
        `Evaluated on ${formatNumber(data.test_set_size)} identical held-out IMDB test reviews (${data.evaluated_at}).`;

      const tbody = document.getElementById("metrics-table-body");
      tbody.innerHTML = "";
      ["logistic_regression", "lstm", "distilbert"].forEach((key) => {
        const m = models[key];
        if (!m || !m.available) {
          tbody.insertAdjacentHTML(
            "beforeend",
            `<tr><td><strong>${key}</strong></td><td colspan="9">Model not trained or evaluated yet</td></tr>`
          );
          return;
        }
        tbody.insertAdjacentHTML(
          "beforeend",
          `<tr>
            <td><strong>${escapeHtml(m.display_name)}</strong></td>
            <td>${escapeHtml(m.category)}</td>
            <td>${formatPct(m.accuracy)}</td>
            <td>${formatPct(m.precision)}</td>
            <td>${formatPct(m.recall)}</td>
            <td><strong>${formatPct(m.f1_score)}</strong></td>
            <td>${m.roc_auc?.toFixed(4) ?? "—"}</td>
            <td>${m.training_duration_sec ?? "—"} s</td>
            <td>${m.inference_latency_ms ?? "—"} ms</td>
            <td>${m.model_size_mb ?? "—"} MB</td>
          </tr>`
        );
      });

      const cmGrid = document.getElementById("confusion-matrices-grid");
      cmGrid.innerHTML = "";
      ["logistic_regression", "lstm", "distilbert"].forEach((key) => {
        const m = models[key];
        if (!m || !m.available || !m.confusion_matrix) return;
        const [[tn, fp], [fn, tp]] = m.confusion_matrix;
        cmGrid.insertAdjacentHTML(
          "beforeend",
          `<div class="cm-card">
             <h4>${escapeHtml(m.display_name)}</h4>
             <div class="cm-matrix">
               <div></div>
               <div class="cm-axis">Pred Neg</div>
               <div class="cm-axis">Pred Pos</div>
               <div class="cm-axis">True Neg</div>
               <div class="cm-cell cm-diag">${formatNumber(tn)}<div class="cm-axis">TN</div></div>
               <div class="cm-cell cm-off">${formatNumber(fp)}<div class="cm-axis">FP</div></div>
               <div class="cm-axis">True Pos</div>
               <div class="cm-cell cm-off">${formatNumber(fn)}<div class="cm-axis">FN</div></div>
               <div class="cm-cell cm-diag">${formatNumber(tp)}<div class="cm-axis">TP</div></div>
             </div>
           </div>`
        );
      });
    } catch (err) {
      console.error("Failed to load metrics:", err);
    }
  }

  async function loadAnalytics() {
    try {
      const { ok, data } = await fetchJson("/api/analytics");
      if (!ok || !data.ready) return;
      state.analyticsData = data;

      setMetricValue(document.getElementById("kpi-total-reviews"), data.total_reviews_raw, "", 0);
      document.getElementById("kpi-split-info").textContent =
        `${formatNumber(data.train_reviews)} clean train / ${formatNumber(data.test_reviews)} test`;

      const kpiGrid = document.getElementById("analytics-kpi-grid");
      kpiGrid.innerHTML = `
        <div class="store-card">
          <div class="card-top-row"><span class="card-eyebrow">Total Reviews</span></div>
          <div class="big-stat">${formatNumber(data.total_reviews_raw)}</div>
          <div class="stat-caption">${formatNumber(data.total_reviews_processed)} after deduplication</div>
        </div>
        <div class="store-card">
          <div class="card-top-row"><span class="card-eyebrow">Positive / Negative</span></div>
          <div class="big-stat">${formatNumber(data.positive_count)} / ${formatNumber(data.negative_count)}</div>
          <div class="stat-caption">Balanced binary corpus</div>
        </div>
        <div class="store-card">
          <div class="card-top-row"><span class="card-eyebrow">Average Length</span></div>
          <div class="big-stat">${data.length_stats.avg_words} words</div>
          <div class="stat-caption">Median ${data.length_stats.median_words} &middot; P90 ${data.length_stats.p90_words}</div>
        </div>
        <div class="store-card">
          <div class="card-top-row"><span class="card-eyebrow">Average Characters</span></div>
          <div class="big-stat">${formatNumber(Math.round(data.length_stats.avg_chars))}</div>
          <div class="stat-caption">Max ${formatNumber(data.length_stats.max_words)} words</div>
        </div>
      `;

      window.SentimentCharts.renderAnalyticsBalance(data);
      window.SentimentCharts.renderAnalyticsLengths(data);
      window.SentimentCharts.renderTopWords(data.top_words.overall, "overall");

      const audit = data.audit || {};
      const auditPanel = document.getElementById("dataset-audit-panel");
      const rows = [
        ["Raw Train Split", formatNumber(audit.raw_train_reviews)],
        ["Raw Test Split", formatNumber(audit.raw_test_reviews)],
        ["Missing Values Removed", formatNumber(audit.missing_values_removed)],
        ["Intra-Train Duplicates Removed", formatNumber(audit.intra_train_duplicates_removed)],
        ["Final Training Samples", formatNumber(audit.final_train_reviews)],
        ["Held-Out Test Samples", formatNumber(audit.final_test_reviews)],
        ["Avg Positive Length", `${data.length_stats.avg_words_positive} words`],
        ["Avg Negative Length", `${data.length_stats.avg_words_negative} words`],
      ];
      auditPanel.innerHTML = rows
        .map(
          ([k, v]) =>
            `<div class="audit-row"><span>${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`
        )
        .join("");
    } catch (err) {
      console.error("Failed to load analytics:", err);
    }
  }

  async function loadGlobalExplainability() {
    try {
      const { data } = await fetchJson("/api/explain/global");
      if (data.disclaimer) {
        document.getElementById("explain-disclaimer").textContent = data.disclaimer;
      }
      if (data.top_positive_features) {
        window.SentimentCharts.renderGlobalWeights(
          "globalPosWeightsChart",
          data.top_positive_features,
          "Positive TF-IDF Weight (+)",
          "#34c759"
        );
      }
      if (data.top_negative_features) {
        window.SentimentCharts.renderGlobalWeights(
          "globalNegWeightsChart",
          data.top_negative_features,
          "Negative TF-IDF Weight (-)",
          "#ff3b30"
        );
      }
    } catch (err) {
      console.error("Failed to load global explainability:", err);
    }
  }

  async function runLocalExplain(text) {
    const lrBox = document.getElementById("lr-local-bars");
    const bertBox = document.getElementById("bert-token-heatmap");
    lrBox.innerHTML = `<div class="card-sub">Computing TF-IDF contributions...</div>`;
    bertBox.innerHTML = `<div class="card-sub">Computing DistilBERT token saliency...</div>`;

    try {
      const { ok, data } = await fetchJson("/api/explain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!ok || !data.success) {
        lrBox.innerHTML = `<div class="error-banner">${escapeHtml(data.error || "Explainability error")}</div>`;
        bertBox.innerHTML = "";
        return;
      }
      const exp = data.explanation;

      const lr = exp.logistic_regression;
      if (lr && lr.available) {
        document.getElementById("lr-explain-meta").textContent =
          `${lr.sentiment} (${(lr.positive_prob * 100).toFixed(1)}% pos)`;
        const items = lr.all_top_contributors || [];
        const maxAbs = Math.max(...items.map((x) => Math.abs(x.contribution)), 0.01);
        lrBox.innerHTML = items.length
          ? items
              .slice(0, 12)
              .map((item) => {
                const pos = item.contribution >= 0;
                const widthPct = Math.min(100, (Math.abs(item.contribution) / maxAbs) * 100).toFixed(1);
                return `
                  <div class="contrib-row">
                    <span>${escapeHtml(item.term)}</span>
                    <div class="contrib-bar-wrap">
                      <div class="contrib-bar ${pos ? "pos" : "neg"}" style="width:${widthPct}%"></div>
                    </div>
                    <span style="text-align:right;color:${pos ? "#1e8e3e" : "#d70015"};font-weight:600;">
                      ${pos ? "+" : ""}${item.contribution.toFixed(3)}
                    </span>
                  </div>`;
              })
              .join("")
          : `<div class="card-sub">No vocabulary tokens matched.</div>`;
      } else {
        lrBox.innerHTML = `<div class="card-sub">Logistic Regression unavailable.</div>`;
      }

      const bert = exp.distilbert;
      if (bert && bert.available) {
        document.getElementById("bert-explain-meta").textContent =
          `${bert.sentiment} (${(bert.positive_prob * 100).toFixed(1)}% pos)`;
        bertBox.innerHTML = (bert.tokens || [])
          .map((t) => {
            const s = t.score;
            const alpha = (Math.min(1, Math.abs(s)) * 0.34).toFixed(2);
            const bg = s >= 0 ? `rgba(52, 199, 89, ${alpha})` : `rgba(255, 59, 48, ${alpha})`;
            return `<span class="heat-token" title="Attribution: ${s}" style="background:${bg}">${escapeHtml(t.token)}</span>`;
          })
          .join("");
      } else {
        bertBox.innerHTML = `<div class="card-sub">DistilBERT unavailable.</div>`;
      }
    } catch (err) {
      lrBox.innerHTML = `<div class="error-banner">${escapeHtml(err.message)}</div>`;
    }
  }

  async function loadHistory() {
    const search = document.getElementById("history-search").value;
    const sentiment = document.getElementById("history-sentiment-filter").value;
    const model = document.getElementById("history-model-filter").value;

    const params = new URLSearchParams({ search, sentiment, model, limit: "100" });
    try {
      const { data } = await fetchJson(`/api/history?${params.toString()}`);
      const summary = data.summary || { total: 0, positive: 0, negative: 0 };

      document.getElementById("kpi-history-count").textContent = formatNumber(summary.total);
      document.getElementById("kpi-history-breakdown").textContent =
        `${summary.positive} Positive \u00b7 ${summary.negative} Negative`;
      document.getElementById("history-summary-text").textContent =
        `${summary.total} saved predictions (${summary.positive} Positive, ${summary.negative} Negative).`;

      const tbody = document.getElementById("history-table-body");
      const records = data.records || [];
      if (!records.length) {
        tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;padding:24px;">No predictions match your filters.</td></tr>`;
        return;
      }

      tbody.innerHTML = records
        .map((r) => {
          const preview = r.input_text.length > 90 ? `${r.input_text.slice(0, 90)}...` : r.input_text;
          return `
            <tr>
              <td>#${r.id}</td>
              <td title="${escapeHtml(r.input_text)}">${escapeHtml(preview)}</td>
              <td>${escapeHtml(r.model_used)}</td>
              <td><span class="sentiment-pill ${escapeHtml(r.predicted_sentiment)}">${escapeHtml(r.predicted_sentiment)}</span></td>
              <td>${Number(r.confidence).toFixed(2)}%</td>
              <td>${Number(r.latency_ms).toFixed(2)} ms</td>
              <td>${escapeHtml(r.created_at)}</td>
            </tr>`;
        })
        .join("");
    } catch (err) {
      console.error("Failed to load history:", err);
    }
  }

  function renderPredictionCard(res) {
    if (!res.available && res.available !== undefined) {
      return `
        <div class="result-card">
          <div class="result-top">
            <span class="result-model-name">${escapeHtml(res.display_name || res.model)}</span>
            <span class="status-pill down">Offline</span>
          </div>
          <p class="card-sub">${escapeHtml(res.error || "Model not loaded")}</p>
        </div>`;
    }
    return `
      <div class="result-card">
        <div class="result-top">
          <div>
            <div class="result-model-name">${escapeHtml(res.display_name)}</div>
            <div class="result-latency">${res.latency_ms} ms</div>
          </div>
          <span class="sentiment-pill ${escapeHtml(res.sentiment)}">${escapeHtml(res.sentiment)}</span>
        </div>
        <div class="conf-row">
          <span>Confidence</span>
          <strong>${Number(res.confidence).toFixed(2)}%</strong>
        </div>
        <div class="progress-track">
          <div class="progress-fill ${escapeHtml(res.sentiment)}" style="width:${res.confidence}%"></div>
        </div>
        <div class="prob-split">
          <span>Positive: ${(res.positive_prob * 100).toFixed(1)}%</span>
          <span>Negative: ${(res.negative_prob * 100).toFixed(1)}%</span>
        </div>
      </div>`;
  }

  async function runStudioInference() {
    const textarea = document.getElementById("studio-textarea");
    const errBox = document.getElementById("studio-error");
    const btn = document.getElementById("studio-analyze-btn");
    const resultsBox = document.getElementById("studio-results-container");
    const text = textarea.value;

    errBox.classList.add("hidden");
    btn.disabled = true;
    btn.textContent = "Analyzing...";
    if (window.Sentiment3D) window.Sentiment3D.pulseInference();

    try {
      if (state.studioMode === "compare") {
        const { ok, data } = await fetchJson("/api/compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text }),
        });
        if (!ok || !data.success) {
          throw new Error(data.error || "Comparison failed");
        }
        const comp = data.comparison;
        const s = comp.summary;
        const cards = ["logistic_regression", "lstm", "distilbert"]
          .map((k) => renderPredictionCard(comp.models[k]))
          .join("");

        resultsBox.innerHTML = `
          <div class="consensus-bar">
            <div>
              <strong>Consensus:</strong>
              <span class="sentiment-pill ${escapeHtml(s.consensus_sentiment)}">${escapeHtml(s.consensus_sentiment)}</span>
              <span class="card-sub" style="margin-left:8px;display:inline;">
                ${s.unanimous_agreement ? "Unanimous 3/3 agreement" : `${s.positive_votes} Positive / ${s.negative_votes} Negative`}
              </span>
            </div>
            <div style="font-size:13px;color:var(--ink-secondary);">Average Confidence: <strong>${s.avg_confidence}%</strong></div>
          </div>
          <div class="results-grid-3">${cards}</div>`;

        sync3DMood(s.consensus_sentiment, s.avg_confidence, comp);
      } else {
        const model = document.getElementById("single-model-select").value;
        const { ok, data } = await fetchJson("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, model }),
        });
        if (!ok || !data.success) {
          throw new Error(data.error || "Prediction failed");
        }
        resultsBox.innerHTML = `<div class="results-grid-3">${renderPredictionCard({
          available: true,
          ...data.prediction,
        })}</div>`;

        sync3DMood(data.prediction.sentiment, data.prediction.confidence);
      }

      if (window.gsap) {
        window.gsap.fromTo(
          resultsBox.querySelectorAll(".result-card, .consensus-bar"),
          { opacity: 0.35, y: 10 },
          { opacity: 1, y: 0, duration: 0.35, stagger: 0.06, ease: "power2.out" }
        );
      }
      loadHistory();
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
      sync3DMood("idle", 80);
    } finally {
      btn.disabled = false;
      btn.textContent = "Analyze Sentiment";
    }
  }

  function updateCounters() {
    const val = document.getElementById("studio-textarea").value;
    const chars = val.length;
    const words = val.trim() ? val.trim().split(/\s+/).length : 0;
    document.getElementById("char-counter").textContent = `${chars.toLocaleString()} / 15,000 chars`;
    document.getElementById("word-counter").textContent = `${words.toLocaleString()} words`;
  }

  function bindEvents() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => navigateTo(btn.dataset.page));
    });

    document.querySelectorAll("[data-goto]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        navigateTo(btn.dataset.goto);
      });
    });

    document.getElementById("quick-studio-btn").addEventListener("click", () => navigateTo("studio"));
    document.getElementById("mobile-menu-btn").addEventListener("click", () => {
      document.getElementById("nav-links").classList.toggle("open");
    });

    const stageForm = document.getElementById("stage-probe-form");
    if (stageForm) {
      stageForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const input = document.getElementById("stage-probe-input");
        if (input && input.value.trim()) {
          runStageQuickProbe(input.value);
        }
      });
    }
    document.querySelectorAll("[data-probe]").forEach((btn) => {
      btn.addEventListener("click", () => runStageQuickProbe(btn.dataset.probe));
    });
    const resetBtn = document.getElementById("stage-reset-btn");
    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        const input = document.getElementById("stage-probe-input");
        if (input) input.value = "";
        if (window.Sentiment3D && window.Sentiment3D.resetToBenchmark) {
          window.Sentiment3D.resetToBenchmark();
        }
      });
    }

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.studioMode = btn.dataset.mode;
        document
          .getElementById("single-model-select-wrap")
          .classList.toggle("hidden", state.studioMode !== "single");
      });
    });

    document.querySelectorAll("[data-sample]").forEach((chip) => {
      chip.addEventListener("click", () => {
        document.getElementById("studio-textarea").value = chip.dataset.sample;
        updateCounters();
      });
    });

    document.getElementById("studio-textarea").addEventListener("input", updateCounters);
    document.getElementById("studio-clear-btn").addEventListener("click", () => {
      document.getElementById("studio-textarea").value = "";
      document.getElementById("studio-error").classList.add("hidden");
      sync3DMood("idle", 80);
      updateCounters();
    });
    document.getElementById("studio-analyze-btn").addEventListener("click", runStudioInference);
    document.getElementById("studio-explain-btn").addEventListener("click", () => {
      const txt = document.getElementById("studio-textarea").value;
      if (txt.trim()) {
        document.getElementById("explain-textarea").value = txt;
        navigateTo("explainability");
        runLocalExplain(txt);
      }
    });

    document.getElementById("batch-upload-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const fileInput = document.getElementById("batch-file-input");
      const out = document.getElementById("batch-results-area");
      if (!fileInput.files.length) return;

      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      fd.append("model", document.getElementById("batch-model-select").value);

      out.classList.remove("hidden");
      out.innerHTML = `<p class="card-sub" style="margin-top:12px;">Processing uploaded reviews...</p>`;

      try {
        const resp = await fetch("/api/batch-predict", { method: "POST", body: fd });
        const data = await resp.json();
        if (!resp.ok || !data.success) {
          throw new Error(data.error || "Batch prediction failed");
        }
        const rowsHtml = data.predictions
          .slice(0, 50)
          .map(
            (p) => `
            <tr>
              <td>${p.row}</td>
              <td>${escapeHtml(p.text_preview)}</td>
              <td><span class="sentiment-pill ${escapeHtml(p.sentiment)}">${escapeHtml(p.sentiment)}</span></td>
              <td>${p.confidence}%</td>
              <td>${p.latency_ms} ms</td>
            </tr>`
          )
          .join("");
        out.innerHTML = `
          <div class="consensus-bar" style="margin-top:14px;">
            <div><strong>Processed:</strong> ${data.total_processed} reviews (${data.positive_count} Positive, ${data.negative_count} Negative)</div>
            <span>${escapeHtml(data.model)}</span>
          </div>
          <div class="table-scroll">
            <table class="apple-table">
              <thead><tr><th>#</th><th>Review Preview</th><th>Sentiment</th><th>Confidence</th><th>Latency</th></tr></thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>`;
      } catch (err) {
        out.innerHTML = `<div class="error-banner">${escapeHtml(err.message)}</div>`;
      }
    });

    document.getElementById("metric-chart-selector").addEventListener("change", (e) => {
      if (state.metricsData) {
        window.SentimentCharts.renderComparisonMetrics(state.metricsData.models, e.target.value);
      }
    });

    document.getElementById("speed-chart-selector").addEventListener("change", (e) => {
      if (state.metricsData) {
        window.SentimentCharts.renderComparisonSpeed(state.metricsData.models, e.target.value);
      }
    });

    document.getElementById("topwords-filter").addEventListener("change", (e) => {
      if (state.analyticsData) {
        const key = e.target.value;
        window.SentimentCharts.renderTopWords(state.analyticsData.top_words[key], key);
      }
    });

    document.getElementById("run-explain-btn").addEventListener("click", () => {
      const txt = document.getElementById("explain-textarea").value;
      if (txt.trim()) runLocalExplain(txt);
    });

    ["history-search", "history-sentiment-filter", "history-model-filter"].forEach((id) => {
      document.getElementById(id).addEventListener("input", loadHistory);
      document.getElementById(id).addEventListener("change", loadHistory);
    });

    document.getElementById("clear-history-btn").addEventListener("click", async () => {
      if (!confirm("Clear all saved sentiment predictions from SQLite?")) return;
      await fetchJson("/api/history", { method: "DELETE" });
      loadHistory();
    });
  }

  async function init() {
    if (window.Sentiment3D) window.Sentiment3D.init();
    bindInteractiveEffects();
    updateCounters();
    bindEvents();
    animatePageEntrance(document.getElementById("page-overview"));

    await Promise.all([loadHealth(), loadMetrics(), loadAnalytics(), loadGlobalExplainability(), loadHistory()]);
    const defaultExplainText = document.getElementById("explain-textarea").value;
    if (defaultExplainText.trim()) {
      runLocalExplain(defaultExplainText);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
