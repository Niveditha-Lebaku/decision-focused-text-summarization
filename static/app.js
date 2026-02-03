/**
 * Minimal frontend logic: form submit via fetch, display results.
 * No frameworks; vanilla JS.
 */

(function () {
  var form = document.getElementById("summarize-form");
  var textarea = document.getElementById("text");
  var roleSelect = document.getElementById("role");
  var submitBtn = document.getElementById("submit-btn");
  var loading = document.getElementById("loading");
  var errorEl = document.getElementById("error");
  var outputSection = document.getElementById("output-section");

  function wordCount(str) {
    return (str || "").trim().split(/\s+/).filter(Boolean).length;
  }

  function setWordCount() {
    var el = document.getElementById("word-count");
    if (el) el.textContent = wordCount(textarea.value) + " words";
  }

  if (textarea) {
    textarea.addEventListener("input", setWordCount);
    textarea.addEventListener("paste", function () {
      setTimeout(setWordCount, 0);
    });
  }

  function showLoading(show) {
    loading.setAttribute("aria-hidden", !show);
    if (submitBtn) submitBtn.disabled = show;
  }

  function showError(msg) {
    if (!errorEl) return;
    errorEl.textContent = msg || "";
    errorEl.setAttribute("aria-hidden", !msg);
  }

  // Confidence = summary quality (0–1). Faithfulness = source grounding; single value faithfulness_score (0–100).
  function setScore(id, value) {
    var pct = Math.round((value || 0) * 100);
    var valueEl = document.getElementById("score-" + id);
    var barEl = document.getElementById("bar-" + id);
    if (valueEl) valueEl.textContent = pct + "%";
    if (barEl) barEl.style.width = pct + "%";
  }

  function renderResult(data) {
    outputSection.setAttribute("aria-hidden", "false");

    setScore("confidence", data.confidence);

    // Single source of truth: faithfulness_score (0–100) for bar and Faithfulness Status
    var faithfulnessScore = data.faithfulness_score;
    if (faithfulnessScore == null || faithfulnessScore === "") faithfulnessScore = 0;
    else faithfulnessScore = Number(faithfulnessScore);
    var faithfulnessPct = Math.round(faithfulnessScore);
    var barFaith = document.getElementById("bar-faithfulness");
    var valueFaith = document.getElementById("score-faithfulness");
    if (barFaith) barFaith.style.width = faithfulnessScore + "%";
    if (valueFaith) valueFaith.textContent = faithfulnessPct + "%";

    var overallScoreEl = document.getElementById("overall-faithfulness-score");
    if (overallScoreEl) overallScoreEl.textContent = faithfulnessPct + "%";

    var riskBadge = document.getElementById("risk-badge");
    var riskWrap = document.getElementById("risk-badge-wrap");
    if (riskBadge && riskWrap) {
      var risk = (data.risk_level || "").toLowerCase();
      riskBadge.textContent = data.risk_level || "—";
      riskBadge.className = "risk-badge " + (risk === "medium" || risk === "high" ? risk : "low");
      riskWrap.style.display = risk === "medium" || risk === "high" ? "block" : "block";
    }

    var noteEl = document.getElementById("faithfulness-status-note");
    if (noteEl) {
      var flagged = data.flagged_sentences || [];
      if (flagged.length > 0) {
        noteEl.textContent = "Some sentences may not be fully grounded in the source. Please review the flagged sentences below.";
      } else {
        noteEl.textContent = "Summary content is well grounded in the source. No sentences flagged for review.";
      }
    }

    var flaggedWrap = document.getElementById("flagged-sentences-wrap");
    var flaggedList = document.getElementById("flagged-sentences-list");
    if (flaggedWrap && flaggedList) {
      var flagged = data.flagged_sentences || [];
      flaggedWrap.setAttribute("aria-hidden", flagged.length === 0 ? "true" : "false");
      flaggedList.innerHTML = "";
      flagged.forEach(function (sent) {
        var li = document.createElement("li");
        li.textContent = sent;
        flaggedList.appendChild(li);
      });
    }

    var roleBadge = document.getElementById("role-badge");
    if (roleBadge) {
      roleBadge.textContent = "Viewpoint: " + (data.role_label || "") + " — " + (data.role_description || "");
    }

    var exec = document.getElementById("executive-summary");
    if (exec) exec.textContent = data.executive_summary || "—";

    var bullets = document.getElementById("bullet-insights");
    if (bullets) {
      bullets.innerHTML = "";
      (data.bullet_insights || []).forEach(function (item) {
        var li = document.createElement("li");
        li.textContent = item;
        bullets.appendChild(li);
      });
    }

    var abstract = document.getElementById("detailed-abstract");
    if (abstract) abstract.textContent = data.detailed_abstract || "—";
  }

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    showError("");

    var text = (textarea && textarea.value) ? textarea.value.trim() : "";
    if (wordCount(text) < 50) {
      showError("Please enter at least 50 words for a meaningful summary.");
      return;
    }

    showLoading(true);

    fetch("/api/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: text,
        role: (roleSelect && roleSelect.value) || "ceo"
      })
    })
      .then(function (res) {
        return res.json().then(function (body) {
          if (!res.ok) throw new Error(body.error || "Request failed");
          return body;
        });
      })
      .then(renderResult)
      .catch(function (err) {
        showError(err.message || "Something went wrong. Please try again.");
      })
      .finally(function () {
        showLoading(false);
      });
  });
})();
