"""
Flask application entry point for the Decision-Focused Text Summarization System.

Architecture:
- Backend (Python/Flask): API routes only; no UI logic here.
- Frontend: static HTML/CSS and minimal JS for form submit; served via Flask templates.
- NLP logic lives in the `nlp` package; this module only wires HTTP <-> NLP.
"""

import os
from flask import Flask, request, jsonify, render_template

from nlp import (
    Summarizer,
    RoleAwareSummarizer,
    ROLES,
    compute_confidence,
    evaluate_faithfulness_and_hallucination,
)

# ---------------------------------------------------------------------------
# Application factory pattern: explicit dependencies, testable
# ---------------------------------------------------------------------------
def create_app():
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
        static_url_path="/static",
    )
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # 2 MB max request body

    summarizer = Summarizer(exec_sentences=2, bullet_count=5, abstract_ratio=0.25)
    role_summarizer = RoleAwareSummarizer(summarizer)

    # ---------------------------------------------------------------------------
    # Routes
    # ---------------------------------------------------------------------------

    @app.route("/")
    def index():
        """Serve the main dashboard UI (HTML)."""
        return render_template("index.html", roles=ROLES)

    @app.route("/api/summarize", methods=["POST"])
    def api_summarize():
        """
        POST body: JSON { "text": "...", "role": "ceo" | "analyst" | "legal" }.
        Returns multi-level summary plus confidence and faithfulness scores.
        """
        try:
            data = request.get_json(force=True, silent=True) or {}
            text = (data.get("text") or "").strip()
            role = (data.get("role") or "ceo").lower().strip()
            if role not in ROLES:
                role = "ceo"

            if not text:
                return jsonify({"error": "Missing or empty 'text' in request body"}), 400

            # Role-aware summarization
            result = role_summarizer.summarize_for_role(text, role)

            # Aggregate summary text for faithfulness (exec + bullets + abstract)
            summary_text = " ".join(
                [result["executive_summary"]]
                + result["bullet_insights"]
                + [result["detailed_abstract"]]
            )

            # Confidence = summary quality (coverage, sufficiency). Faithfulness = source grounding (threshold-based %).
            confidence = compute_confidence(
                text,
                result["executive_summary"],
                result["bullet_insights"],
                result["detailed_abstract"],
            )
            hallucination = evaluate_faithfulness_and_hallucination(
                text,
                result["executive_summary"],
                result["bullet_insights"],
                result["detailed_abstract"],
            )

            result["confidence"] = confidence
            # Single source of truth for faithfulness: 0–100 (threshold-based % of faithful sentences)
            result["faithfulness_score"] = hallucination["overall_faithfulness_score"]
            result["flagged_sentences"] = hallucination["flagged_sentences"]
            result["risk_level"] = hallucination["risk_level"]
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
