"""
Role-aware summarization: reframe the same content for different decision-maker roles.

Architecture:
- Each role has a focus (keywords, sentence preference) and a presentation style.
- CEO: strategic, high-level, outcomes and decisions.
- Analyst: data, metrics, evidence, numbers.
- Legal: obligations, risks, compliance, terms, parties.

We filter/rank sentences by role relevance and optionally prefix/frame the summary.
"""

import re
from typing import List, Dict, Any

from nlp.summarizer import Summarizer, _sent_tokenize, _rank_sentences

# Role definitions: keyword sets and display labels
ROLES = {
    "ceo": {
        "label": "CEO",
        "description": "Strategic overview: outcomes, decisions, and high-level impact.",
        "keywords": [
            "strategy", "growth", "revenue", "profit", "decision", "leadership",
            "vision", "goal", "objective", "outcome", "impact", "market",
            "competitive", "stakeholder", "board", "executive", "priority",
        ],
    },
    "analyst": {
        "label": "Analyst",
        "description": "Data-driven: metrics, evidence, and quantitative insights.",
        "keywords": [
            "data", "metric", "percent", "rate", "figure", "analysis",
            "report", "survey", "study", "statistic", "trend", "forecast",
            "comparison", "benchmark", "quarter", "year", "growth", "decline",
        ],
    },
    "legal": {
        "label": "Legal",
        "description": "Risks, obligations, compliance, and contractual terms.",
        "keywords": [
            "legal", "contract", "agreement", "liability", "risk", "compliance",
            "obligation", "term", "condition", "party", "indemnity", "warranty",
            "dispute", "regulation", "law", "court", "claim", "breach",
        ],
    },
}


def _score_sentence_for_role(sentence: str, keywords: List[str]) -> float:
    """Score how relevant a sentence is to a role's keyword set."""
    words = set(re.findall(r"\b[a-zA-Z]+\b", sentence.lower()))
    matches = sum(1 for k in keywords if k.lower() in words or k.lower() in sentence.lower())
    return matches / max(len(keywords), 1) if keywords else 0.0


class RoleAwareSummarizer:
    """
    Wraps the base Summarizer and re-ranks/filters content by selected role.
    Produces role-specific bullet insights and a role-framed executive summary.
    """

    def __init__(self, base_summarizer: Summarizer):
        self.base = base_summarizer

    def summarize_for_role(self, text: str, role: str) -> Dict[str, Any]:
        """
        Returns the same structure as Summarizer.summarize(), but with
        bullet_insights and executive_summary biased toward the role's focus.
        Adds role_label and role_description to the output.
        """
        role = (role or "").lower().strip()
        if role not in ROLES:
            role = "ceo"
        role_config = ROLES[role]

        base_result = self.base.summarize(text)
        sentences = _sent_tokenize(text)
        if not sentences:
            base_result["role_label"] = role_config["label"]
            base_result["role_description"] = role_config["description"]
            return base_result

        keywords = role_config["keywords"]
        # Score each sentence for this role
        role_scores = [_score_sentence_for_role(s, keywords) for s in sentences]
        # Combine with base importance (ranked indices)
        ranked = _rank_sentences(sentences)
        importance = {idx: score for idx, score in ranked}
        # Composite: importance * (1 + role_relevance) so role boosts but doesn't override
        combined = [
            (i, importance.get(i, 0.5) * (1.0 + role_scores[i]))
            for i in range(len(sentences))
        ]
        combined.sort(key=lambda x: -x[1])

        n_bullet = min(self.base.bullet_count, len(sentences))
        n_exec = min(self.base.exec_sentences, len(sentences))
        exec_indices = sorted([combined[i][0] for i in range(n_exec)])
        bullet_indices = sorted([combined[i][0] for i in range(n_bullet)])

        base_result["executive_summary"] = " ".join(sentences[i] for i in exec_indices)
        base_result["bullet_insights"] = [sentences[i] for i in bullet_indices]
        base_result["role_label"] = role_config["label"]
        base_result["role_description"] = role_config["description"]

        return base_result
