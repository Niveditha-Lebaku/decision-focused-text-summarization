# NLP package for decision-focused text summarization.
# Exposes summarizer, role-aware framing, and scoring utilities.

from nlp.summarizer import Summarizer
from nlp.roles import RoleAwareSummarizer, ROLES
from nlp.scoring import (
    compute_confidence,
    compute_faithfulness,
    evaluate_faithfulness_and_hallucination,
)

__all__ = [
    "Summarizer",
    "RoleAwareSummarizer",
    "ROLES",
    "compute_confidence",
    "compute_faithfulness",
    "evaluate_faithfulness_and_hallucination",
]
