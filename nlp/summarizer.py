"""
Core summarization logic: extractive + abstract-style multi-level summaries.

Architecture:
- Extractive: rank sentences by importance (TF-IDF-style + position + length).
- Executive: top 1-2 sentences, optionally compressed.
- Bullet insights: top N sentences as bullets.
- Detailed abstract: longer extractive summary (configurable ratio).

No external LLM/API required; suitable for interview demos and offline use.
"""

import re
from typing import List, Tuple

# Use sklearn for TF-IDF; fallback to simple word freq if unavailable
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def _sent_tokenize(text: str) -> List[str]:
    """Split text into sentences. Prefer NLTK; fallback to regex."""
    text = (text or "").strip()
    if not text:
        return []
    try:
        import nltk
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)
        return nltk.sent_tokenize(text)
    except Exception:
        # Fallback: split on sentence-ending punctuation
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [p.strip() for p in parts if p.strip()]


def _word_tokenize(text: str) -> List[str]:
    """Tokenize into words (lowercased, alphanumeric)."""
    return re.findall(r"\b[a-zA-Z0-9]+\b", (text or "").lower())


def _score_sentences_tfidf(sentences: List[str]) -> List[float]:
    """
    Score each sentence by TF-IDF importance relative to the document.
    Higher score = more representative of the document.
    """
    if not sentences or not HAS_SKLEARN:
        return [1.0] * len(sentences)
    try:
        vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        # Fit on full doc; transform each sentence
        doc = " ".join(sentences)
        vectorizer.fit([doc])
        matrix = vectorizer.transform(sentences)
        # Score = sum of TF-IDF values (sentence importance)
        scores = matrix.sum(axis=1).A1
        # Normalize to 0-1
        if scores.max() > scores.min():
            scores = (scores - scores.min()) / (scores.max() - scores.min())
        return scores.tolist()
    except Exception:
        return [1.0] * len(sentences)


def _score_sentences_heuristic(sentences: List[str]) -> List[float]:
    """
    Heuristic scoring: position (earlier = slightly higher), length (medium preferred).
    Used when sklearn is not available.
    """
    n = len(sentences)
    scores = []
    for i, s in enumerate(sentences):
        pos_score = 1.0 - (i / max(n, 1)) * 0.3  # First sentences favored
        words = len(_word_tokenize(s))
        length_score = 1.0 if 8 <= words <= 30 else 0.7  # Prefer medium length
        scores.append(pos_score * length_score)
    return scores


def _rank_sentences(sentences: List[str]) -> List[Tuple[int, float]]:
    """
    Rank sentences by importance. Returns list of (index, score) sorted by score desc.
    """
    if not sentences:
        return []
    if HAS_SKLEARN:
        scores = _score_sentences_tfidf(sentences)
    else:
        scores = _score_sentences_heuristic(sentences)
    indexed = list(enumerate(scores))
    indexed.sort(key=lambda x: -x[1])
    return indexed


class Summarizer:
    """
    Produces multi-level summaries from long text:
    - Executive: 1-2 sentences
    - Bullet insights: key points
    - Detailed abstract: longer extractive summary
    """

    def __init__(
        self,
        exec_sentences: int = 2,
        bullet_count: int = 5,
        abstract_ratio: float = 0.25,
    ):
        self.exec_sentences = max(1, min(exec_sentences, 3))
        self.bullet_count = max(3, min(bullet_count, 15))
        self.abstract_ratio = max(0.1, min(abstract_ratio, 0.5))

    def summarize(self, text: str) -> dict:
        """
        Returns dict with:
          - executive_summary: str (1-2 sentences)
          - bullet_insights: list of str
          - detailed_abstract: str
          - sentence_count: int (from source)
        """
        text = (text or "").strip()
        sentences = _sent_tokenize(text)
        if not sentences:
            return {
                "executive_summary": "",
                "bullet_insights": [],
                "detailed_abstract": "",
                "sentence_count": 0,
            }

        ranked = _rank_sentences(sentences)
        indices_by_importance = [r[0] for r in ranked]

        # Executive: top 1-2 sentences in document order
        exec_indices = sorted(indices_by_importance[: self.exec_sentences])
        executive_summary = " ".join(sentences[i] for i in exec_indices)

        # Bullets: top N sentences as bullet points (in document order for coherence)
        bullet_indices = sorted(indices_by_importance[: self.bullet_count])
        bullet_insights = [sentences[i] for i in bullet_indices]

        # Detailed abstract: more sentences, up to abstract_ratio of total
        n_abstract = max(
            self.bullet_count,
            min(len(sentences), int(len(sentences) * self.abstract_ratio)),
        )
        abstract_indices = sorted(indices_by_importance[:n_abstract])
        detailed_abstract = " ".join(sentences[i] for i in abstract_indices)

        return {
            "executive_summary": executive_summary,
            "bullet_insights": bullet_insights,
            "detailed_abstract": detailed_abstract,
            "sentence_count": len(sentences),
        }
