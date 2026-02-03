"""
Confidence and faithfulness scoring for summarization outputs.

Architecture:
- Confidence and faithfulness are intentionally separate metrics. Confidence answers
  "Did we produce a substantial summary?" (coverage, content sufficiency)—useful for
  knowing whether the summary is complete enough to act on. Faithfulness answers "Does
  the summary stay true to the source?" (grounding, hallucination risk)—useful for
  knowing whether to trust the summary without re-reading the source. Both are needed
  for different decisions; a summary can be confident (long, detailed) but unfaithful.
- Confidence: coverage and coherence heuristics.
- Faithfulness: threshold-based % of sentences that meet a similarity cutoff to source.
- Hallucination detection: per-sentence similarity; low-similarity sentences are
  flagged. In real-world NLP, this is critical for trust and safety (e.g. legal, medical).

All scores in [0, 1] unless noted; faithfulness/hallucination returns 0–100 and risk level.
"""

import re
from typing import List, Dict, Any

from nlp.summarizer import _word_tokenize, _sent_tokenize

# Sentence is considered faithful (grounded in source) if similarity >= this threshold.
FAITHFUL_SIMILARITY_THRESHOLD = 0.7

# Threshold below which a summary sentence is flagged as a potential hallucination.
HALLUCINATION_SIMILARITY_THRESHOLD = 0.35

# Risk level thresholds: overall_faithfulness_score (0–100) and max acceptable flagged count
RISK_LOW_MIN_SCORE = 70
RISK_MEDIUM_MIN_SCORE = 40


def _normalize(text: str) -> str:
    """Lowercase, collapse whitespace."""
    return " ".join((text or "").lower().split())


def _ngrams(tokens: List[str], n: int) -> set:
    """Character n-grams for overlap metrics (robust to minor wording changes)."""
    if n <= 0 or not tokens:
        return set()
    text = " ".join(tokens)
    return set(text[i : i + n] for i in range(max(0, len(text) - n + 1)))


def compute_confidence(
    source_text: str,
    executive_summary: str,
    bullet_insights: List[str],
    detailed_abstract: str,
) -> float:
    """
    Confidence score in [0, 1]: higher when summary covers a reasonable portion
    of the source and has sufficient content (not empty, not trivial).
    Kept separate from faithfulness: confidence = "is the summary substantial?";
    faithfulness = "is it grounded in the source?".
    """
    src = (source_text or "").strip()
    exec_s = (executive_summary or "").strip()
    bullets = [b for b in (bullet_insights or []) if (b or "").strip()]
    abstract = (detailed_abstract or "").strip()

    score = 0.0

    # Coverage: summary tokens vs source tokens (capped so we don't prefer verbosity)
    src_tokens = _word_tokenize(src)
    summary_text = " ".join([exec_s, abstract] + bullets)
    sum_tokens = _word_tokenize(summary_text)
    if len(src_tokens) > 0:
        coverage = min(1.0, len(sum_tokens) / max(50, len(src_tokens) * 0.3))
        score += 0.4 * coverage

    # Content sufficiency: we have non-empty executive and at least one bullet
    if exec_s:
        score += 0.3
    if len(bullets) >= 1:
        score += 0.2
    if abstract:
        score += 0.1

    return min(1.0, round(score, 3))


def compute_faithfulness(source_text: str, summary_text: str) -> float:
    """
    Faithfulness score in [0, 1]: extent to which summary content appears
    in or is supported by the source (n-gram overlap and key word retention).
    Kept separate from confidence: this measures grounding in the source,
    not how complete or long the summary is.
    """
    src = _normalize(source_text or "")
    summary = _normalize(summary_text or "")
    if not summary:
        return 0.0
    if not src:
        return 0.0

    src_tokens = _word_tokenize(source_text)
    sum_tokens = _word_tokenize(summary_text)

    # Word overlap: proportion of summary words that appear in source
    src_word_set = set(src_tokens)
    if not sum_tokens:
        return 0.0
    overlap = sum(1 for w in sum_tokens if w in src_word_set) / len(sum_tokens)
    # N-gram overlap (trigrams) for phrase-level faithfulness
    n = 3
    src_ng = _ngrams(src_tokens, n)
    sum_ng = _ngrams(sum_tokens, n)
    if sum_ng:
        ngram_overlap = len(sum_ng & src_ng) / len(sum_ng)
    else:
        ngram_overlap = 0.0

    # Blend word and n-gram overlap
    faithfulness = 0.6 * overlap + 0.4 * ngram_overlap
    return min(1.0, round(faithfulness, 3))


# ---------------------------------------------------------------------------
# Hallucination detection: per-sentence similarity to source
# ---------------------------------------------------------------------------
def _sentence_similarity_to_source(source_text: str, sentence: str) -> float:
    """
    Similarity of one sentence to the source text using TF-IDF cosine similarity.
    Lightweight (no external APIs): fits TF-IDF on source, compares sentence to source vector.
    Returns value in [0, 1]; higher = more grounded in source.
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        # Fallback: word overlap ratio
        src_tokens = set(_word_tokenize(source_text))
        sent_tokens = _word_tokenize(sentence)
        if not sent_tokens:
            return 0.0
        return sum(1 for w in sent_tokens if w in src_tokens) / len(sent_tokens)

    src = (source_text or "").strip()
    sent = (sentence or "").strip()
    if not sent:
        return 0.0
    if not src:
        return 0.0

    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
    # Fit on source + sentence so both have same vocabulary; then compare
    matrix = vectorizer.fit_transform([src, sent])
    sim = cosine_similarity(matrix[0:1], matrix[1:2])[0, 0]
    return float(min(1.0, max(0.0, sim)))


def evaluate_faithfulness_and_hallucination(
    source_text: str,
    executive_summary: str,
    bullet_insights: List[str],
    detailed_abstract: str,
) -> Dict[str, Any]:
    """
    Evaluates each summary sentence against the source using similarity; flags low-similarity
    sentences as potential hallucinations. Returns overall score (0–100), flagged list, and risk level.

    Why this matters in real-world NLP: Summarization systems can introduce content not present
    in the source (hallucination). In high-stakes domains (legal, medical, compliance), users need
    to know which parts of the summary should be verified against the original document.
    """
    source_text = (source_text or "").strip()
    # Collect all summary sentences in display order (executive, abstract, then bullets)
    sentences = []
    for block in [executive_summary, detailed_abstract]:
        if block:
            sentences.extend(_sent_tokenize(block))
    for b in bullet_insights or []:
        if (b or "").strip():
            sentences.append((b or "").strip())

    if not source_text:
        return {
            "overall_faithfulness_score": 0,
            "flagged_sentences": [],
            "risk_level": "High",
        }

    if not sentences:
        return {
            "overall_faithfulness_score": 0,
            "flagged_sentences": [],
            "risk_level": "High",
        }

    # Per-sentence similarity; threshold-based faithfulness = % of sentences that are faithful
    faithful_count = 0
    seen_flagged = set()  # Deduplicate flagged sentences (same text can appear in exec + abstract)
    flagged_sentences = []  # Preserve first-occurrence order when displaying
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        sim = _sentence_similarity_to_source(source_text, sent)
        if sim >= FAITHFUL_SIMILARITY_THRESHOLD:
            faithful_count += 1
        if sim < HALLUCINATION_SIMILARITY_THRESHOLD:
            if sent not in seen_flagged:
                seen_flagged.add(sent)
                flagged_sentences.append(sent)

    # Faithfulness score = % of sentences that meet the faithful threshold (not raw average)
    overall = (faithful_count / len(sentences)) * 100 if sentences else 0.0
    overall = round(min(100, max(0, overall)), 1)

    # Risk level: Low (high % faithful, few/no flags), Medium, High (possible hallucination)
    n_flagged = len(flagged_sentences)
    if overall >= RISK_LOW_MIN_SCORE and n_flagged == 0:
        risk_level = "Low"
    elif overall >= RISK_MEDIUM_MIN_SCORE and n_flagged <= 1:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return {
        "overall_faithfulness_score": overall,
        "flagged_sentences": flagged_sentences,
        "risk_level": risk_level,
    }
