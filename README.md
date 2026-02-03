# Decision-Focused Text Summarization System: Case Study

## 1. Project Overview

This system is a decision-support tool that turns long documents into actionable summaries for specific audiences. It does not simply shorten text: it produces multi-level outputs (executive summary, bullet insights, and a detailed abstract) and scores each result for confidence and faithfulness so that busy readers know both how complete the summary is and how much they can trust it without re-reading the source. Role-aware framing (CEO, Analyst, Legal) surfaces the most relevant content for each audience, and a built-in faithfulness and hallucination-risk layer flags sentences that may not be grounded in the original document. The goal is to reduce time spent on long-form reading while making the limits of the summary explicit.

---

## 2. Business Problem

**Volume and attention.** Executives and analysts routinely face reports, memos, and contracts that run to thousands of words. Reading everything in full is often impractical; skipping or skimming risks missing critical details or misreading tone and obligations. A single generic summary does not solve this: different roles need different lenses. A CEO may care most about strategic outcomes and decisions; an analyst about metrics and evidence; a legal or compliance reader about obligations, risks, and terms. One-size-fits-all summarization under-serves these distinct needs.

**Trust and risk.** Summarization systems can introduce content that is not present in the source (hallucination) or paraphrase in ways that change meaning. In business, legal, or regulatory contexts, acting on such errors can lead to incorrect decisions, missed obligations, or compliance issues. Users need to know not only what the summary says but how well it reflects the source and where human review is most important.

---

## 3. Solution Approach

The system is built around three ideas: **decision-focused** output, **role-aware** presentation, and **explicit trust signals**.

- **Decision-focused:** Output is structured for action. An executive gets a one- to two-sentence overview for quick orientation; bullet insights highlight key takeaways; a longer abstract supports deeper review. Users can choose the level of detail they need instead of receiving a single block of text.

- **Role-aware summaries:** The same document is summarized once, but sentence ranking is adjusted by audience. CEO view emphasizes strategy, outcomes, and high-level impact; Analyst view emphasizes data, metrics, and evidence; Legal view emphasizes risks, obligations, and contractual language. The pipeline is shared; only the ranking and framing change.

- **Trust signals:** Confidence and faithfulness are reported separately. Confidence indicates whether the summary is substantial and well-structured; faithfulness indicates how well it is grounded in the source. Sentences with low similarity to the source are flagged for review so users know where to double-check.

---

## 4. System Architecture

**End-to-end flow.** The user pastes source text and selects a role in the browser. The frontend sends a single `POST /api/summarize` request with JSON body `{ text, role }`. The Flask backend parses the request, invokes the NLP pipeline (summarization, then scoring and hallucination detection), and returns a JSON response containing executive summary, bullet insights, detailed abstract, confidence score, faithfulness score, risk level, and any flagged sentences. The frontend renders this response in the results panel: scores with progress bars, faithfulness status and risk badge, flagged list if non-empty, and the three summary blocks. No state is stored server-side; each request is stateless.

**Backend responsibilities.**

- Validate and parse the request (e.g., non-empty text, valid role).
- Call the `nlp` package: role-aware summarizer first, then confidence, then faithfulness-and-hallucination evaluation.
- Expose a single faithfulness score (0–100) as the source of truth for both the progress bar and the Faithfulness Status section.
- Return a well-formed JSON response; do not implement any summarization or scoring logic inside the app layer.

**Frontend responsibilities.**

- Collect input (text, role) and enforce a minimum word count before allowing submit.
- Send the request and display loading/error states.
- Render the API response: scores, risk badge, flagged sentences, and summary blocks. Use only the fields returned by the API (e.g., `faithfulness_score`) for display; do not compute or reinterpret metrics.

**Separation of concerns.** The app module (`app.py`) is a thin HTTP adapter. All NLP logic lives in the `nlp` package (summarizer, roles, scoring), which is importable and testable without Flask. The frontend is a static dashboard that consumes the API; it does not contain scoring or summarization logic. This keeps the system easy to reason about, test, and change: backend changes to thresholds or metrics do not require frontend code changes beyond what is displayed.

---

## 5. NLP Pipeline Walkthrough

The pipeline runs in a fixed order. Each step exists to support either correctness, interpretability, or user trust.

- **Input validation (minimum word constraint).** The frontend requires a minimum word count (e.g., 50 words) before submit. This avoids sending trivial or empty text into the pipeline, which would produce meaningless summaries and misleading scores. The backend does not re-implement this check; it assumes the client has already gated submission.

- **Sentence segmentation.** The source text is split into sentences (NLTK with regex fallback). Everything downstream—ranking, summary assembly, faithfulness evaluation—operates on sentences, not raw text. Segmentation must be consistent so that "summary sentences" and "source sentences" are comparable when evaluating grounding.

- **Extractive summarization logic.** Sentences are scored for importance (TF-IDF relative to the document, with position and length heuristics as fallback). The score answers: "How representative is this sentence of the document?" Higher-scoring sentences are candidates for the summary. No new text is generated; the summary is a selection and ordering of source sentences. This keeps the output traceable and avoids generative hallucination at the sentence level.

- **Role-aware sentence ranking.** The same candidate sentences are re-ranked by role: each sentence gets a role-relevance score (e.g., keyword overlap with CEO, Analyst, or Legal term sets). This score is combined with the base importance score so that the top sentences favor both importance and role fit. The pipeline runs once; only the ranking weights change by role. This gives each audience a tailored view without maintaining separate models.

- **Summary generation (executive, bullets, detailed).** From the (re-)ranked list, the system takes the top 1–2 sentences for the executive summary, the top N for bullet insights, and a longer prefix for the detailed abstract, all in document order for coherence. Three lengths serve different user needs: quick scan, key takeaways, and deeper review.

- **Confidence calculation.** After the summary is built, confidence is computed from coverage (how much of the source is reflected in the summary) and content sufficiency (presence of executive, bullets, abstract). This step exists to answer "Is the summary substantial enough to act on?" without implying that every sentence is grounded in the source.

- **Faithfulness / grounding evaluation.** Each summary sentence is compared to the source (e.g., TF-IDF cosine similarity). A sentence is "faithful" if similarity meets a threshold; the overall faithfulness score is the percentage of summary sentences that meet it. Sentences below a lower threshold are flagged as potential hallucinations and deduplicated. This step exists so users know how much to trust the summary and which sentences to verify manually. Risk level (Low / Medium / High) is derived from the faithfulness score and the number of flagged sentences.

---

## 6. NLP & Modeling Decisions

**Extractive summarization.** The system uses extractive summarization: it selects and orders sentences from the source rather than generating new wording. This choice was made for interpretability and controllability. Every summary sentence can be traced back to the document; there is no generative model that might invent phrases. For internal or regulated use, this traceability supports accountability and review.

**Interpretability.** Sentence importance is driven by TF-IDF (and position/length heuristics when needed). Role-aware ranking is driven by explicit keyword sets per role. Faithfulness is evaluated with per-sentence similarity to the source (TF-IDF cosine similarity). These components are inspectable and adjustable without dealing with black-box generative models.

**Strict faithfulness thresholds.** A sentence is considered faithful only if its similarity to the source meets a defined threshold (e.g., 0.7). The overall faithfulness score is the percentage of summary sentences that meet this bar, not the average similarity. Sentences below a lower threshold (e.g., 0.35) are flagged as potential hallucinations. These thresholds are conservative by design: the system prefers flagging borderline content over assuring users that uncertain sentences are safe.

---

## Design Decisions & Trade-offs

**Why extractive over purely abstractive.** Abstractive summarization can produce fluent, short text but often at the cost of faithfulness and traceability. The system prioritizes interpretability and accountability: every summary sentence is a direct quote from the source, so users and auditors can verify claims. The trade-off is less compression and no "smoothing" of awkward source phrasing; the benefit is lower hallucination risk and clear provenance.

**Why interpretability was prioritized.** The pipeline uses explicit, inspectable components: TF-IDF for importance, keyword sets for roles, cosine similarity for faithfulness. There are no hidden heuristics or opaque models. Thresholds and keyword sets can be tuned or audited without reverse-engineering a black box. This is intentional for internal or regulated settings where "why did this sentence get flagged?" must be answerable.

**Why strict faithfulness thresholds were used.** A single average similarity score can mask a mix of well-grounded and poorly grounded sentences. The system uses a binary bar per sentence (faithful or not) and reports the percentage that clear it. Sentences below a lower bar are flagged. This surfaces risk instead of averaging it away; users see which parts of the summary need verification.

**What was intentionally not done.** There is no automatic learning from user feedback or from domain data; thresholds and role keywords are fixed. There are no hidden or undocumented heuristics that change behavior over time. The system does not auto-tune to "look good" on a single metric; it is designed to be predictable and auditable.

---

## 7. Confidence vs Faithfulness

**Confidence** answers: *Did we produce a substantial summary?* It combines coverage (how much of the source is reflected in the summary) and content sufficiency (e.g., presence of an executive summary, bullets, and abstract). High confidence means the output is coherent and structurally complete enough to act on. It does **not** guarantee that every claim is grounded in the source.

**Faithfulness** answers: *Does the summary stay true to the source?* It is computed as the percentage of summary sentences whose similarity to the source meets the faithful-sentence threshold. Low faithfulness means more sentences fall below that bar and more may be paraphrased or unsupported. The system also flags the worst-offending sentences for review.

**Why both are necessary.** A summary can have high confidence (long, well-structured, covering many topics) but low faithfulness (e.g., heavy paraphrasing or unsupported claims). Conversely, a short, faithful summary might have lower confidence because it omits content. Reporting both lets users decide: "Do I have enough to act?" (confidence) and "Do I need to verify against the source?" (faithfulness and flagged sentences). This separation improves trust and safety by making the limits of the system explicit.

---

## 8. Evaluation & Validation

- **Minimum word constraint:** The frontend requires a minimum word count (e.g., 50 words) before submission to avoid trivial or empty inputs and meaningless scores.

- **Threshold-based faithfulness:** Faithfulness is not an average of similarity scores; it is the proportion of sentences that meet the faithful-sentence threshold. This aligns the metric with a binary notion of "grounded vs not" per sentence.

- **Sentence-level review:** Low-similarity sentences are identified, deduplicated, and shown in a "Sentences to review" list so users can verify them against the source. Order of presentation follows the order of appearance in the summary.

- **Manual verification:** Correctness and usefulness have been checked with manual test cases: varied document lengths, different roles, and edge cases (e.g., very short input, repetitive text) to ensure scores and flags behave as intended and the UI reflects backend outputs.

---

## 9. Key Results

- The system successfully produces multi-level, role-aware summaries from long input (1000+ words supported) with a single pipeline and no external summarization APIs.

- It separates confidence (summary quality and coverage) from faithfulness (source grounding) and exposes a single faithfulness score (0–100) and risk level (Low / Medium / High) so users can gauge trust at a glance.

- It intentionally flags sentences with low similarity to the source as potential hallucinations, reducing the risk that users treat unsupported or heavily paraphrased content as fact without checking.

- In practice, users can use the executive summary for quick decisions, bullets for scanning, and the detailed abstract for deeper review, while the faithfulness status and flagged list direct attention to passages that merit re-reading in the original document. This reduces time spent on full-document review without hiding uncertainty.

---

## 10. Limitations

- **Paraphrase sensitivity:** Similarity is driven by lexical and TF-IDF overlap. Legitimate paraphrases that preserve meaning but change wording can score lower and be flagged. The system may over-flag in such cases.

- **No real-time learning:** Thresholds and role keywords are fixed. There is no adaptation to user feedback or domain-specific data.

- **Human judgment required:** The system is a decision-support tool. It does not replace reading the source for high-stakes decisions; it highlights what to read and what to verify.

---

## 11. Future Improvements

- **Threshold tuning:** Calibrate the faithful-sentence and hallucination thresholds on domain-specific or labeled data to improve precision and recall of the faithfulness and flagging behavior.

- **Better semantic similarity:** Incorporate lightweight sentence embeddings or domain-appropriate similarity models to better handle paraphrasing while still flagging truly unsupported content.

- **Additional roles:** Extend the role set (e.g., Operations, Risk, HR) with corresponding keyword sets and descriptions so more audiences can use role-aware summaries.

---

## 12. Failure Modes & Safeguards

**Short inputs.** Very short text yields few sentences and little variation in importance or similarity; summaries can feel redundant and scores can be noisy. The minimum word constraint at submit reduces the chance of trivial input. The system does not invent content to "fill" a summary; it only selects from what is present.

**Heavy paraphrasing.** Similarity is lexical and TF-IDF-based. Sentences that paraphrase the source well but use different wording can score below the faithful threshold and be flagged. The system may over-flag in such cases. The safeguard is that flagged sentences are presented as "review recommended," not "incorrect"; the user can confirm that a paraphrase is acceptable.

**Overconfident but weakly grounded summaries.** A long, well-structured summary can have high confidence (good coverage, all sections present) but low faithfulness (many sentences below the similarity bar). The system does not hide this: confidence and faithfulness are reported separately, and low faithfulness triggers a risk badge and the flagged-sentences list. Users are directed to verify rather than trust the summary blindly.

**Surfacing instead of hiding.** When the system is uncertain (e.g., low faithfulness, many flagged sentences), it exposes that uncertainty through the risk level, the faithfulness score, and the list of sentences to review. The goal is to make failure modes visible so that users can adjust their trust and review effort accordingly.

---

## 13. User Experience Considerations

**Why multi-level summaries.** Different decisions need different depths. A quick "go / no-go" benefits from a one- to two-sentence executive summary; scanning for key points benefits from bullets; deeper review benefits from a longer abstract. Presenting all three lets the user choose the right level instead of forcing a single length.

**Why role-awareness.** The same document can support strategic, analytical, or legal questions. Role-aware ranking surfaces the most relevant sentences for the chosen audience without building separate pipelines. The user selects the lens once; the summary is tailored to that lens.

**Why confidence and faithfulness are shown separately.** They answer different questions. Confidence: "Do I have enough summary to act?" Faithfulness: "Can I trust it without re-reading the source?" Showing both avoids false assurance (e.g., a long summary that is poorly grounded) and supports informed decisions about when to verify.

**Why tooltips were added.** Non-technical users may not know what "confidence" or "faithfulness" means. Short tooltips (e.g., next to the score labels) explain each metric in plain language so that the dashboard is self-explanatory without external documentation.

---

## 14. Real-World Applicability

**Where it could be used.** The system is suited to internal or early-stage use cases where long documents (reports, memos, contracts, policy drafts) need to be summarized for different audiences. Example contexts: executive briefing packs, compliance or legal review queues, analyst report triage. It is not intended for real-time news or highly dynamic content without further adaptation.

**What kinds of decisions it supports.** It supports decisions that depend on understanding long text quickly: whether to read the full document, which sections to prioritize, and which claims to verify against the source. It does not make decisions on behalf of the user; it structures and scores the summary so the user can decide with clearer information.

**Positioned as decision support, not automation.** The system highlights uncertainty (low faithfulness, flagged sentences) and does not hide it. It is designed to reduce reading time and direct attention, not to replace human judgment for high-stakes or legally binding decisions. Users are expected to use the summary as an aid and to verify flagged or critical content against the source when needed.

---

## Setup and Usage

**Requirements:** Python 3.8+, Flask, NLTK, scikit-learn (see `requirements.txt`).

1. Create and activate a virtual environment, then install dependencies:

   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   # source venv/bin/activate  # macOS/Linux
   pip install -r requirements.txt
   ```

2. Run the application:

   ```bash
   python app.py
   ```

3. Open http://localhost:5000. Paste long text, select an audience (CEO, Analyst, or Legal), and click **Generate Summary**. Review the executive summary, bullet insights, detailed abstract, confidence and faithfulness scores, and any flagged sentences.
