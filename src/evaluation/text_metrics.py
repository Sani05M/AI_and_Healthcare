"""Language generation metrics: BLEU-1, BLEU-4, ROUGE-L, METEOR, and BERTScore."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence


def _tokenize(text: str) -> list[str]:
    return text.lower().strip().split()


def _ngram_counts(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def _corpus_bleu(references: Sequence[str], hypotheses: Sequence[str], max_n: int) -> float:
    clipped_totals = [0] * max_n
    candidate_totals = [0] * max_n
    ref_len_total = 0
    hyp_len_total = 0

    for ref, hyp in zip(references, hypotheses):
        ref_toks = _tokenize(ref)
        hyp_toks = _tokenize(hyp)
        ref_len_total += len(ref_toks)
        hyp_len_total += len(hyp_toks)
        for n in range(1, max_n + 1):
            hyp_ng = _ngram_counts(hyp_toks, n)
            ref_ng = _ngram_counts(ref_toks, n)
            candidate_totals[n - 1] += sum(hyp_ng.values())
            clipped_totals[n - 1] += sum(min(count, ref_ng[ng]) for ng, count in hyp_ng.items())

    if hyp_len_total == 0:
        return 0.0
    bp = 1.0 if hyp_len_total > ref_len_total else math.exp(1.0 - (ref_len_total / max(1, hyp_len_total)))

    precisions = []
    for c, t in zip(clipped_totals, candidate_totals):
        if t == 0 or c == 0:
            return 0.0
        precisions.append(math.log(c / t))
    return float(bp * math.exp(sum(precisions) / max_n))


def _rouge_l_f1(ref: str, hyp: str) -> float:
    r = _tokenize(ref)
    h = _tokenize(hyp)
    if not r or not h:
        return 0.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            if r[i - 1] == h[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    prec = lcs / len(h)
    rec = lcs / len(r)
    if prec + rec == 0:
        return 0.0
    return float(2.0 * prec * rec / (prec + rec))


def compute_text_metrics(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> dict[str, Any]:
    """Compute BLEU-1, BLEU-4, ROUGE-L, and optional METEOR / BERTScore."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have equal length.")
    if not references:
        raise ValueError("Cannot compute metrics on empty inputs.")

    bleu1 = _corpus_bleu(references, hypotheses, max_n=1)
    bleu4 = _corpus_bleu(references, hypotheses, max_n=4)
    rouge_l_scores = [_rouge_l_f1(r, h) for r, h in zip(references, hypotheses)]
    rouge_l = sum(rouge_l_scores) / len(rouge_l_scores)

    meteor_val: float | None = None
    meteor_backend = "unavailable"
    try:
        import nltk
        from nltk.translate.meteor_score import meteor_score

        m_scores = [meteor_score([_tokenize(r)], _tokenize(h)) for r, h in zip(references, hypotheses)]
        meteor_val = float(sum(m_scores) / len(m_scores))
        meteor_backend = f"nltk=={nltk.__version__}"
    except Exception:
        pass

    bert_f1: float | None = None
    bert_backend = "unavailable"
    try:
        import bert_score

        _, _, f1 = bert_score.score(list(hypotheses), list(references), lang="en", verbose=False)
        bert_f1 = float(f1.mean().item())
        bert_backend = f"bert-score=={bert_score.__version__}"
    except Exception:
        pass

    return {
        "num_samples": len(references),
        "bleu_1": round(bleu1, 6),
        "bleu_4": round(bleu4, 6),
        "rouge_l": round(rouge_l, 6),
        "rouge_l_per_sample": rouge_l_scores,
        "meteor": round(meteor_val, 6) if meteor_val is not None else None,
        "bertscore_f1": round(bert_f1, 6) if bert_f1 is not None else None,
        "backends": {
            "bleu": "builtin_corpus_bleu_v1",
            "rouge_l": "builtin_lcs_f1_v1",
            "meteor": meteor_backend,
            "bertscore": bert_backend,
        },
    }
