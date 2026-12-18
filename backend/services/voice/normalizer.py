"""Dynamic financial domain prompting, structural normalization, and LLM ASR post-correction.

Zero hardcoded companies, phonetic tables, or static years:
- Featured tickers, company names, and spaced-letter ticker regexes are derived
  dynamically from configs/companies.yaml and configs/companies_vn.yaml (SSOT).
- Fiscal year window is computed dynamically from the current UTC calendar year.
- Optional Generative Error Correction (GEC) uses the existing DeepSeek chat adapter
  to fix Vietnamese/English phonetic ASR slips (e.g. tone/homophone errors) with
  strict anti-hallucination guards and automatic offline fallback.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

from backend.core.financial.company_registry import load_company_catalog

logger = logging.getLogger(__name__)

# Universal financial notation & SEC form syntax (company-agnostic)
_STRUCTURAL_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b10[\s\-]?k\b", re.IGNORECASE), "10-K"),
    (re.compile(r"\b10[\s\-]?q\b", re.IGNORECASE), "10-Q"),
    (re.compile(r"\b20[\s\-]?f\b", re.IGNORECASE), "20-F"),
    (re.compile(r"\b8[\s\-]?k\b", re.IGNORECASE), "8-K"),
    (re.compile(r"\bsec\s+edgar\b", re.IGNORECASE), "SEC EDGAR"),
    (re.compile(r"\bv[\s\-.]?n[\s\-.]?30\b", re.IGNORECASE), "VN30"),
    (re.compile(r"\be[\s\-.]?b[\s\-.]?i[\s\-.]?t[\s\-.]?d[\s\-.]?a\b", re.IGNORECASE), "EBITDA"),
    (re.compile(r"\be[\s\-.]?p[\s\-.]?s\b", re.IGNORECASE), "EPS"),
    (re.compile(r"\by[\s\-.]?o[\s\-.]?y\b", re.IGNORECASE), "YoY"),
    (re.compile(r"\bq[\s\-.]?o[\s\-.]?q\b", re.IGNORECASE), "QoQ"),
    (re.compile(r"\bf[\s\-.]?y[\s\-]?(20\d{2})\b", re.IGNORECASE), r"FY\1"),
    (re.compile(r"\bb[\s\-.]?c[\s\-.]?t[\s\-.]?c\b", re.IGNORECASE), "BCTC"),
)

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_SPACE_RE = re.compile(r"\s+([,?.!;:])")
# Exclude short common words that collide with 3-letter spaced ticker spellings
_AMBIGUOUS_SPACED_TICKERS = frozenset({"ALL", "ARE", "CAN", "FOR", "NOW", "ONE", "OUT", "THE", "TWO", "WAS"})

_ASR_CORRECTION_SYSTEM_PROMPT = (
    "You are a strict Speech-to-Text post-processor for a bilingual Vietnamese/English financial research terminal. "
    "Fix phonetic transcription errors, Vietnamese diacritics/homophones, stray pause commas splitting compound terms "
    "(e.g., 'biên lợi nhuận, hoạt động' -> 'biên lợi nhuận hoạt động'), capitalization, and spoken financial terms "
    "(e.g., lợi nhuận ròng, biên lợi nhuận gộp, rủi ro chuỗi cung ứng, báo cáo 10-K/10-Q). "
    "Rules: "
    "1. Preserve the user's exact intent, language, numbers, years, and company tickers. "
    "2. NEVER answer the question, NEVER add explanations, NEVER wrap output in quotes or markdown. "
    "3. Return ONLY the single corrected query sentence."
)


@lru_cache(maxsize=2)
def _load_normalization_rules() -> tuple[tuple[re.Pattern[str], str], ...]:
    """Combine universal financial syntax rules with dynamic catalog spaced-ticker regexes."""
    rules: list[tuple[re.Pattern[str], str]] = list(_STRUCTURAL_RULES)

    seen_tickers: set[str] = set()
    for company in load_company_catalog():
        ticker = str(company.get("ticker", "")).strip().upper()
        if not ticker or ticker in seen_tickers or ticker in _AMBIGUOUS_SPACED_TICKERS:
            continue
        if not (3 <= len(ticker) <= 5 and ticker.isalpha()):
            continue
        seen_tickers.add(ticker)
        spaced = r"[\s\-.]+".join(re.escape(ch) for ch in ticker)
        rules.append((re.compile(rf"\b{spaced}\b", re.IGNORECASE), ticker))

    return tuple(rules)


def _select_featured_companies(max_us: int = 4, max_vn: int = 4) -> tuple[list[str], list[str]]:
    """Select balanced US and VN sample company names & tickers from the live catalog."""
    names: list[str] = []
    tickers: list[str] = []
    us_count = 0
    vn_count = 0

    for entry in load_company_catalog():
        ticker = str(entry.get("ticker", "")).strip().upper()
        name = str(entry.get("name", "")).strip()
        if not ticker:
            continue
        is_vn = (
            str(entry.get("currency", "")).upper() == "VND"
            or str(entry.get("exchange", "")).upper() in ("HOSE", "HNX", "UPCOM")
            or str(entry.get("cik", "")).upper().startswith("VN:")
        )
        if is_vn and vn_count < max_vn:
            vn_count += 1
            tickers.append(ticker)
            if name:
                names.append(name.split("(")[0].strip())
        elif not is_vn and us_count < max_us:
            us_count += 1
            tickers.append(ticker)
            if name:
                names.append(name.split("(")[0].strip())
        if us_count >= max_us and vn_count >= max_vn:
            break

    return names, tickers


@lru_cache(maxsize=8)
def _build_prompt_for_year(current_year: int) -> str:
    """Build a concise (< 100 token) bilingual financial Whisper prompt for the active year window."""
    years_str = ", ".join(str(y) for y in range(current_year - 4, current_year + 1))
    names, tickers = _select_featured_companies()
    names_str = ", ".join(names) if names else ""
    tickers_str = ", ".join(tickers) if tickers else ""

    entity_clause = ""
    if names_str and tickers_str:
        entity_clause = f" của {names_str} ({tickers_str})"
    elif tickers_str:
        entity_clause = f" ({tickers_str})"

    return (
        f"So sánh doanh thu, lợi nhuận, biên lợi nhuận, revenue, operating margin, EBITDA, EPS "
        f"năm {years_str} trong báo cáo tài chính 10-K, 10-Q, 20-F, BCTC, SEC EDGAR, VN30{entity_clause}."
    )


def build_financial_initial_prompt(_language: str = "auto") -> str:
    """Build a dynamic bilingual financial prompt keyed to the current UTC year."""
    return _build_prompt_for_year(datetime.now(UTC).year)


def normalize_financial_transcript(text: str) -> str:
    """Apply universal financial syntax and dynamic catalog ticker normalization."""
    if not text:
        return ""

    cleaned = text.strip()
    for pattern, replacement in _load_normalization_rules():
        cleaned = pattern.sub(replacement, cleaned)

    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    cleaned = _PUNCT_SPACE_RE.sub(r"\1", cleaned)
    return cleaned.strip()


def correct_transcript_with_llm(text: str, llm_adapter: Any | None = None) -> str:
    """Run fast Generative Error Correction via DeepSeek chat adapter with strict offline fallback.

    Fixes Vietnamese phonetic ASR slips and punctuation without maintaining static alias lists.
    Automatically returns the input unchanged when disabled, offline, missing API key, or if
    the LLM response fails length-ratio sanity checks.
    """
    baseline = text.strip()
    if not baseline:
        return ""

    enabled = os.getenv("VOICE_LLM_CORRECTION", "true").strip().lower() in ("1", "true", "yes")
    if not enabled and llm_adapter is None:
        return baseline

    adapter = llm_adapter
    if adapter is None:
        if not os.getenv("DEEPSEEK_API_KEY", "").strip():
            return baseline
        try:
            from backend.ai.llm.factory import LLMFactory

            adapter = LLMFactory.get_adapter("chat")
        except Exception as exc:
            logger.debug("Skipping LLM voice correction (adapter unavailable): %s", exc)
            return baseline

    try:
        from backend.ai.llm.contracts import ChatMessage

        messages = [
            ChatMessage(role="system", content=_ASR_CORRECTION_SYSTEM_PROMPT),
            ChatMessage(role="user", content=baseline),
        ]
        response = adapter.generate(messages=messages, temperature=0.0, max_tokens=200)
        candidate = (getattr(response, "content", "") or "").strip().strip('"').strip("'")
        # Guard against empty output or runaway hallucination (LLM trying to answer the query)
        if not candidate or len(candidate) > max(int(len(baseline) * 1.8), len(baseline) + 40):
            return baseline
        if "\n" in candidate:
            candidate = _WHITESPACE_RE.sub(" ", candidate).strip()
        return normalize_financial_transcript(candidate)
    except Exception as exc:
        logger.warning("LLM voice post-correction failed; falling back to raw ASR transcript: %s", exc)
        return baseline
