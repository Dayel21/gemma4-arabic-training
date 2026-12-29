#!/usr/bin/env python3
"""Build and clean an MSA + Gulf Arabic training dataset for Gemma 4 E4B.

Mixes the curated spoken-style seed JSONL with optional open Hugging Face
Arabic datasets, strips markdown formatting so model outputs read cleanly via
TTS, applies dialect balancing, and writes a deterministic shuffled JSONL.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_SYSTEM_PROMPT = (
    "أنت مساعد ذكي يتحدث العربية الفصحى واللهجة الخليجية بطلاقة وطبيعية. "
    "جاوب بنفس أسلوب ولهجة المتحدث بصياغة سلسة وواضحة مناسبة للنطق الصوتي "
    "المباشر دون رموز تنسيق."
)

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`]+)`")
HEADING_RE = re.compile(r"^\s*#{1,6}\s+", re.MULTILINE)
BULLET_RE = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)
NUMBERED_LIST_RE = re.compile(r"^\s*\d+[\.\)]\s+", re.MULTILINE)
BOLD_ITALIC_RE = re.compile(r"\*{1,3}([^*]+)\*{1,3}")
UNDER_EMPH_RE = re.compile(r"_{1,2}([^_]+)_{1,2}")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
MULTI_NEWLINE_RE = re.compile(r"\n{2,}")

GULF_MARKERS = (
    "وش",
    "ايش",
    "إيش",
    "شلون",
    "شخبارك",
    "الحين",
    "ودي",
    "أبشر",
    "ابشر",
    "ما قصرت",
    "يا طويل العمر",
    "لا تشيل هم",
    "الصدق",
    "على حسب",
    "خلك",
    "تبي",
    "تبغى",
    "مب",
    "ما في",
    "مافي",
    "عشان",
    "ليه",
    "كذا",
    "هذي",
    "واجد",
    "مرة",
    "زين",
    "طيب",
    "خلنا",
    "يبي",
    "تقدر",
)


def clean_for_speech(text: str) -> str:
    """Strip markdown artifacts and normalize punctuation for TTS output."""
    if not text:
        return ""
    out = CODE_BLOCK_RE.sub(" ", text)
    out = URL_RE.sub("", out)
    out = INLINE_CODE_RE.sub(r"\1", out)
    out = HEADING_RE.sub("", out)
    out = BOLD_ITALIC_RE.sub(r"\1", out)
    out = UNDER_EMPH_RE.sub(r"\1", out)
    out = BULLET_RE.sub("", out)
    out = NUMBERED_LIST_RE.sub("", out)
    # Remove any stray markdown symbols left behind.
    out = out.replace("**", "").replace("*", "").replace("#", "").replace("`", "")
    # Normalize common punctuation into Arabic-friendly forms.
    out = re.sub(r"\s*,\s*(?=[\u0600-\u06FF])", "، ", out)
    out = re.sub(r"(?<=[\u0600-\u06FF])\s*,\s*", "، ", out)
    out = re.sub(r"(?<=[\u0600-\u06FF])\s*;\s*", "؛ ", out)
    out = re.sub(r"(?<=[\u0600-\u06FF])\s*\?\s*", "؟ ", out)
    out = MULTI_NEWLINE_RE.sub(" ", out)
    out = out.replace("\n", " ")
    out = MULTI_SPACE_RE.sub(" ", out)
    out = re.sub(r"\s+([،؛؟.!:])", r"\1", out)
    return out.strip()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            convos = obj.get("conversations")
            if not isinstance(convos, list) or len(convos) < 2:
                raise ValueError(f"{path}:{line_no}: invalid conversations list")
            cleaned_convos = []
            for turn in convos:
                role = turn.get("role", "").strip()
                content = str(turn.get("content", "")).strip()
                if role not in {"system", "user", "assistant"} or not content:
                    raise ValueError(f"{path}:{line_no}: invalid turn {turn}")
                if role == "assistant":
                    content = clean_for_speech(content)
                cleaned_convos.append({"role": role, "content": content})
            if not any(t["role"] == "assistant" for t in cleaned_convos):
                raise ValueError(f"{path}:{line_no}: missing assistant turn")
            records.append(
                {
                    "dialect": str(obj.get("dialect", "msa")).lower(),
                    "category": str(obj.get("category", "general")),
                    "conversations": cleaned_convos,
                }
            )
    return records


def _extract_pair(row: dict[str, Any]) -> tuple[str, str] | None:
    """Extract a (user, assistant) pair from common Hugging Face schemas."""
    # Alpaca-style
    if "instruction" in row and "output" in row:
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        user = f"{inst}\n{inp}".strip() if inp else inst
        if user and out:
            return user, out

    # Conversational / ShareGPT style
    convo_key = next((k for k in ("conversations", "messages") if k in row), None)
    if convo_key and isinstance(row[convo_key], list):
        turns = row[convo_key]
        user_txt = ""
        asst_txt = ""
        for t in turns:
            if not isinstance(t, dict):
                continue
            role = str(t.get("role") or t.get("from") or "").lower()
            text = str(t.get("content") or t.get("value") or "").strip()
            if role in {"user", "human"} and not user_txt:
                user_txt = text
            elif role in {"assistant", "gpt", "model"} and user_txt and not asst_txt:
                asst_txt = text
                break
        if user_txt and asst_txt:
            return user_txt, asst_txt

    # Generic QA style
    if "question" in row and "answer" in row:
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or "").strip()
        if q and a:
            return q, a
    return None


def _has_arabic(text: str) -> bool:
    arabic_chars = sum(1 for ch in text if "\u0600" <= ch <= "\u06FF")
    return arabic_chars >= max(10, int(len(text) * 0.45))


def _looks_gulf(text: str) -> bool:
    return any(marker in text for marker in GULF_MARKERS)


def fetch_open_datasets(max_external: int, seed: int) -> list[dict[str, Any]]:
    """Fetch and clean open Arabic datasets from Hugging Face with safe fallback."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[warn] 'datasets' package not installed; skipping open Hugging Face datasets.")
        return []

    sources = [
        ("FreedomIntelligence/Alpaca-Arabic-GPT4", None, "train", "msa"),
        ("arbml/CIDAR", None, "train", "msa"),
        ("MBZUAI/Bactrian-X", "ar", "train", "msa"),
    ]

    rng = random.Random(seed)
    collected: list[dict[str, Any]] = []
    per_source_cap = max(200, max_external // len(sources))

    for repo, config, split, default_dialect in sources:
        try:
            print(f"[info] Loading {repo} (config={config}, split={split})...")
            ds = load_dataset(repo, config, split=split, streaming=True) if config else load_dataset(repo, split=split, streaming=True)
            kept = 0
            for row in ds:
                if kept >= per_source_cap:
                    break
                pair = _extract_pair(row)
                if not pair:
                    continue
                user_raw, asst_raw = pair
                # Skip code-heavy entries that sound bad when read aloud.
                if "```" in asst_raw:
                    continue
                user_txt = user_raw.strip()
                asst_txt = clean_for_speech(asst_raw)
                if len(user_txt) < 6 or len(asst_txt) < 15 or len(asst_txt) > 900:
                    continue
                if not _has_arabic(user_txt) or not _has_arabic(asst_txt):
                    continue
                dialect = "gulf" if _looks_gulf(user_txt) or _looks_gulf(asst_txt) else default_dialect
                collected.append(
                    {
                        "dialect": dialect,
                        "category": f"open:{repo.split('/')[-1]}",
                        "conversations": [
                            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                            {"role": "user", "content": user_txt},
                            {"role": "assistant", "content": asst_txt},
                        ],
                    }
                )
                kept += 1
            print(f"[info] Kept {kept} clean spoken-style items from {repo}.")
        except Exception as exc:
            print(f"[warn] Skipping {repo} due to error: {exc}")

    rng.shuffle(collected)
    return collected[:max_external]


def balance_records(
    seed_records: list[dict[str, Any]],
    external_records: list[dict[str, Any]],
    balance: str,
    seed_repeat: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    msa_seed = [r for r in seed_records if r["dialect"] == "msa"]
    gulf_seed = [r for r in seed_records if r["dialect"] == "gulf"]
    other_seed = [r for r in seed_records if r["dialect"] not in {"msa", "gulf"}]

    # Upsample seed records so authentic spoken MSA/Gulf dominates.
    if balance == "gulf_heavy":
        msa_mult = max(1, seed_repeat - 1)
        gulf_mult = seed_repeat + 3
        other_mult = seed_repeat
    elif balance == "msa_heavy":
        msa_mult = seed_repeat + 3
        gulf_mult = max(1, seed_repeat - 1)
        other_mult = seed_repeat
    else:
        msa_mult = seed_repeat
        gulf_mult = seed_repeat
        other_mult = seed_repeat

    combined: list[dict[str, Any]] = []
    combined.extend(msa_seed * msa_mult)
    combined.extend(gulf_seed * gulf_mult)
    combined.extend(other_seed * other_mult)

    if external_records:
        ext_msa = [r for r in external_records if r["dialect"] == "msa"]
        ext_gulf = [r for r in external_records if r["dialect"] == "gulf"]
        if balance == "gulf_heavy":
            max_ext_msa = min(len(ext_msa), max(len(gulf_seed) * gulf_mult // 2, 300))
            rng.shuffle(ext_msa)
            combined.extend(ext_msa[:max_ext_msa])
            combined.extend(ext_gulf)
        else:
            combined.extend(external_records)

    rng.shuffle(combined)
    return combined


def parse_args() -> argparse.Namespace:
    default_seed = Path(__file__).resolve().parent.parent / "data" / "arabic_msa_gulf_seed.jsonl"
    parser = argparse.ArgumentParser(description="Build MSA + Gulf Arabic JSONL dataset for Gemma 4 E4B.")
    parser.add_argument("--seed-path", type=Path, default=default_seed, help="Path to curated seed JSONL.")
    parser.add_argument("--extra-jsonl", type=Path, default=None, help="Optional user JSONL to merge.")
    parser.add_argument("--output", type=Path, default=Path("train_arabic_gulf.jsonl"), help="Output JSONL path.")
    parser.add_argument("--seed-only", action="store_true", help="Write only the cleaned seed records (no repeat, no HF).")
    parser.add_argument("--include-open-datasets", action="store_true", help="Download and clean open Arabic HF datasets.")
    parser.add_argument("--max-external", type=int, default=1500, help="Maximum external examples to include.")
    parser.add_argument("--seed-repeat", type=int, default=5, help="Upsample factor for the curated spoken seed.")
    parser.add_argument(
        "--balance",
        choices=("balanced", "gulf_heavy", "msa_heavy"),
        default="balanced",
        help="Target dialect weighting.",
    )
    parser.add_argument("--shuffle-seed", type=int, default=3407, help="Random seed for shuffling.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_records = load_jsonl(args.seed_path)

    if args.extra_jsonl and args.extra_jsonl.exists():
        extra = load_jsonl(args.extra_jsonl)
        print(f"[info] Added {len(extra)} custom records from {args.extra_jsonl}.")
        seed_records.extend(extra)

    if args.seed_only:
        final_records = seed_records
    else:
        external_records = (
            fetch_open_datasets(max_external=args.max_external, seed=args.shuffle_seed)
            if args.include_open_datasets
            else []
        )
        final_records = balance_records(
            seed_records=seed_records,
            external_records=external_records,
            balance=args.balance,
            seed_repeat=args.seed_repeat,
            seed=args.shuffle_seed,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for rec in final_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    counts = Counter(r["dialect"] for r in final_records)
    print(f"[done] Wrote {len(final_records)} records to {args.output}")
    print(f"[stats] Dialect distribution: {dict(counts)}")


if __name__ == "__main__":
    main()
