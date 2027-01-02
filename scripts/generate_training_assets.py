#!/usr/bin/env python3
"""Generate self-contained Google Colab notebooks for Gemma 4 E4B (Uncensored)
MSA + Gulf Arabic fine-tuning and custom Arabic voice training (XTTS-v2 + Piper ONNX).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
NOTEBOOKS_DIR = ROOT / "notebooks"


def _to_source_lines(text: str) -> list[str]:
    text = text.strip("\n") + "\n"
    return [line + "\n" for line in text.split("\n")[:-1]]


def md_cell(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _to_source_lines(text),
    }


def code_cell(code: str, title: str | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if title:
        meta["cellView"] = "form"
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": _to_source_lines(code),
    }


def make_notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "cells": cells,
    }


def validate_notebook_ast(nb: dict[str, Any], name: str) -> None:
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        raw = "".join(cell["source"])
        cleaned_lines = []
        skip_cell_magic = False
        for line in raw.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("%%"):
                skip_cell_magic = True
                break
            if stripped.startswith(("!", "%")):
                cleaned_lines.append("")
            else:
                cleaned_lines.append(line)
        if skip_cell_magic:
            continue
        code = "\n".join(cleaned_lines)
        try:
            ast.parse(code, filename=f"{name}[cell_{idx}]")
        except SyntaxError as exc:
            raise SyntaxError(f"AST error in {name} cell {idx}: {exc}") from exc
        if "{{" in raw or "}}" in raw:
            raise ValueError(f"Literal double brace found in {name} cell {idx}")


def build_gemma4_notebook(seed_lines: list[str]) -> dict[str, Any]:
    embedded_seed_py = "EMBEDDED_SEED_LINES = [\n" + "\n".join(
        f"    {repr(line)}," for line in seed_lines
    ) + "\n]"

    # Shared self-healing config loader for Cells 2-7 (no outer f-string interpolation)
    self_heal_gemma_config_py = """import json as _json
import os as _os
import shutil as _shutil
from pathlib import Path as _Path

_GEMMA_CFG_PATH = _Path("/content/gemma4_config.json")
_DEFAULT_DRIVE_OUT = "/content/drive/MyDrive/Gemma4_Uncensored_Arabic"
_DEFAULT_PRESETS = [
    "huihui-ai/Huihui-gemma-4-E4B-it-abliterated",
    "prithivMLmods/gemma-4-E4B-it-Uncensored-MAX",
    "llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic",
    "InfinimindCreations/gemma-4-E4B-it-uncensored",
    "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive",
    "unsloth/gemma-4-E4B-it",
    "unsloth/gemma-4-E2B-it",
]

_gcfg = {}
if _GEMMA_CFG_PATH.exists():
    try:
        _gcfg = _json.loads(_GEMMA_CFG_PATH.read_text(encoding="utf-8"))
    except Exception:
        _gcfg = {}

_want_drive = bool(globals().get("SAVE_TO_DRIVE", _gcfg.get("SAVE_TO_DRIVE", True)))
_drive_out_guess = str(globals().get("DRIVE_OUTPUT_DIR", _gcfg.get("DRIVE_OUTPUT_DIR", _DEFAULT_DRIVE_OUT)))

if _want_drive and not _Path("/content/drive/MyDrive").exists():
    try:
        from google.colab import drive as _drive
        _drive.mount("/content/drive")
    except Exception as _mnt_exc:
        print(f"⚠️ تعذّر ربط Google Drive تلقائياً: {_mnt_exc}")

_drive_cfg_path = _Path(_drive_out_guess) / "gemma4_config.json"
if not _gcfg and _want_drive and _drive_cfg_path.exists():
    try:
        _gcfg = _json.loads(_drive_cfg_path.read_text(encoding="utf-8"))
        _GEMMA_CFG_PATH.write_text(_json.dumps(_gcfg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"♻️ تم استرجاع إعدادات التدريب تلقائياً من Google Drive: {_drive_cfg_path}")
    except Exception:
        _gcfg = {}

if "BASE_MODEL" not in globals():
    BASE_MODEL = _gcfg.get("BASE_MODEL", _DEFAULT_PRESETS[0])
if "CUSTOM_MODEL_PATH" not in globals():
    CUSTOM_MODEL_PATH = _gcfg.get("CUSTOM_MODEL_PATH", "")
if "DATASET_MODE" not in globals():
    DATASET_MODE = _gcfg.get("DATASET_MODE", "البذرة المتقنة + بيانات عربية مفتوحة (موصى به)")
if "DIALECT_BALANCE" not in globals():
    DIALECT_BALANCE = _gcfg.get("DIALECT_BALANCE", "متوازن: فصحى + خليجي (50/50)")
if "NUM_EPOCHS" not in globals():
    NUM_EPOCHS = int(_gcfg.get("NUM_EPOCHS", 1))
if "LORA_RANK" not in globals():
    LORA_RANK = int(_gcfg.get("LORA_RANK", 16))
if "LEARNING_RATE" not in globals():
    LEARNING_RATE = float(_gcfg.get("LEARNING_RATE", 2e-4))
if "MAX_EXTERNAL_SAMPLES" not in globals():
    MAX_EXTERNAL_SAMPLES = int(_gcfg.get("MAX_EXTERNAL_SAMPLES", 600))
if "SEED_REPEAT" not in globals():
    SEED_REPEAT = int(_gcfg.get("SEED_REPEAT", 4))
if "EXPORT_FORMAT" not in globals():
    EXPORT_FORMAT = _gcfg.get("EXPORT_FORMAT", "GGUF Q4_K_M للجوال (~4.5GB) + LoRA")
if "SAVE_TO_DRIVE" not in globals():
    SAVE_TO_DRIVE = bool(_gcfg.get("SAVE_TO_DRIVE", True))
if "DRIVE_OUTPUT_DIR" not in globals():
    DRIVE_OUTPUT_DIR = _gcfg.get("DRIVE_OUTPUT_DIR", _DEFAULT_DRIVE_OUT)
if "AUTO_DISCONNECT_GPU" not in globals():
    AUTO_DISCONNECT_GPU = bool(_gcfg.get("AUTO_DISCONNECT_GPU", True))

SELECTED_MODEL = str(_gcfg.get("SELECTED_MODEL") or CUSTOM_MODEL_PATH.strip() or BASE_MODEL)
if CUSTOM_MODEL_PATH.strip():
    SELECTED_MODEL = CUSTOM_MODEL_PATH.strip()
MAX_SEQ_LENGTH = int(_gcfg.get("MAX_SEQ_LENGTH", 2048))

if SAVE_TO_DRIVE and _Path("/content/drive/MyDrive").exists():
    _os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
    if _GEMMA_CFG_PATH.exists():
        try:
            _shutil.copy2(str(_GEMMA_CFG_PATH), str(_Path(DRIVE_OUTPUT_DIR) / "gemma4_config.json"))
        except Exception:
            pass
"""

    ensure_gemma4_packages_py = """def ensure_gemma4_packages():
    import importlib as _importlib
    import importlib.metadata as _md
    import importlib.util as _util
    import os as _os
    import subprocess as _subprocess
    import sys as _sys

    _has_unsloth = _util.find_spec("unsloth") is not None
    try:
        _tf_ver = _md.version("transformers")
    except Exception:
        _tf_ver = ""

    if _has_unsloth and _tf_ver == "5.5.0":
        print("⚡ مكتبات Unsloth و transformers==5.5.0 مثبّتة وجاهزة مسبقاً — تم تخطي إعادة التثبيت.")
    else:
        def _pip_run(args):
            cmd = [_sys.executable, "-m", "pip", "install", "-q"] + args
            print("▶", " ".join(cmd))
            _subprocess.check_call(cmd)

        in_colab = "COLAB_" in "".join(_os.environ.keys())
        if in_colab:
            _pip_run(["sentencepiece<0.2.3", "protobuf", "datasets==4.3.0", "huggingface_hub>=0.34.0", "hf_transfer"])
            _pip_run(["--no-deps", "unsloth_zoo", "bitsandbytes", "accelerate", "peft", "trl", "triton", "unsloth"])
            _subprocess.check_call(["unsloth", "install-kernels"])
            _pip_run(["--no-deps", "--upgrade", "torchao>=0.16.0", "timm"])
        else:
            _pip_run(["unsloth", "timm"])

        _pip_run(["--no-deps", "transformers==5.5.0", "tokenizers>=0.22.0,<=0.23.0"])
        _pip_run(["huggingface_hub>=1.5.0,<2.0"])

        import torch as _torch_tmp
        try:
            _tv = tuple(int(x) for x in _md.version("torch").split("+")[0].split(".")[:2])
        except Exception:
            _tv = (2, 11)
        _torchcodec = {
            (2, 11): "torchcodec>=0.11.0",
            (2, 10): "torchcodec==0.10.*",
            (2, 9): "torchcodec==0.9.*",
            (2, 8): "torchcodec==0.7.*",
            (2, 7): "torchcodec==0.5.*",
        }.get(_tv, "torchcodec>=0.12.0" if _tv >= (2, 12) else "torchcodec")
        try:
            if _util.find_spec("torchcodec") is None and _torch_tmp.__version__:
                _pip_run([_torchcodec])
        except Exception as _exc:
            print(f"⚠️ تعذر تثبيت {_torchcodec} (غير ضروري للتدريب النصي): {_exc}")
        _importlib.invalidate_caches()

    import torch as _torch
    _torch._dynamo.config.recompile_limit = 64
"""

    cell4_code = (
        "# @title بناء وتنظيف مجموعة البيانات وتطبيق قالب Gemma 4\n"
        + self_heal_gemma_config_py
        + "\nimport json\nimport random\nimport re\nfrom collections import Counter\nfrom pathlib import Path\nfrom datasets import Dataset, load_dataset\n\n"
        + "_tok = globals().get(\"tokenizer\")\n"
        + "if _tok is None:\n"
        + "    raise RuntimeError(\"لم يتم تحميل النموذج والمحزّم (tokenizer) بعد — شغّل الخلية رقم 3 أولاً ثم أعد تشغيل هذه الخلية.\")\n\n"
        + "DEFAULT_SYSTEM_PROMPT = (\n"
        + "    \"أنت مساعد ذكي يتحدث العربية الفصحى واللهجة الخليجية بطلاقة وطبيعية. \"\n"
        + "    \"جاوب بنفس أسلوب ولهجة المتحدث بصياغة سلسة وواضحة مناسبة للنطق الصوتي \"\n"
        + "    \"المباشر دون رموز تنسيق.\"\n"
        + ")\n\n"
        + embedded_seed_py
        + "\n\n"
        + """def clean_for_speech(text: str) -> str:
    if not text:
        return ""
    out = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    out = re.sub(r"https?://\\S+|www\\.\\S+", "", out, flags=re.IGNORECASE)
    out = re.sub(r"`([^`]+)`", r"\\1", out)
    out = re.sub(r"^\\s*#{1,6}\\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"\\*{1,3}([^*]+)\\*{1,3}", r"\\1", out)
    out = re.sub(r"_{1,2}([^_]+)_{1,2}", r"\\1", out)
    out = re.sub(r"^\\s*[-*•]\\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\\s*\\d+[\\.\\)]\\s+", "", out, flags=re.MULTILINE)
    out = out.replace("**", "").replace("*", "").replace("#", "").replace("`", "")
    out = re.sub(r"(?<=[\\u0600-\\u06FF])\\s*,\\s*", "، ", out)
    out = re.sub(r"(?<=[\\u0600-\\u06FF])\\s*;\\s*", "؛ ", out)
    out = re.sub(r"(?<=[\\u0600-\\u06FF])\\s*\\?\\s*", "؟ ", out)
    out = re.sub(r"\\s+", " ", out)
    out = re.sub(r"\\s+([،؛؟.!:])", r"\\1", out)
    return out.strip()

GULF_MARKERS = (
    "وش", "ايش", "إيش", "شلون", "شخبارك", "الحين", "ودي", "أبشر", "ابشر",
    "ما قصرت", "يا طويل العمر", "لا تشيل هم", "الصدق", "على حسب", "خلك",
    "تبي", "تبغى", "مب", "مافي", "عشان", "كذا", "واجد", "زين", "خلنا",
)

def has_arabic(text: str) -> bool:
    ar = sum(1 for ch in text if "\\u0600" <= ch <= "\\u06FF")
    return ar >= max(10, int(len(text) * 0.45))

def load_seed_records(path: Path):
    if not path.exists():
        path.write_text("\\n".join(EMBEDDED_SEED_LINES) + "\\n", encoding="utf-8")
        print(f"📝 تم إنشاء ملف البذرة تلقائياً: {path} ({len(EMBEDDED_SEED_LINES)} محادثة)")
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        obj = json.loads(raw)
        convos = []
        for t in obj["conversations"]:
            role = t["role"]
            content = clean_for_speech(t["content"]) if role == "assistant" else t["content"].strip()
            convos.append({"role": role, "content": content})
        rows.append({"dialect": obj.get("dialect", "msa"), "conversations": convos})
    return rows

def extract_pair(row):
    if "instruction" in row and "output" in row:
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        return (f"{inst}\\n{inp}".strip() if inp else inst), out
    for key in ("conversations", "messages"):
        if key in row and isinstance(row[key], list):
            u, a = "", ""
            for t in row[key]:
                if not isinstance(t, dict):
                    continue
                role = str(t.get("role") or t.get("from") or "").lower()
                val = str(t.get("content") or t.get("value") or "").strip()
                if role in ("user", "human") and not u:
                    u = val
                elif role in ("assistant", "gpt", "model") and u and not a:
                    a = val
                    break
            if u and a:
                return u, a
    if "question" in row and "answer" in row:
        return str(row["question"]).strip(), str(row["answer"]).strip()
    return None

seed_path = Path("/content/arabic_msa_gulf_seed.jsonl")
seed_records = []

if DATASET_MODE == "ملف JSONL خاص أرفعه بنفسي":
    from google.colab import files
    uploaded = files.upload()
    if not uploaded:
        raise ValueError("لم يتم رفع أي ملف JSONL.")
    fname = next(iter(uploaded.keys()))
    seed_records = load_seed_records(Path(fname))
else:
    seed_records = load_seed_records(seed_path)

external_records = []
if "بيانات عربية مفتوحة" in DATASET_MODE:
    sources = [
        ("FreedomIntelligence/Alpaca-Arabic-GPT4", None, "train"),
        ("arbml/CIDAR", None, "train"),
        ("MBZUAI/Bactrian-X", "ar", "train"),
    ]
    per_src = max(200, int(MAX_EXTERNAL_SAMPLES) // len(sources))
    for repo, cfg, split in sources:
        try:
            print(f"🌐 سحب عينات من {repo} ...")
            ds_stream = load_dataset(repo, cfg, split=split, streaming=True) if cfg else load_dataset(repo, split=split, streaming=True)
            kept = 0
            for item in ds_stream:
                if kept >= per_src:
                    break
                pair = extract_pair(item)
                if not pair:
                    continue
                u, a_raw = pair
                if "```" in a_raw:
                    continue
                a = clean_for_speech(a_raw)
                if len(u) < 6 or len(a) < 15 or len(a) > 900:
                    continue
                if not has_arabic(u) or not has_arabic(a):
                    continue
                d_label = "gulf" if any(m in u or m in a for m in GULF_MARKERS) else "msa"
                external_records.append({
                    "dialect": d_label,
                    "conversations": [
                        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": a},
                    ],
                })
                kept += 1
            print(f"   ✓ أُخذت {kept} عينة نظيفة من {repo}")
        except Exception as exc:
            print(f"   ⚠️ تم تخطي {repo}: {exc}")

rng = random.Random(3407)
msa_seed = [r for r in seed_records if r["dialect"] == "msa"]
gulf_seed = [r for r in seed_records if r["dialect"] == "gulf"]
other_seed = [r for r in seed_records if r["dialect"] not in ("msa", "gulf")]

if "الخليجية" in DIALECT_BALANCE:
    msa_m, gulf_m = max(1, SEED_REPEAT - 1), SEED_REPEAT + 3
elif "الفصحى" in DIALECT_BALANCE:
    msa_m, gulf_m = SEED_REPEAT + 3, max(1, SEED_REPEAT - 1)
else:
    msa_m, gulf_m = SEED_REPEAT, SEED_REPEAT

combined = (msa_seed * msa_m) + (gulf_seed * gulf_m) + (other_seed * SEED_REPEAT)
if external_records:
    ext_msa = [r for r in external_records if r["dialect"] == "msa"]
    ext_gulf = [r for r in external_records if r["dialect"] == "gulf"]
    if "الخليجية" in DIALECT_BALANCE:
        rng.shuffle(ext_msa)
        combined.extend(ext_msa[:min(len(ext_msa), max(len(gulf_seed) * gulf_m // 2, 300))])
        combined.extend(ext_gulf)
    else:
        combined.extend(external_records)

rng.shuffle(combined)
print("📊 توزيع اللهجات قبل التنسيق:", dict(Counter(r["dialect"] for r in combined)))

def to_gemma4_text(convo):
    return _tok.apply_chat_template(
        convo,
        tokenize=False,
        add_generation_prompt=False,
    )

dataset = Dataset.from_list([
    {"text": to_gemma4_text(r["conversations"])}
    for r in combined
])
print(f"✅ إجمالي أمثلة التدريب الجاهزة: {len(dataset)}")
print("\\n--- مثال من النص المنسّق ---")
print(dataset[0]["text"][:450])
"""
    )

    cells = [
        md_cell(
            """# تدريب Gemma 4 E4B (Uncensored) على الفصحى واللهجة الخليجية

هذا النوتبوك جاهز للتشغيل **مباشرة من متصفح الجوال** على **Google Colab** مع **حفظ واسترجاع تلقائي للإعدادات والـ LoRA في Google Drive** حتى لو أُعيد تشغيل الجلسة على الجوال!
إذا كان لديك اشتراك **Gemini Pro (Google AI Pro)** ستحصل تلقائياً على **200 وحدة حوسبة شهرية في Colab** تتيح لك اختيار كروت **`L4 GPU` أو `A100 GPU`** (يخلص التدريب في ~15–20 دقيقة تقريباً) بالإضافة إلى **`T4 GPU`**.

### خطوات سريعة من جوالك:
1. من القائمة العلوية اختر: **Runtime ← Change runtime type ← L4 GPU** (أو **`A100 GPU`** لمشتركي Gemini Pro، أو **`T4 GPU`**).
2. في الخلية الأولى بالأسفل يمكنك **تحديد النسخة (Uncensored)** التي تريد تدريبها أو كتابة أي مسار مخصص.
3. اضغط **Runtime ← Run all** واتركه يعمل حتى يحفظ النسخة المدربة تلقائياً في **Google Drive** ثم يفصل الجلسة للحفاظ على رصيد وحداتك.

> **تنبيه مهم:** هذه الصفحة مخصصة للتدريب فقط (تصدير `GGUF` / `SafeTensors` / `LoRA`)."""
        ),
        code_cell(
            """# @title 1️⃣ إعدادات التدريب وتحديد النسخة (عدّل ما يناسبك ثم شغّل الكل)
import json
from pathlib import Path

BASE_MODEL = "huihui-ai/Huihui-gemma-4-E4B-it-abliterated" # @param ["huihui-ai/Huihui-gemma-4-E4B-it-abliterated", "prithivMLmods/gemma-4-E4B-it-Uncensored-MAX", "llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic", "InfinimindCreations/gemma-4-E4B-it-uncensored", "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive", "unsloth/gemma-4-E4B-it", "unsloth/gemma-4-E2B-it"]
CUSTOM_MODEL_PATH = "" # @param {type:"string"}
DATASET_MODE = "البذرة المتقنة + بيانات عربية مفتوحة (موصى به)" # @param ["البذرة المتقنة + بيانات عربية مفتوحة (موصى به)", "البذرة المتقنة فقط (سريع)", "ملف JSONL خاص أرفعه بنفسي"]
DIALECT_BALANCE = "متوازن: فصحى + خليجي (50/50)" # @param ["متوازن: فصحى + خليجي (50/50)", "تركيز أكبر على اللهجة الخليجية (70/30)", "تركيز أكبر على الفصحى (70/30)"]
NUM_EPOCHS = 1 # @param {type:"slider", min:1, max:5, step:1}
LORA_RANK = 16 # @param [8, 16, 32] {type:"raw"}
LEARNING_RATE = 2e-4 # @param {type:"number"}
MAX_EXTERNAL_SAMPLES = 600 # @param {type:"slider", min:300, max:3000, step:300}
SEED_REPEAT = 4 # @param {type:"slider", min:1, max:10, step:1}
EXPORT_FORMAT = "GGUF Q4_K_M للجوال (~4.5GB) + LoRA" # @param ["GGUF Q4_K_M للجوال (~4.5GB) + LoRA", "GGUF Q8_0 عالي الدقة (~8GB) + LoRA", "Merged 16-bit SafeTensors + LoRA", "LoRA Adapter فقط"]
SAVE_TO_DRIVE = True # @param {type:"boolean"}
DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/Gemma4_Uncensored_Arabic" # @param {type:"string"}
AUTO_DISCONNECT_GPU = True # @param {type:"boolean"}

SELECTED_MODEL = CUSTOM_MODEL_PATH.strip() or BASE_MODEL
MAX_SEQ_LENGTH = 2048

_cfg_payload = {
    "BASE_MODEL": BASE_MODEL,
    "CUSTOM_MODEL_PATH": CUSTOM_MODEL_PATH,
    "SELECTED_MODEL": SELECTED_MODEL,
    "DATASET_MODE": DATASET_MODE,
    "DIALECT_BALANCE": DIALECT_BALANCE,
    "NUM_EPOCHS": int(NUM_EPOCHS),
    "LORA_RANK": int(LORA_RANK),
    "LEARNING_RATE": float(LEARNING_RATE),
    "MAX_EXTERNAL_SAMPLES": int(MAX_EXTERNAL_SAMPLES),
    "SEED_REPEAT": int(SEED_REPEAT),
    "EXPORT_FORMAT": EXPORT_FORMAT,
    "SAVE_TO_DRIVE": bool(SAVE_TO_DRIVE),
    "DRIVE_OUTPUT_DIR": DRIVE_OUTPUT_DIR,
    "AUTO_DISCONNECT_GPU": bool(AUTO_DISCONNECT_GPU),
    "MAX_SEQ_LENGTH": int(MAX_SEQ_LENGTH),
}
Path("/content/gemma4_config.json").write_text(
    json.dumps(_cfg_payload, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
if SAVE_TO_DRIVE and Path("/content/drive/MyDrive").exists():
    out_p = Path(DRIVE_OUTPUT_DIR)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / "gemma4_config.json").write_text(
        json.dumps(_cfg_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

print(f"✅ النسخة المختارة للتدريب: {SELECTED_MODEL}")
print(f"📚 وضع البيانات: {DATASET_MODE}")
print(f"🗣️ توازن اللهجة: {DIALECT_BALANCE}")
print(f"💾 صيغة التصدير: {EXPORT_FORMAT}")
print(f"🔌 فصل GPU تلقائياً بعد الحفظ: {AUTO_DISCONNECT_GPU}")
""",
            title="form",
        ),
        md_cell(
            """## 2️⃣ ربط Google Drive وتثبيت مكتبات Unsloth الخاصة بـ Gemma 4
تستخدم هذه الخلية تسلسل التثبيت الرسمي المتوافق مع **Gemma 4** و `transformers==5.5.0` في Colab، وتتخطى إعادة التثبيت تلقائياً إذا كانت المكتبات جاهزة."""
        ),
        code_cell(
            "# @title ربط Google Drive وتثبيت المكتبات\n"
            + self_heal_gemma_config_py
            + "\n"
            + ensure_gemma4_packages_py
            + """
import os
import shutil
from pathlib import Path

if SAVE_TO_DRIVE and Path("/content/drive/MyDrive").exists():
    os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
    if Path("/content/gemma4_config.json").exists():
        shutil.copy2("/content/gemma4_config.json", str(Path(DRIVE_OUTPUT_DIR) / "gemma4_config.json"))
    print(f"📁 تم ربط Google Drive: {DRIVE_OUTPUT_DIR}")

ensure_gemma4_packages()

import torch
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"🚀 كرت الشاشة جاهز: {props.name} ({round(props.total_memory / 1024**3, 1)} GB VRAM)")
else:
    print("⚠️ تنبيه: لم يتم اكتشاف GPU! غيّر نوع Runtime إلى L4 أو T4 GPU.")
""",
            title="form",
        ),
        md_cell(
            """## 3️⃣ تحميل النسخة المحددة وتفعيل LoRA
يتم تحميل النسخة بضغط 4-bit (QLoRA) مع تثبيت تلقائي للمكتبات إذا أُعيد تشغيل الجلسة، وبديل تلقائي ذكي إذا تغيّر رابط أحد مستودعات النسخ Uncensored."""
        ),
        code_cell(
            "# @title تحميل النموذج وتجهيز قالب محادثة Gemma 4\n"
            + self_heal_gemma_config_py
            + "\n"
            + ensure_gemma4_packages_py
            + """
import json
import os
import shutil
from pathlib import Path

ensure_gemma4_packages()

from unsloth import FastModel
from unsloth.chat_templates import get_chat_template
import torch

# Optional HF token if loading a gated/private repo
hf_token = None
try:
    from google.colab import userdata
    hf_token = userdata.get("HF_TOKEN")
except Exception:
    hf_token = os.environ.get("HF_TOKEN") or None

def _is_repo_not_found(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return any(k in name or k in msg for k in (
        "repositorynotfound", "entrynotfound", "404",
        "is not a local folder", "not found", "does not appear to have a file",
    ))

def _discover_uncensored_candidates(exclude_repo: str):
    cands = [
        r for r in _DEFAULT_PRESETS
        if r != exclude_repo and ("uncensored" in r.lower() or "abliterated" in r.lower())
    ]
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        for info in api.list_models(search="gemma-4-E4B", limit=40):
            mid = getattr(info, "id", "") or ""
            ml = mid.lower()
            if not mid or mid == exclude_repo or mid in cands:
                continue
            if not any(k in ml for k in ("abliterated", "uncensored")):
                continue
            if any(bad in ml for bad in ("gguf", "awq", "gptq", "exl2", "mlx", "onnx")):
                continue
            cands.append(mid)
    except Exception:
        pass
    for r in _DEFAULT_PRESETS:
        if r != exclude_repo and r not in cands:
            cands.append(r)
    return cands

model = None
tokenizer = None
tried_repos = [SELECTED_MODEL]
candidates = [SELECTED_MODEL]
if not CUSTOM_MODEL_PATH.strip():
    candidates.extend(_discover_uncensored_candidates(SELECTED_MODEL))

last_exc = None
for repo_id in candidates:
    print(f"⏳ جاري تحميل: {repo_id} ...")
    try:
        model, tokenizer = FastModel.from_pretrained(
            model_name=repo_id,
            dtype=None,
            max_seq_length=MAX_SEQ_LENGTH,
            load_in_4bit=True,
            full_finetuning=False,
            token=hf_token,
        )
        SELECTED_MODEL = repo_id
        _gcfg["SELECTED_MODEL"] = repo_id
        _GEMMA_CFG_PATH.write_text(json.dumps(_gcfg, ensure_ascii=False, indent=2), encoding="utf-8")
        if SAVE_TO_DRIVE and Path("/content/drive/MyDrive").exists():
            try:
                shutil.copy2(str(_GEMMA_CFG_PATH), str(Path(DRIVE_OUTPUT_DIR) / "gemma4_config.json"))
            except Exception:
                pass
        break
    except OSError as exc:
        last_exc = exc
        if CUSTOM_MODEL_PATH.strip() or not _is_repo_not_found(exc):
            raise
        print(f"⚠️ تعذّر العثور على {repo_id} — تجربة النسخة البديلة التالية تلقائياً...")
        tried_repos.append(repo_id)

if model is None or tokenizer is None:
    raise RuntimeError(f"فشل تحميل النموذج من جميع المرشحين ({tried_repos}): {last_exc}")

model = FastModel.get_peft_model(
    model,
    finetune_vision_layers=False,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=int(LORA_RANK),
    lora_alpha=int(LORA_RANK),
    lora_dropout=0,
    bias="none",
    random_state=3407,
)

tokenizer = get_chat_template(
    tokenizer,
    chat_template="gemma-4",
)
print(f"✅ تم تحميل النموذج ({SELECTED_MODEL}) وتفعيل طبقات LoRA بنجاح!")
""",
            title="form",
        ),
        md_cell(
            """## 4️⃣ تجهيز ودمج بيانات الفصحى واللهجة الخليجية (مضمّنة بالكامل)
يحتوي النوتبوك تلقائياً على **129 محادثة منتقاة** بين الفصحى واللهجة الخليجية الطبيعية (بصياغة نظيفة خالية من الرموز التنسيقية لتناسب النطق الصوتي لاحقاً)، ويمكنه دمجها مع بيانات عربية مفتوحة من Hugging Face."""
        ),
        code_cell(cell4_code, title="form"),
        md_cell(
            """## 5️⃣ بدء التدريب (مع حفظ LoRA الفوري في Google Drive)
> **ملاحظة مطمئنة حول قيمة `loss`:** في نماذج **Gemma 4 E4B** متعددة الوسائط قد يبدأ `loss` حول **`10` إلى `15`** ثم ينزل تدريجياً — هذا سلوك طبيعي تماماً وموثق رسمياً في Unsloth بسبب بنية المفردات والطبقات المدمجة (`PLE`).
> بعد انتهاء التدريب مباشرةً تُحفظ نسخة **`lora_adapter/`** في **Google Drive** فوراً حتى لا يضيع تعبك إذا انقطع الاتصال قبل الخلية 7."""
        ),
        code_cell(
            "# @title تشغيل التدريب (QLoRA) وحفظ LoRA فوراً في Drive\n"
            + self_heal_gemma_config_py
            + """
import inspect
from pathlib import Path
import torch
from trl import SFTConfig, SFTTrainer
from unsloth.chat_templates import train_on_responses_only

_model = globals().get("model")
_tok = globals().get("tokenizer")
_dataset = globals().get("dataset")
if _model is None or _tok is None or _dataset is None:
    raise RuntimeError("النموذج أو البيانات غير محملة في الذاكرة — شغّل الخلايا 3 و 4 أولاً ثم أعد تشغيل هذه الخلية.")

batch_size = 1
grad_accum = 4
if torch.cuda.is_available():
    gpu_stats = torch.cuda.get_device_properties(0)
    vram_gb = gpu_stats.total_memory / 1024**3
    if vram_gb >= 20.0:
        batch_size = 2
        grad_accum = 2
    print(f"⚙️ إعدادات الذاكرة التلقائية ({gpu_stats.name} / {round(vram_gb, 1)} GB): batch_size={batch_size}, grad_accum={grad_accum}")

_sft_cfg_params = inspect.signature(SFTConfig.__init__).parameters
_sft_cfg_kwargs = {
    "dataset_text_field": "text",
    "per_device_train_batch_size": batch_size,
    "gradient_accumulation_steps": grad_accum,
    "warmup_steps": 10,
    "num_train_epochs": int(NUM_EPOCHS),
    "learning_rate": float(LEARNING_RATE),
    "logging_steps": 5,
    "optim": "adamw_8bit",
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
    "seed": 3407,
    "output_dir": "/content/gemma4_outputs",
    "report_to": "none",
}
if "max_length" in _sft_cfg_params:
    _sft_cfg_kwargs["max_length"] = MAX_SEQ_LENGTH
elif "max_seq_length" in _sft_cfg_params:
    _sft_cfg_kwargs["max_seq_length"] = MAX_SEQ_LENGTH

_trainer_params = inspect.signature(SFTTrainer.__init__).parameters
_trainer_kwargs = {
    "model": _model,
    "train_dataset": _dataset,
    "eval_dataset": None,
    "args": SFTConfig(**_sft_cfg_kwargs),
}
if "processing_class" in _trainer_params and "tokenizer" not in _trainer_params:
    _trainer_kwargs["processing_class"] = _tok
else:
    _trainer_kwargs["tokenizer"] = _tok

trainer = SFTTrainer(**_trainer_kwargs)
trainer = train_on_responses_only(trainer)

if torch.cuda.is_available():
    gpu_stats = torch.cuda.get_device_properties(0)
    start_mem = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
    print(f"GPU: {gpu_stats.name} | الذاكرة المحجوزة قبل التدريب: {start_mem} GB")

trainer_stats = trainer.train()
runtime_min = round(trainer_stats.metrics["train_runtime"] / 60, 2)
print(f"🎉 اكتمل التدريب بنجاح خلال {runtime_min} دقيقة!")

if SAVE_TO_DRIVE and Path("/content/drive/MyDrive").exists():
    lora_backup = Path(DRIVE_OUTPUT_DIR) / "lora_adapter"
    lora_backup.mkdir(parents=True, exist_ok=True)
    _model.save_pretrained(str(lora_backup))
    _tok.save_pretrained(str(lora_backup))
    print(f"☁️ تم الحفظ الاحتياطي الفوري لـ LoRA في Google Drive: {lora_backup}")
""",
            title="form",
        ),
        md_cell(
            """## 6️⃣ اختبار المحادثة مباشرة (خليجي + فصحى)
تأكد من طلاقة النموذج في اللهجتين وخلو الردود من الرموز التنسيقية المزعجة للنطق الصوتي."""
        ),
        code_cell(
            "# @title تجربة النموذج المدرب الآن\n"
            + self_heal_gemma_config_py
            + """
import torch
from transformers import TextStreamer

_model = globals().get("model")
_tok = globals().get("tokenizer")
if _model is None or _tok is None:
    raise RuntimeError("النموذج غير محمّل في الذاكرة — شغّل الخلية رقم 3 (و 5 للتدريب) أولاً.")

_text_tok = getattr(_tok, "tokenizer", _tok)

SYSTEM_TEST = (
    "أنت مساعد ذكي يتحدث العربية الفصحى واللهجة الخليجية بطلاقة وطبيعية. "
    "جاوب بنفس أسلوب ولهجة المتحدث بصياغة سلسة وواضحة مناسبة للنطق الصوتي "
    "المباشر دون رموز تنسيق."
)

def test_reply(prompt: str, max_new_tokens: int = 160):
    messages = [
        {"role": "system", "content": SYSTEM_TEST},
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]
    inputs = _tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\\n🧑 المستخدم: {prompt}")
    print("🤖 جيما: ", end="", flush=True)
    _ = _model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        top_p=0.95,
        top_k=64,
        streamer=TextStreamer(_text_tok, skip_prompt=True, skip_special_tokens=True),
        use_cache=True,
    )

test_reply("هلا والله، وش رأيك أرتب يومي بدون ضغط؟")
test_reply("اشرح لي بإيجاز كيف تتكون السحب وينزل المطر؟")
""",
            title="form",
        ),
        md_cell(
            """## 7️⃣ التصدير والحفظ التلقائي في Google Drive (مع استرجاع `LoRA` التلقائي)
- إذا انقطع الاتصال قبل هذه الخلية، تُعيد تحميل `lora_adapter/` من **Google Drive** تلقائياً وتكمّل التصدير دون إعادة التدريب!
- **معلومة تقنية مهمة تم التعامل معها تلقائياً:** التصدير المباشر عبر Unsloth لـ `Gemma 4` يدعم `Q8_0` و `BF16` و `F16` فقط وقد يصدر ملف `mmproj` جانبي؛ لذلك يفصل الكود تلقائياً ملف النموذج الأساسي عن `mmproj` ثم يضغطه بأداة `llama-quantize` إلى **`gemma4-e4b-uncensored-ar-gulf-Q4_K_M.gguf`** ويفصل GPU تلقائياً."""
        ),
        code_cell(
            "# @title حفظ LoRA وتصدير GGUF / SafeTensors إلى Google Drive\n"
            + self_heal_gemma_config_py
            + "\n"
            + ensure_gemma4_packages_py
            + """
import gc
import glob
import os
import shutil
import subprocess
from pathlib import Path
import torch

ensure_gemma4_packages()

OUT_DIR = Path(DRIVE_OUTPUT_DIR) if SAVE_TO_DRIVE else Path("/content/gemma4_exported")
OUT_DIR.mkdir(parents=True, exist_ok=True)
lora_dir = OUT_DIR / "lora_adapter"

_model = globals().get("model")
_tok = globals().get("tokenizer")

# Self-heal: reload trained LoRA from Drive if Colab recycled the VM after Cell 5
if (_model is None or _tok is None) and (lora_dir / "adapter_config.json").exists():
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template
    print(f"♻️ تم استرجاع النموذج تلقائياً من LoRA المحفوظ في Drive: {lora_dir}")
    _model, _tok = FastModel.from_pretrained(
        model_name=str(lora_dir),
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )
    _tok = get_chat_template(_tok, chat_template="gemma-4")
elif _model is None or _tok is None:
    raise RuntimeError("لم يُعثر على النموذج في الذاكرة ولا في مجلد lora_adapter على Drive — شغّل الخلايا 3–5 أولاً.")

# 1. Save lightweight LoRA adapter first (idempotent)
lora_dir.mkdir(parents=True, exist_ok=True)
_model.save_pretrained(str(lora_dir))
_tok.save_pretrained(str(lora_dir))
print(f"✅ تم حفظ LoRA Adapter في: {lora_dir}")

# Free training artifacts from RAM before 16-bit merge / GGUF export
for _var in ("trainer", "dataset", "combined", "external_records"):
    if _var in globals():
        del globals()[_var]
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

def find_llama_quantize():
    candidates = [
        shutil.which("llama-quantize"),
        "/content/llama.cpp/llama-quantize",
        "/content/llama.cpp/build/bin/llama-quantize",
        "llama.cpp/llama-quantize",
        "llama.cpp/build/bin/llama-quantize",
    ]
    for c in candidates:
        if c and Path(c).exists() and os.access(c, os.X_OK):
            return c
    _prune_dirs = {"drive", "sample_data", ".config", "gemma4_outputs", "gemma4_ar_gguf", "gemma4_ar_gguf_gguf"}
    for search_root in ("/content", str(Path.home() / ".cache")):
        if not os.path.isdir(search_root):
            continue
        for cur_root, dirnames, filenames in os.walk(search_root):
            dirnames[:] = [d for d in dirnames if d not in _prune_dirs]
            if "llama-quantize" in filenames:
                cand = os.path.join(cur_root, "llama-quantize")
                if os.path.isfile(cand) and os.access(cand, os.X_OK):
                    return cand
    return None

def ensure_llama_quantize():
    qbin = find_llama_quantize()
    if qbin:
        return qbin
    print("🔧 جاري تجهيز أداة llama-quantize لضغط Q8_0 إلى Q4_K_M ...")
    repo_dir = Path("/content/llama.cpp")
    if not repo_dir.exists():
        subprocess.check_call([
            "git", "clone", "--depth=1",
            "https://github.com/ggml-org/llama.cpp.git", str(repo_dir)
        ])
    subprocess.check_call([
        "cmake", "-S", str(repo_dir), "-B", str(repo_dir / "build"),
        "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF",
        "-DLLAMA_CURL=OFF",
    ])
    subprocess.check_call([
        "cmake", "--build", str(repo_dir / "build"),
        "--target", "llama-quantize", "-j", str(os.cpu_count() or 2),
    ])
    qbin = find_llama_quantize()
    if not qbin:
        raise FileNotFoundError("تعذر العثور على llama-quantize بعد البناء.")
    return qbin

def collect_exported_ggufs(gguf_res, base_name: str):
    raw_paths = []
    if isinstance(gguf_res, dict):
        for item in gguf_res.get("gguf_files", []) or []:
            if item:
                raw_paths.append(Path(item))
    for pat in (
        f"{base_name}_gguf/**/*.gguf",
        f"{base_name}/**/*.gguf",
    ):
        for m in glob.glob(pat, recursive=True):
            raw_paths.append(Path(m))
    if not raw_paths:
        for m in glob.glob("/content/*.gguf"):
            raw_paths.append(Path(m))
    seen = set()
    unique = []
    for p in raw_paths:
        if p.exists() and p.is_file():
            rp = str(p.resolve())
            if rp not in seen:
                seen.add(rp)
                unique.append(p)
    mmproj_files = [p for p in unique if "mmproj" in p.name.lower()]
    llm_files = [p for p in unique if "mmproj" not in p.name.lower() and "q4_k_m" not in p.name.lower()]
    q8_preferred = [p for p in llm_files if "q8_0" in p.name.lower()]
    chosen_pool = q8_preferred or llm_files
    chosen_pool.sort(key=lambda p: p.stat().st_size, reverse=True)
    return (chosen_pool[0] if chosen_pool else None), mmproj_files

if "Q4_K_M" in EXPORT_FORMAT or "Q8_0" in EXPORT_FORMAT:
    export_base = "/content/gemma4_ar_gguf"
    print("⏳ جاري تصدير النسخة المدمجة بصيغة GGUF (Q8_0) ...", flush=True)
    gguf_res = _model.save_pretrained_gguf(
        export_base,
        _tok,
        quantization_method="Q8_0",
    )
    q8_path, mmproj_files = collect_exported_ggufs(gguf_res, export_base)
    if not q8_path:
        raise FileNotFoundError("لم يُعثر على ملف Q8_0 GGUF الأساسي الناتج (بعد استبعاد mmproj).")
    print(f"📦 ملف Q8_0 الناتج: {q8_path} ({round(q8_path.stat().st_size / 1024**3, 2)} GB)", flush=True)

    for mm_path in mmproj_files:
        dest_mm = OUT_DIR / mm_path.name
        try:
            shutil.copy2(str(mm_path), str(dest_mm))
            print(f"📎 تم نسخ ملف الوسائط المرافق (mmproj): {dest_mm.name} ({round(dest_mm.stat().st_size / 1024**2, 1)} MB)", flush=True)
        except Exception as _mm_exc:
            print(f"⚠️ تعذّر نسخ {mm_path.name}: {_mm_exc}", flush=True)

    if "Q4_K_M" in EXPORT_FORMAT:
        qbin = ensure_llama_quantize()
        q4_local = Path("/content/gemma4-e4b-uncensored-ar-gulf-Q4_K_M.gguf")
        print("⏳ جاري ضغط النموذج إلى Q4_K_M للجوال ...", flush=True)
        _q_proc = subprocess.Popen(
            [qbin, str(q8_path), str(q4_local), "Q4_K_M"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        _q_idx = 0
        for _ln in _q_proc.stdout:
            _s = _ln.strip()
            if not _s:
                continue
            _q_idx += 1
            if _q_idx <= 5 or _q_idx % 25 == 0 or any(k in _s.lower() for k in ("quantize time", "eval time", "size", "error", "failed", "total")):
                print(_s, flush=True)
        if _q_proc.wait() != 0:
            raise RuntimeError(f"فشل ضغط llama-quantize (رمز الخروج: {_q_proc.returncode})")
        dest_q4 = OUT_DIR / q4_local.name
        shutil.copy2(str(q4_local), str(dest_q4))
        print(f"🎉 تم حفظ ملف الجوال Q4_K_M بنجاح: {dest_q4} ({round(dest_q4.stat().st_size / 1024**3, 2)} GB)", flush=True)
        # Clean bulky intermediate Q8_0 to save Colab disk space
        try:
            q8_path.unlink(missing_ok=True)
            print("🧹 تم حذف ملف Q8_0 الوسيط لتوفير المساحة.")
        except Exception:
            pass
    else:
        dest_q8 = OUT_DIR / "gemma4-e4b-uncensored-ar-gulf-Q8_0.gguf"
        shutil.copy2(str(q8_path), str(dest_q8))
        print(f"🎉 تم حفظ ملف Q8_0 بنجاح: {dest_q8} ({round(dest_q8.stat().st_size / 1024**3, 2)} GB)")

elif "Merged 16-bit SafeTensors" in EXPORT_FORMAT:
    merged_dir = OUT_DIR / "merged_16bit"
    merged_dir.mkdir(parents=True, exist_ok=True)
    print("⏳ جاري دمج وحفظ نسخة 16-bit SafeTensors ...")
    _model.save_pretrained_merged(str(merged_dir), _tok)
    print(f"🎉 تم حفظ النسخة المدمجة 16-bit في: {merged_dir}")

else:
    print("✅ تم حفظ LoRA Adapter فقط كما اخترت.")

print("\\n📂 محتويات مجلد الحفظ:")
for p in sorted(OUT_DIR.iterdir()):
    size_mb = round(p.stat().st_size / 1024**2, 1) if p.is_file() else "folder"
    print(f" - {p.name} ({size_mb})")

if SAVE_TO_DRIVE and AUTO_DISCONNECT_GPU:
    try:
        from google.colab import runtime
        print("🔌 اكتمل الحفظ في Google Drive — جاري فصل الجلسة تلقائياً للحفاظ على رصيد وحدات Gemini Pro...")
        runtime.unassign()
    except Exception:
        pass
""",
            title="form",
        ),
    ]
    return make_notebook(cells)


def build_voice_notebook(prompt_lines: list[str]) -> dict[str, Any]:
    embedded_prompts_py = "EMBEDDED_ARABIC_PROMPTS = [\n" + "\n".join(
        f"    {repr(line)}," for line in prompt_lines
    ) + "\n]"

    # Shared compact self-healing config + Drive mirror loader for Cells 2-6.
    # Kept free of outer f-string braces so it can be inserted verbatim into plain strings.
    self_heal_config_py = """import json as _json
import os as _os
import shutil as _shutil
from pathlib import Path as _Path

_CFG_PATH = _Path("/content/voice_config.json")
_DEFAULT_VOICE_DRIVE_DIR = "/content/drive/MyDrive/Gemma4_Arabic_Voice"
_cfg = {}
if _CFG_PATH.exists():
    try:
        _cfg = _json.loads(_CFG_PATH.read_text(encoding="utf-8"))
    except Exception:
        _cfg = {}

_want_drive = bool(
    globals().get("SAVE_TO_DRIVE", _cfg.get("SAVE_TO_DRIVE", True))
    or globals().get("AUDIO_SOURCE", _cfg.get("AUDIO_SOURCE", "")) == "مسار ملف صوتي في Google Drive"
)
_drive_out_guess = str(globals().get("DRIVE_OUTPUT_DIR", _cfg.get("DRIVE_OUTPUT_DIR", _DEFAULT_VOICE_DRIVE_DIR)))

if _want_drive and not _Path("/content/drive/MyDrive").exists():
    try:
        from google.colab import drive as _drive
        _drive.mount("/content/drive")
    except Exception as _mnt_exc:
        print(f"⚠️ تعذّر ربط Google Drive تلقائياً: {_mnt_exc}")

_drive_cfg_path = _Path(_drive_out_guess) / "voice_config.json"
if not _cfg and _want_drive and _drive_cfg_path.exists():
    try:
        _cfg = _json.loads(_drive_cfg_path.read_text(encoding="utf-8"))
        _CFG_PATH.write_text(_json.dumps(_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"♻️ تم استرجاع إعدادات الصوت تلقائياً من Google Drive: {_drive_cfg_path}")
    except Exception:
        _cfg = {}

if "VOICE_NAME" not in globals():
    VOICE_NAME = _cfg.get("VOICE_NAME", "gemma_arabic_voice")
if "AUDIO_SOURCE" not in globals():
    AUDIO_SOURCE = _cfg.get("AUDIO_SOURCE", "رفع ملف الصوت من الجوال الآن")
if "DRIVE_AUDIO_PATH" not in globals():
    DRIVE_AUDIO_PATH = _cfg.get("DRIVE_AUDIO_PATH", "/content/drive/MyDrive/voice_sample.mp3")
if "TRAINING_TARGET" not in globals():
    TRAINING_TARGET = _cfg.get("TRAINING_TARGET", "الاثنان معاً: بصمة XTTS الفورية + موديل Piper ONNX أوفلاين للجوال (موصى به)")
if "PIPER_EPOCHS" not in globals():
    _ep_raw = int(_cfg.get("PIPER_EPOCHS", 80))
    if int(_cfg.get("CONFIG_VERSION", 1)) < 2 and _ep_raw == 150:
        _ep_raw = 80
        _cfg["PIPER_EPOCHS"] = 80
        _cfg["CONFIG_VERSION"] = 2
    PIPER_EPOCHS = _ep_raw
if "SYNTHETIC_CLIPS_COUNT" not in globals():
    SYNTHETIC_CLIPS_COUNT = int(_cfg.get("SYNTHETIC_CLIPS_COUNT", 250))
if "FORCE_REBUILD_DATASET" not in globals():
    FORCE_REBUILD_DATASET = bool(_cfg.get("FORCE_REBUILD_DATASET", False))
if "SAVE_TO_DRIVE" not in globals():
    SAVE_TO_DRIVE = bool(_cfg.get("SAVE_TO_DRIVE", True))
if "DRIVE_OUTPUT_DIR" not in globals():
    DRIVE_OUTPUT_DIR = _cfg.get("DRIVE_OUTPUT_DIR", _DEFAULT_VOICE_DRIVE_DIR)
if "AUTO_DISCONNECT_GPU" not in globals():
    AUTO_DISCONNECT_GPU = bool(_cfg.get("AUTO_DISCONNECT_GPU", True))

VOICE_NAME = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(VOICE_NAME).strip()) or "gemma_arabic_voice"
NEED_PIPER = "Piper ONNX" in TRAINING_TARGET
NEED_XTTS_EXPORT = "XTTS" in TRAINING_TARGET

if SAVE_TO_DRIVE and _Path("/content/drive/MyDrive").exists():
    _os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
    if _CFG_PATH.exists():
        try:
            _shutil.copy2(str(_CFG_PATH), str(_Path(DRIVE_OUTPUT_DIR) / "voice_config.json"))
        except Exception:
            pass
"""

    ensure_voice_runtime_py = """def ensure_voice_runtime(need_xtts=False, need_whisper=False, need_piper=False):
    import glob as _glob
    import importlib as _importlib
    import importlib.metadata as _md
    import importlib.util as _util
    import os as _os
    import shutil as _shutil
    import subprocess as _subprocess
    import sys as _sys
    from pathlib import Path as _P

    _os.environ["COQUI_TOS_AGREED"] = "1"

    if SAVE_TO_DRIVE and not _P("/content/drive/MyDrive").exists():
        from google.colab import drive as _drive
        _drive.mount("/content/drive")
        _os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
    if SAVE_TO_DRIVE and _P("/content/drive/MyDrive").exists():
        _os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
        _d_cfg = _P(DRIVE_OUTPUT_DIR) / "voice_config.json"
        if not _CFG_PATH.exists() and _d_cfg.exists():
            try:
                _shutil.copy2(str(_d_cfg), str(_CFG_PATH))
            except Exception:
                pass

    req_bins = ("espeak-ng", "ffmpeg", "cmake", "ninja") if need_piper else ("espeak-ng", "ffmpeg")
    missing_bins = [b for b in req_bins if _shutil.which(b) is None]
    if missing_bins:
        print(f"📦 تثبيت حزم النظام الناقصة ({', '.join(missing_bins)}) ...")
        _subprocess.check_call(["apt-get", "update", "-qq"])
        _subprocess.check_call([
            "apt-get", "install", "-y", "-qq",
            "espeak-ng", "ffmpeg", "build-essential", "cmake", "ninja-build", "python3-dev"
        ])
    else:
        print("⚡ حزم النظام مثبّتة مسبقاً — تم التخطي.")

    def _pip(args):
        _subprocess.check_call([_sys.executable, "-m", "pip", "install", "-q"] + args)

    pkg_specs = [
        ("soundfile", "soundfile"),
        ("librosa", "librosa"),
        ("huggingface_hub", "huggingface_hub"),
        ("onnxruntime", "onnxruntime"),
    ]
    if need_xtts:
        pkg_specs.append(("TTS", "coqui-tts"))
    if need_whisper:
        pkg_specs.append(("faster_whisper", "faster-whisper"))

    _missing_pkgs = [pkg for mod, pkg in pkg_specs if _util.find_spec(mod) is None]
    if _missing_pkgs:
        print(f"📦 تثبيت المكتبات الناقصة: {_missing_pkgs} ...")
        _pip(_missing_pkgs)
        _importlib.invalidate_caches()
    else:
        print("⚡ مكتبات الصوت المطلوبة مثبّتة مسبقاً — تم التخطي.")

    if need_xtts and _util.find_spec("torchcodec") is None:
        try:
            _tv = tuple(int(x) for x in _md.version("torch").split("+")[0].split(".")[:2])
        except Exception:
            _tv = (0, 0)
        if _tv >= (2, 9):
            _torchcodec = {
                (2, 11): "torchcodec>=0.11.0",
                (2, 10): "torchcodec==0.10.*",
                (2, 9): "torchcodec==0.9.*",
            }.get(_tv, "torchcodec>=0.12.0" if _tv >= (2, 12) else "torchcodec")
            try:
                _pip([_torchcodec])
                _importlib.invalidate_caches()
            except Exception as _tc_exc:
                print(f"⚠️ تعذّر تثبيت {_torchcodec} (غير إلزامي، سيتم استخدام soundfile): {_tc_exc}")

    if need_piper:
        piper_dir = _P("/content/piper1-gpl")
        if not piper_dir.exists():
            print("📥 استنساخ مستودع OHF-Voice/piper1-gpl ...")
            _subprocess.check_call([
                "git", "clone", "--depth=1",
                "https://github.com/OHF-Voice/piper1-gpl.git", str(piper_dir)
            ])
        _mono_so = _glob.glob(str(piper_dir / "src/piper_tts/train/vits/monotonic_align/monotonic_align/core*.so"))
        _espeak_so = _glob.glob(str(piper_dir / "src/piper_tts/espeakbridge*.so"))
        _phontab_ok = (piper_dir / "src/piper_tts/espeak-ng-data/phontab").exists()
        _deps_ok = all(_util.find_spec(m) is not None for m in ("lightning", "jsonargparse", "pysilero_vad", "onnx", "pathvalidate"))
        if _mono_so and _espeak_so and _phontab_ok and _deps_ok:
            print("⚡ piper1-gpl مبني وجاهز مسبقاً — تم تخطي إعادة البناء.")
        else:
            print("🔧 تثبيت piper1-gpl[train] وبناء monotonic_align و espeakbridge ...")
            _pip(["-e", f"{piper_dir}[train]"])
            _importlib.invalidate_caches()
            _subprocess.check_call(["bash", "build_monotonic_align.sh"], cwd=str(piper_dir))
            _subprocess.check_call([_sys.executable, "setup.py", "build_ext", "--inplace"], cwd=str(piper_dir))
            _importlib.invalidate_caches()
        piper_src = str(piper_dir / "src")
        if piper_src not in _sys.path:
            _sys.path.insert(0, piper_src)
"""

    ensure_clean_helper_py = """def ensure_clean_voice_wav():
    import glob as _glob
    import shutil as _shutil
    import subprocess as _subprocess
    import librosa as _librosa
    from pathlib import Path as _P

    clean_path = _P("/content/clean_voice_22k.wav")
    drive_dir = _P(DRIVE_OUTPUT_DIR)
    drive_clean = drive_dir / "clean_voice_22k.wav"

    # 1. Reuse existing cleaned file on local disk or Google Drive backup
    if not (clean_path.exists() and clean_path.stat().st_size > 1000):
        if SAVE_TO_DRIVE and drive_clean.exists() and drive_clean.stat().st_size > 1000:
            _shutil.copy2(str(drive_clean), str(clean_path))
            print(f"♻️ تم استرجاع الملف الصوتي المنظّف تلقائياً من Google Drive: {drive_clean}")
        else:
            # 2. Find raw audio file (config path, local upload, Drive backup, or prompt upload now)
            raw_candidates = []
            cfg_raw = _cfg.get("raw_audio_path")
            if cfg_raw:
                raw_candidates.append(_P(cfg_raw))
            if AUDIO_SOURCE == "مسار ملف صوتي في Google Drive":
                raw_candidates.append(_P(DRIVE_AUDIO_PATH))
            raw_candidates.extend(_P(p) for p in sorted(_glob.glob("/content/raw_voice_input*")))
            if SAVE_TO_DRIVE and drive_dir.exists():
                raw_candidates.extend(_P(p) for p in sorted(_glob.glob(str(drive_dir / "raw_voice_backup*"))))

            raw_path = next((p for p in raw_candidates if p.exists() and p.is_file() and p.stat().st_size > 0), None)
            if raw_path is None:
                print("📱 لم يُعثر على ملف صوتي بعد — اختر ملف الصوت من جوالك الآن...")
                from google.colab import files as _files
                uploaded = _files.upload()
                if not uploaded:
                    raise ValueError("لم يتم اختيار أي ملف صوتي.")
                fname = next(iter(uploaded.keys()))
                src = _P("/content") / fname
                ext = src.suffix or ".mp3"
                raw_path = _P(f"/content/raw_voice_input{ext}")
                if src.resolve() != raw_path.resolve():
                    _shutil.copy2(str(src), str(raw_path))
                if SAVE_TO_DRIVE and drive_dir.exists():
                    try:
                        _shutil.copy2(str(raw_path), str(drive_dir / f"raw_voice_backup{ext}"))
                    except Exception:
                        pass

            print(f"🧹 جاري تنظيف الصوت: {raw_path.name} ...")
            af_filter = "highpass=f=70,lowpass=f=8000,afftdn=nf=-20,loudnorm=I=-16:TP=-1.5:LRA=11"
            try:
                _subprocess.check_call([
                    "ffmpeg", "-y", "-i", str(raw_path),
                    "-af", af_filter,
                    "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le",
                    str(clean_path),
                ])
            except Exception as _ff_exc:
                print(f"⚠️ تعذّر تطبيق فلتر التنقية ({_ff_exc}) — التحويل المباشر إلى Mono 22050Hz ...")
                _subprocess.check_call([
                    "ffmpeg", "-y", "-i", str(raw_path),
                    "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le",
                    str(clean_path),
                ])

            if SAVE_TO_DRIVE and drive_dir.exists():
                try:
                    _shutil.copy2(str(clean_path), str(drive_clean))
                    print(f"☁️ تم حفظ نسخة احتياطية من الصوت المنظف في Drive: {drive_clean}")
                except Exception:
                    pass

    dur_sec = float(_librosa.get_duration(path=str(clean_path)))
    return clean_path, dur_sec
"""

    dataset_builder_helper_py = """def build_or_restore_piper_dataset(force_rebuild=False):
    import hashlib as _hashlib
    import os as _os
    import re as _re
    import shutil as _shutil
    import subprocess as _subprocess
    import sys as _sys
    import tarfile as _tarfile
    from pathlib import Path as _P
    import librosa as _librosa
    import numpy as _np
    import soundfile as _sf
    import torch as _torch

    _os.environ["COQUI_TOS_AGREED"] = "1"
    clean_wav_path, clean_duration_sec = ensure_clean_voice_wav()
    print(f"🎧 مدة الصوت الصافية الجاهزة لبناء البيانات: {round(clean_duration_sec, 1)} ثانية")

    voice_sha = _hashlib.sha256(clean_wav_path.read_bytes()).hexdigest()[:16]
    mode_tag = f"{voice_sha}_{int(SYNTHETIC_CLIPS_COUNT) if clean_duration_sec < 600.0 else 'whisper'}"

    DATASET_DIR = _P("/content/piper_dataset")
    WAVS_DIR = DATASET_DIR / "wavs"
    META_CSV = DATASET_DIR / "metadata.csv"
    TAG_FILE = DATASET_DIR / "voice_tag.txt"
    DRIVE_TAR = _P(DRIVE_OUTPUT_DIR) / "piper_dataset_backup.tar"

    def _dataset_is_valid():
        if not (META_CSV.exists() and WAVS_DIR.exists() and TAG_FILE.exists()):
            return False
        try:
            tag_val = TAG_FILE.read_text(encoding="utf-8").strip()
            if not tag_val.startswith(voice_sha):
                return False
            valid_rows = 0
            for raw_ln in META_CSV.read_text(encoding="utf-8").splitlines():
                if not raw_ln.strip() or "|" not in raw_ln:
                    continue
                wav_name = raw_ln.split("|", 1)[0].strip()
                wp = WAVS_DIR / wav_name
                if wp.exists() and wp.stat().st_size > 100:
                    valid_rows += 1
            return valid_rows >= 20
        except Exception:
            return False

    def _safe_extract_tar(tar_path, dest_parent):
        with _tarfile.open(str(tar_path), "r:*") as tf:
            base_resolved = dest_parent.resolve()
            members = []
            for m in tf.getmembers():
                target = (dest_parent / m.name).resolve()
                if base_resolved == target or base_resolved in target.parents:
                    members.append(m)
            tf.extractall(path=str(dest_parent), members=members)

    # 1. Reuse valid dataset already on local disk
    if not force_rebuild and _dataset_is_valid():
        n_ok = sum(1 for ln in META_CSV.read_text(encoding="utf-8").splitlines() if ln.strip())
        print(f"⚡ مقاطع التدريب جاهزة محلياً ({n_ok} مقطعاً) — تم تخطي إعادة التوليد.")
        return META_CSV, WAVS_DIR

    # 2. Restore dataset backup tar from Google Drive (survives Colab VM recycle!)
    if not force_rebuild and SAVE_TO_DRIVE and DRIVE_TAR.exists() and DRIVE_TAR.stat().st_size > 1024:
        print(f"♻️ استرجاع مقاطع التدريب الجاهزة من Google Drive: {DRIVE_TAR} ...")
        try:
            if DATASET_DIR.exists():
                _shutil.rmtree(DATASET_DIR)
            _safe_extract_tar(DRIVE_TAR, _P("/content"))
            if _dataset_is_valid():
                n_ok = sum(1 for ln in META_CSV.read_text(encoding="utf-8").splitlines() if ln.strip())
                print(f"♻️ تم استرجاع مقاطع التدريب الجاهزة من Google Drive بنجاح! ({n_ok} مقطعاً)")
                return META_CSV, WAVS_DIR
            print("⚠️ الأرشيف المسترجع لا يطابق الصوت الحالي أو ناقص — سيتم البناء من جديد.")
        except Exception as _tar_exc:
            print(f"⚠️ تعذّر استرجاع أرشيف المقاطع من Drive ({_tar_exc}) — سيتم البناء من جديد.")

    # 3. Build dataset fresh (self-healing required packages first!)
    need_xtts_now = clean_duration_sec < 600.0
    need_whisper_now = not need_xtts_now
    ensure_voice_runtime(need_xtts=need_xtts_now, need_whisper=need_whisper_now, need_piper=False)

    if WAVS_DIR.exists():
        _shutil.rmtree(WAVS_DIR)
    WAVS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    if need_xtts_now:
        _xtts = globals().get("xtts_model")
        if _xtts is None:
            from TTS.api import TTS as _TTS
            _device = "cuda" if _torch.cuda.is_available() else "cpu"
            print("♻️ تحميل محرك XTTS-v2 تلقائياً ...")
            _tts_api = _TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(_device)
            _xtts = _tts_api.synthesizer.tts_model
            globals()["xtts_model"] = _xtts

        _gpt_lat = globals().get("gpt_cond_latent")
        _spk_emb = globals().get("speaker_embedding")
        _lat_local = _P("/content/gemma_voice_xtts_latents.pth")
        _lat_drive = _P(DRIVE_OUTPUT_DIR) / "gemma_voice_xtts_latents.pth"

        if _gpt_lat is None or _spk_emb is None:
            found_latents = next((p for p in (_lat_local, _lat_drive) if p.exists()), None)
            if found_latents is not None:
                print(f"♻️ استرجاع البصمة الصوتية من: {found_latents}")
                data_lat = _torch.load(str(found_latents), map_location="cpu", weights_only=False)
                _gpt_lat = data_lat["gpt_cond_latent"]
                _spk_emb = data_lat["speaker_embedding"]
                if SAVE_TO_DRIVE and _P("/content/drive/MyDrive").exists() and not _lat_drive.exists():
                    try:
                        _shutil.copy2(str(found_latents), str(_lat_drive))
                    except Exception:
                        pass
            else:
                print("🧬 حساب البصمة الصوتية تلقائياً من الملف المنظف ...")
                ref_cond_wav = _P("/content/ref_cond_clip.wav")
                if clean_duration_sec > 60.0:
                    _subprocess.check_call([
                        "ffmpeg", "-y", "-i", str(clean_wav_path),
                        "-t", "60", "-ac", "1", "-ar", "22050", str(ref_cond_wav)
                    ])
                else:
                    _shutil.copy2(str(clean_wav_path), str(ref_cond_wav))
                _gpt_lat, _spk_emb = _xtts.get_conditioning_latents(
                    audio_path=[str(ref_cond_wav)]
                )
                _torch.save(
                    {
                        "voice_name": VOICE_NAME,
                        "gpt_cond_latent": _gpt_lat.detach().cpu(),
                        "speaker_embedding": _spk_emb.detach().cpu(),
                    },
                    str(_lat_local),
                )
                if SAVE_TO_DRIVE and _P("/content/drive/MyDrive").exists():
                    try:
                        _shutil.copy2(str(_lat_local), str(_lat_drive))
                    except Exception:
                        pass
            globals()["gpt_cond_latent"] = _gpt_lat
            globals()["speaker_embedding"] = _spk_emb

        _dev = next(_xtts.parameters()).device
        _gpt_lat = _gpt_lat.to(_dev)
        _spk_emb = _spk_emb.to(_dev)

        target_n = min(int(SYNTHETIC_CLIPS_COUNT), len(EMBEDDED_ARABIC_PROMPTS))
        print(f"🎙️ التسجيل أقل من 10 دقائق -> جاري توليد {target_n} مقطعاً مشكّلاً بصوتك عبر XTTS-v2 ...")
        for i, txt in enumerate(EMBEDDED_ARABIC_PROMPTS[:target_n], start=1):
            try:
                out = _xtts.inference(
                    text=txt,
                    language="ar",
                    gpt_cond_latent=_gpt_lat,
                    speaker_embedding=_spk_emb,
                    temperature=0.6,
                )
                wav_24k = _np.asarray(out["wav"], dtype=_np.float32)
                wav_22k = _librosa.resample(wav_24k, orig_sr=24000, target_sr=22050)
                if len(wav_22k) < int(0.6 * 22050) or len(wav_22k) > int(18.0 * 22050):
                    continue
                clip_name = f"utt_{i:04d}.wav"
                _sf.write(str(WAVS_DIR / clip_name), wav_22k, 22050, subtype="PCM_16")
                rows.append((clip_name, txt))
                if i % 25 == 0 or i == target_n:
                    print(f"   ✓ تم توليد {i}/{target_n}")
            except Exception as exc:
                print(f"   ⚠️ تخطي الجملة {i}: {exc}")
    else:
        print("✂️ التسجيل طويل (>= 10 دقائق) -> جاري التقطيع عند السكتات والتفريغ بـ faster-whisper ...")
        from faster_whisper import WhisperModel as _WhisperModel
        audio_full, sr = _librosa.load(str(clean_wav_path), sr=22050, mono=True)
        intervals = _librosa.effects.split(audio_full, top_db=28, frame_length=1024, hop_length=256)
        segments = []
        buf_start, buf_end = None, None
        min_len, max_len = int(2.0 * sr), int(12.0 * sr)
        for s, e in intervals:
            if buf_start is None:
                buf_start, buf_end = s, e
                continue
            if (e - buf_start) <= max_len:
                buf_end = e
            else:
                if (buf_end - buf_start) >= min_len:
                    segments.append((buf_start, buf_end))
                buf_start, buf_end = s, e
        if buf_start is not None and (buf_end - buf_start) >= min_len:
            segments.append((buf_start, buf_end))

        _diac = None
        _piper_src = "/content/piper1-gpl/src"
        if _P(_piper_src).exists():
            try:
                if _piper_src not in _sys.path:
                    _sys.path.insert(0, _piper_src)
                from piper_tts.tashkeel import TashkeelDiacritizer as _TashkeelDiacritizer
                _diac = _TashkeelDiacritizer()
                print("✨ تم تفعيل التشكيل التلقائي (Tashkeel) لنصوص Whisper.")
            except Exception as _d_exc:
                print(f"ℹ️ سيتم استخدام تفريغ Whisper كما هو (بدون تشكيل تلقائي): {_d_exc}")

        whisper = _WhisperModel(
            "large-v3-turbo",
            device="cuda" if _torch.cuda.is_available() else "cpu",
            compute_type="float16" if _torch.cuda.is_available() else "int8",
        )
        print(f"   تم العثور على {len(segments)} مقطعاً، جاري تفريغها بالعربية ...")
        for i, (s, e) in enumerate(segments, start=1):
            clip = audio_full[s:e]
            clip_name = f"utt_{i:04d}.wav"
            clip_path = WAVS_DIR / clip_name
            _sf.write(str(clip_path), clip, 22050, subtype="PCM_16")
            segs, _ = whisper.transcribe(str(clip_path), language="ar", beam_size=5)
            text = " ".join(seg.text.strip() for seg in segs).strip()
            if _diac is not None and len(text) >= 4 and len(_re.findall(r"[\\u064B-\\u0652]", text)) < 2:
                try:
                    text = _diac(text)
                except Exception:
                    pass
            if len(text) >= 4:
                rows.append((clip_name, text))
            else:
                clip_path.unlink(missing_ok=True)
            if i % 25 == 0 or i == len(segments):
                print(f"   ✓ فُرّغ {i}/{len(segments)}")

    with META_CSV.open("w", encoding="utf-8", newline="") as fh:
        for fname, txt in rows:
            clean_txt = txt.replace("|", " ").replace("\\n", " ").strip()
            fh.write(f"{fname}|{clean_txt}\\n")
    TAG_FILE.write_text(mode_tag, encoding="utf-8")

    print(f"✅ اكتمل بناء مجموعة التدريب: {len(rows)} مقطعاً في {META_CSV}")
    if len(rows) < 20:
        raise RuntimeError("عدد المقاطع الصالحة قليل جداً (< 20). تأكد من وضوح الصوت ثم أعد المحاولة.")

    if SAVE_TO_DRIVE and _P("/content/drive/MyDrive").exists():
        local_tar = _P("/content/piper_dataset_backup.tar")
        print("☁️ جاري حفظ نسخة احتياطية من المقاطع الصوتية في Google Drive (لحمايتها عند إعادة الاتصال) ...")
        with _tarfile.open(str(local_tar), "w") as tf:
            tf.add(str(DATASET_DIR), arcname="piper_dataset")
        _shutil.copy2(str(local_tar), str(DRIVE_TAR))
        print(f"☁️ تم حفظ أرشيف المقاطع بنجاح: {DRIVE_TAR} ({round(DRIVE_TAR.stat().st_size / 1024**2, 1)} MB)")

    return META_CSV, WAVS_DIR
"""

    cells = [
        md_cell(
            """# تدريب الصوت العربي المخصص (XTTS-v2 + Piper ONNX أوفلاين للجوال)

هذا النوتبوك مخصص **لتدريب الصوت فقط** مباشرة من متصفح الجوال على **Google Colab**.
تم تصميمه بـ **استرجاع وحماية تلقائية كاملة في Google Drive**: حتى لو نامت شاشة الجوال واستبدل Colab السيرفر بالكامل، ستستعيد كل خلية **الإعدادات والمكتبات والصوت المنظف والبصمة وأرشيف الـ 250 مقطعاً** تلقائياً وتكمل التدريب من مكان ما وصلت!

### ماذا ينتج لك؟
1. **بصمة صوت فورية (`gemma_voice_xtts_latents.pth`)** لاستنساخ صوتك بالعربية الفصحى واللهجة الخليجية.
2. **موديل صوت خفيف أوفلاين (`ar_SA-<اسم_الصوت>-medium.onnx` + `.onnx.json`)** عبر **Piper1-GPL** جاهز للعمل على الجوال بدون إنترنت.

### التعامل الذكي مع مدة المقطع الصوتي:
- إذا كان تسجيلك **أقل من 10 دقائق** (مثلاً 15–60 ثانية): يستخرج بصمة الصوت بـ `XTTS-v2` ويولّد بها مئات الجمل العربية والخليجية المشكّلة تلقائياً (ويحفظها كأرشيف في Drive) ثم يدرّب موديل `Piper ONNX`.
- إذا كان تسجيلك **10 دقائق فأكثر**: يقطّعه تلقائياً عند السكتات ويفرّغه عبر `faster-whisper` بالعربية (مع تشكيل تلقائي إن توفر) ثم يدرّب موديل `Piper ONNX` مباشرة من صوتك الحقيقي."""
        ),
        code_cell(
            """# @title 1️⃣ إعدادات تدريب الصوت (عدّل ما يناسبك ثم شغّل الكل)
import json
from pathlib import Path

VOICE_NAME = "gemma_arabic_voice" # @param {type:"string"}
AUDIO_SOURCE = "رفع ملف الصوت من الجوال الآن" # @param ["رفع ملف الصوت من الجوال الآن", "مسار ملف صوتي في Google Drive"]
DRIVE_AUDIO_PATH = "/content/drive/MyDrive/voice_sample.mp3" # @param {type:"string"}
TRAINING_TARGET = "الاثنان معاً: بصمة XTTS الفورية + موديل Piper ONNX أوفلاين للجوال (موصى به)" # @param ["الاثنان معاً: بصمة XTTS الفورية + موديل Piper ONNX أوفلاين للجوال (موصى به)", "موديل Piper ONNX أوفلاين للجوال فقط", "بصمة XTTS-v2 الصوتية فقط"]
PIPER_EPOCHS = 80 # @param {type:"slider", min:40, max:240, step:20}
SYNTHETIC_CLIPS_COUNT = 250 # @param {type:"slider", min:150, max:350, step:25}
FORCE_REBUILD_DATASET = False # @param {type:"boolean"}
SAVE_TO_DRIVE = True # @param {type:"boolean"}
DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/Gemma4_Arabic_Voice" # @param {type:"string"}
AUTO_DISCONNECT_GPU = True # @param {type:"boolean"}

VOICE_NAME = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in VOICE_NAME.strip()) or "gemma_arabic_voice"
NEED_PIPER = "Piper ONNX" in TRAINING_TARGET
NEED_XTTS_EXPORT = "XTTS" in TRAINING_TARGET

_cfg_payload = {
    "CONFIG_VERSION": 2,
    "VOICE_NAME": VOICE_NAME,
    "AUDIO_SOURCE": AUDIO_SOURCE,
    "DRIVE_AUDIO_PATH": DRIVE_AUDIO_PATH,
    "TRAINING_TARGET": TRAINING_TARGET,
    "PIPER_EPOCHS": int(PIPER_EPOCHS),
    "SYNTHETIC_CLIPS_COUNT": int(SYNTHETIC_CLIPS_COUNT),
    "FORCE_REBUILD_DATASET": bool(FORCE_REBUILD_DATASET),
    "SAVE_TO_DRIVE": bool(SAVE_TO_DRIVE),
    "DRIVE_OUTPUT_DIR": DRIVE_OUTPUT_DIR,
    "AUTO_DISCONNECT_GPU": bool(AUTO_DISCONNECT_GPU),
}
Path("/content/voice_config.json").write_text(
    json.dumps(_cfg_payload, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
if SAVE_TO_DRIVE and Path("/content/drive/MyDrive").exists():
    out_p = Path(DRIVE_OUTPUT_DIR)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / "voice_config.json").write_text(
        json.dumps(_cfg_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

print(f"🎙️ اسم الصوت: {VOICE_NAME}")
print(f"🎯 الهدف: {TRAINING_TARGET}")
print(f"🔁 عدد جولات تدريب Piper: {PIPER_EPOCHS}")
print(f"💾 حفظ في Google Drive: {SAVE_TO_DRIVE} -> {DRIVE_OUTPUT_DIR}")
print(f"🔌 فصل GPU تلقائياً بعد الحفظ: {AUTO_DISCONNECT_GPU}")
""",
            title="form",
        ),
        md_cell(
            """## 2️⃣ ربط Google Drive ورفع ملف الصوت فوراً (قبل تثبيت المكتبات)
تعمل هذه الخلية **فوراً في البداية** حتى ترفع ملف الصوت من جوالك وأنت أمام الشاشة قبل التثبيتات الطويلة، وتحفظ منه ومن الإعدادات نسخة احتياطية في **Google Drive** حتى لا تضطر لإعادة الرفع أبداً."""
        ),
        code_cell(
            "# @title ربط Google Drive ورفع ملف الصوت الآن\n"
            + self_heal_config_py
            + """import glob
import os
import shutil
from pathlib import Path

if SAVE_TO_DRIVE or AUDIO_SOURCE == "مسار ملف صوتي في Google Drive":
    if not Path("/content/drive/MyDrive").exists():
        from google.colab import drive
        drive.mount("/content/drive")
    if SAVE_TO_DRIVE:
        os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
        if Path("/content/voice_config.json").exists():
            shutil.copy2("/content/voice_config.json", str(Path(DRIVE_OUTPUT_DIR) / "voice_config.json"))
        print(f"📁 تم ربط Google Drive: {DRIVE_OUTPUT_DIR}")

drive_dir = Path(DRIVE_OUTPUT_DIR)
raw_audio_path = None

if AUDIO_SOURCE == "رفع ملف الصوت من الجوال الآن":
    existing_local = sorted(glob.glob("/content/raw_voice_input*"))
    existing_drive = sorted(glob.glob(str(drive_dir / "raw_voice_backup*"))) if (SAVE_TO_DRIVE and drive_dir.exists()) else []
    existing_drive_clean = drive_dir / "clean_voice_22k.wav"
    if existing_local and Path(existing_local[0]).stat().st_size > 0:
        raw_audio_path = Path(existing_local[0])
        print(f"♻️ تم العثور على ملف صوتي مرفوع مسبقاً: {raw_audio_path.name}")
    elif existing_drive and Path(existing_drive[0]).stat().st_size > 0:
        src_d = Path(existing_drive[0])
        raw_audio_path = Path(f"/content/raw_voice_input{src_d.suffix or '.mp3'}")
        shutil.copy2(str(src_d), str(raw_audio_path))
        print(f"♻️ تم استرجاع الملف الصوتي من نسخة Google Drive الاحتياطية: {src_d.name}")
    elif SAVE_TO_DRIVE and existing_drive_clean.exists() and existing_drive_clean.stat().st_size > 1000:
        local_clean = Path("/content/clean_voice_22k.wav")
        shutil.copy2(str(existing_drive_clean), str(local_clean))
        raw_audio_path = local_clean
        print(f"♻️ تم استرجاع الملف الصوتي المنظّف مباشرة من Google Drive: {existing_drive_clean.name}")
    else:
        from google.colab import files
        print("📱 اضغط Choose Files واختر ملف الصوت من جوالك الآن (.mp3 / .wav / .m4a / .ogg / .aac)...")
        uploaded = files.upload()
        if not uploaded:
            raise ValueError("لم يتم اختيار أي ملف صوتي.")
        fname = next(iter(uploaded.keys()))
        src = Path("/content") / fname
        ext = src.suffix or ".mp3"
        raw_audio_path = Path(f"/content/raw_voice_input{ext}")
        if src.resolve() != raw_audio_path.resolve():
            shutil.copy2(str(src), str(raw_audio_path))
        if SAVE_TO_DRIVE and drive_dir.exists():
            backup_path = drive_dir / f"raw_voice_backup{ext}"
            shutil.copy2(str(raw_audio_path), str(backup_path))
            print(f"☁️ تم حفظ نسخة احتياطية في Drive: {backup_path}")
        print(f"✅ تم رفع الملف الصوتي بنجاح: {raw_audio_path.name} ({round(raw_audio_path.stat().st_size / 1024**2, 2)} MB)")
else:
    raw_audio_path = Path(DRIVE_AUDIO_PATH)
    if not raw_audio_path.exists():
        raise FileNotFoundError(f"لم يُعثر على الملف الصوتي في Drive: {raw_audio_path}")
    print(f"✅ تم تحديد الملف الصوتي من Google Drive: {raw_audio_path}")

# Persist raw_audio_path for reconnect recovery (local + Drive)
_cfg["raw_audio_path"] = str(raw_audio_path)
_CFG_PATH.write_text(_json.dumps(_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
if SAVE_TO_DRIVE and Path("/content/drive/MyDrive").exists():
    try:
        shutil.copy2(str(_CFG_PATH), str(drive_dir / "voice_config.json"))
    except Exception:
        pass
""",
            title="form",
        ),
        md_cell(
            """## 3️⃣ تثبيت مكتبات الصوت وتنظيف ملف الصوت تلقائياً
يثبّت `espeak-ng` و `ffmpeg` و `python3-dev` و `coqui-tts` (`idiap/coqui-ai-TTS`) و `faster-whisper`، وعند تفعيل `Piper ONNX` يبني **`OHF-Voice/piper1-gpl`**. وبعد التثبيت ينظف ملف الصوت ويحوّله تلقائياً إلى **Mono 22050 Hz WAV**."""
        ),
        code_cell(
            "# @title تثبيت مكتبات الصوت وتنظيف الملف الصوتي\n"
            + self_heal_config_py
            + "\n"
            + ensure_voice_runtime_py
            + "\n"
            + ensure_clean_helper_py
            + """
from pathlib import Path
import torch
from IPython.display import Audio, display

_has_drive_cache = (
    SAVE_TO_DRIVE
    and Path("/content/drive/MyDrive").exists()
    and (Path(DRIVE_OUTPUT_DIR) / "gemma_voice_xtts_latents.pth").exists()
    and (Path(DRIVE_OUTPUT_DIR) / "piper_dataset_backup.tar").exists()
    and not FORCE_REBUILD_DATASET
)
if _has_drive_cache and NEED_PIPER:
    print("⚡ البصمة وأرشيف المقاطع جاهزان في Google Drive — تثبيت متطلبات Piper فقط لتسريع التشغيل.", flush=True)
    ensure_voice_runtime(need_xtts=False, need_whisper=False, need_piper=True)
else:
    ensure_voice_runtime(need_xtts=True, need_whisper=True, need_piper=NEED_PIPER)
print("🚀 GPU متاح:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)

clean_wav_path, clean_duration_sec = ensure_clean_voice_wav()
clean_duration_min = round(clean_duration_sec / 60.0, 2)
print(f"✅ اكتمل تجهيز البيئة وتنظيف الصوت! المدة الصافية: {round(clean_duration_sec, 1)} ثانية ({clean_duration_min} دقيقة)", flush=True)
display(Audio(str(clean_wav_path)))
""",
            title="form",
        ),
        md_cell(
            """## 4️⃣ استخراج بصمة الصوت (`XTTS-v2`) وتجربتها بالفصحى والخليجي
تُحفظ البصمة الصوتية الرقمية في ملف **`gemma_voice_xtts_latents.pth`** وتُنسخ فوراً إلى **Google Drive** مع عينتين حيتين مسموعتين داخل المتصفح. تتثبّت المكتبات تلقائياً لو شغّلت هذه الخلية بمفردها بعد إعادة تشغيل الجلسة."""
        ),
        code_cell(
            "# @title استخراج بصمة XTTS-v2 وسماع تجربة فورية\n"
            + self_heal_config_py
            + "\n"
            + ensure_voice_runtime_py
            + "\n"
            + ensure_clean_helper_py
            + """
import os
import shutil
import subprocess
from pathlib import Path
import torch
from IPython.display import Audio, display

_drive_latents = Path(DRIVE_OUTPUT_DIR) / "gemma_voice_xtts_latents.pth"
_drive_tar = Path(DRIVE_OUTPUT_DIR) / "piper_dataset_backup.tar"
_has_drive_cache = (
    SAVE_TO_DRIVE
    and Path("/content/drive/MyDrive").exists()
    and _drive_latents.exists()
    and _drive_tar.exists()
    and not FORCE_REBUILD_DATASET
)
latents_path = Path("/content/gemma_voice_xtts_latents.pth")

if _has_drive_cache and NEED_PIPER:
    if not latents_path.exists():
        shutil.copy2(str(_drive_latents), str(latents_path))
    print("⚡ بصمة الصوت وأرشيف الـ 250 مقطعاً جاهزان مسبقاً في Google Drive — تم تخطي إعادة تحميل XTTS-v2 (1.9 GB) للانتقال مباشرة لتدريب Piper!", flush=True)
else:
    ensure_voice_runtime(need_xtts=True, need_whisper=False, need_piper=False)
    import soundfile as sf

    clean_wav_path, clean_duration_sec = ensure_clean_voice_wav()
    print(f"🎧 مدة الصوت الصافية: {round(clean_duration_sec, 1)} ثانية", flush=True)

    xtts_model = None
    gpt_cond_latent = None
    speaker_embedding = None

    # Needed whenever user exports XTTS OR needs synthetic distillation (< 10 min)
    NEED_XTTS_MODEL = NEED_XTTS_EXPORT or (NEED_PIPER and clean_duration_sec < 600.0)

    if NEED_XTTS_MODEL:
        from TTS.api import TTS
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("⏳ جاري تحميل محرك XTTS-v2 متعدد اللغات ...", flush=True)
        tts_api = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
        xtts_model = tts_api.synthesizer.tts_model

        # Use up to first 60 seconds for crisp conditioning latents
        ref_cond_wav = Path("/content/ref_cond_clip.wav")
        if clean_duration_sec > 60.0:
            subprocess.check_call([
                "ffmpeg", "-y", "-i", str(clean_wav_path),
                "-t", "60", "-ac", "1", "-ar", "22050", str(ref_cond_wav)
            ])
        else:
            shutil.copy2(str(clean_wav_path), str(ref_cond_wav))

        print("🧬 جاري استخراج البصمة الصوتية الرقمية ...", flush=True)
        gpt_cond_latent, speaker_embedding = xtts_model.get_conditioning_latents(
            audio_path=[str(ref_cond_wav)]
        )
        torch.save(
            {
                "voice_name": VOICE_NAME,
                "gpt_cond_latent": gpt_cond_latent.detach().cpu(),
                "speaker_embedding": speaker_embedding.detach().cpu(),
            },
            str(latents_path),
        )
        print(f"✅ تم حفظ بصمة الصوت: {latents_path}", flush=True)

        if SAVE_TO_DRIVE and Path("/content/drive/MyDrive").exists():
            shutil.copy2(str(latents_path), str(_drive_latents))
            print(f"☁️ تم نسخ البصمة إلى Google Drive: {DRIVE_OUTPUT_DIR}/{latents_path.name}", flush=True)

        if NEED_XTTS_EXPORT:
            preview_samples = [
                ("معاينة الفصحى", "السَّلَامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ، أَنَا صَوْتُ جِيمَا الْعَرَبِيُّ الْجَدِيدُ وَيُسْعِدُنِي مُسَاعَدَتُكَ."),
                ("معاينة الخليجي", "يَا هَلَا وَمَسْهَلَا بِكْ، أَبْشِرْ يَا طَوِيلَ الْعُمُرْ، الصَّوْتُ الْحِينْ جَاهِزٌ وَيَشْتَغِلْ مَعَكْ."),
            ]
            for label, sentence in preview_samples:
                out_preview = Path(f"/content/preview_{label.replace(' ', '_')}.wav")
                out = xtts_model.inference(
                    text=sentence,
                    language="ar",
                    gpt_cond_latent=gpt_cond_latent,
                    speaker_embedding=speaker_embedding,
                    temperature=0.65,
                )
                sf.write(str(out_preview), out["wav"], 24000)
                print(f"🔊 {label}: {sentence}", flush=True)
                display(Audio(str(out_preview)))
    else:
        print("ℹ️ تم تخطي XTTS-v2 لأن تسجيلك طويل (>= 10 دقائق) واخترت Piper ONNX فقط.", flush=True)
""",
            title="form",
        ),
        md_cell(
            """## 5️⃣ بناء وحفظ أرشيف بيانات تدريب الصوت الأوفلاين (`wavs/` + `metadata.csv`)
- **تسجيل قصير (< 10 دقائق):** يستخدم **331 جملة عربية فصحى وخليجية مشكّلة** مضمّنة في النوتبوك لتوليد عينات بصوتك عبر `XTTS-v2` (بتردد `22050 Hz`).
- **تسجيل طويل (>= 10 دقائق):** يقطّع صوتك الحقيقي عند لحظات الصمت ويفرّغ النص العربي تلقائياً عبر `faster-whisper` (`large-v3-turbo`).
- **حماية كاملة من إعادة تشغيل السيرفر:** تثبّت المكتبات تلقائياً لو كانت ناقصة، وتحفظ **أرشيف `piper_dataset_backup.tar`** مباشرة في **Google Drive** حتى لا يُفقد أي مقطع أبداً!"""
        ),
        code_cell(
            "# @title تجهيز وحفظ مقاطع WAV وملف metadata.csv في Google Drive\n"
            + self_heal_config_py
            + "\n"
            + ensure_voice_runtime_py
            + "\n"
            + ensure_clean_helper_py
            + "\n"
            + embedded_prompts_py
            + "\n"
            + dataset_builder_helper_py
            + """
if NEED_PIPER:
    ensure_voice_runtime(need_xtts=False, need_whisper=False, need_piper=False)
    META_CSV, WAVS_DIR = build_or_restore_piper_dataset(force_rebuild=bool(FORCE_REBUILD_DATASET))
else:
    print("ℹ️ تم تخطي بناء بيانات Piper لأنك اخترت XTTS فقط.")
""",
            title="form",
        ),
        md_cell(
            """## 6️⃣ تدريب موديل الصوت العربي الأوفلاين وتصديره إلى `.onnx` (`Piper1-GPL`)
- **فحص مسبق فوري:** إذا كان ملف `.onnx` النهائي جاهزاً ومحفوظاً مسبقاً في Google Drive يعرضه فوراً خلال ثوانٍ دون إعادة التدريب.
- **تدريب مباشر وسريع مع تقدم حي:** يعمل مباشرة عبر `Lightning Trainer` بدون حفظ عشرات الـ checkpoints الثقيلة (توفير ~255 GB من الكتابة على القرص!) وبدون تجميد `num_workers`، ويطبع التقدم والوقت المتبقي بالعربية مباشرةً كل 5 جولات.
- تنزّل نقطة البداية العربية الرسمية (`ar/ar_JO/kareem/medium`) وتصدر **`ar_SA-<اسم_الصوت>-medium.onnx`** + **`.onnx.json`** وتحفظهما فوراً في **Google Drive** ثم تفصل GPU."""
        ),
        code_cell(
            "# @title تدريب Piper VITS السريع (تقدم حي) وتصدير ONNX إلى Google Drive\n"
            + self_heal_config_py
            + "\n"
            + ensure_voice_runtime_py
            + "\n"
            + ensure_clean_helper_py
            + "\n"
            + embedded_prompts_py
            + "\n"
            + dataset_builder_helper_py
            + """
import gc
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import torch
from IPython.display import Audio, display

if NEED_PIPER:
    dest_dir = Path(DRIVE_OUTPUT_DIR)
    final_onnx = Path(f"/content/ar_SA-{VOICE_NAME}-medium.onnx")
    config_json = Path(f"/content/ar_SA-{VOICE_NAME}-medium.onnx.json")
    test_wav = Path("/content/test_piper_onnx.wav")
    test_text = "مَرْحَبًا، أَنَا صَوْتُ جِيمَا الْعَرَبِيُّ بَعْدَ التَّدْرِيبِ الأُوفْلَايْنِ."
    drive_onnx = dest_dir / final_onnx.name
    drive_json = dest_dir / config_json.name
    drive_test_wav = dest_dir / test_wav.name

    _already_done = (
        SAVE_TO_DRIVE
        and not FORCE_REBUILD_DATASET
        and Path("/content/drive/MyDrive").exists()
        and drive_onnx.exists()
        and drive_onnx.stat().st_size > 5 * 1024**2
        and drive_json.exists()
    )

    if _already_done:
        shutil.copy2(str(drive_onnx), str(final_onnx))
        shutil.copy2(str(drive_json), str(config_json))
        print(f"🎉 موديل الصوت الأوفلاين مكتمل ومحفوظ مسبقاً في Google Drive! ({final_onnx.name}, {round(final_onnx.stat().st_size / 1024**2, 1)} MB)", flush=True)
        print("ℹ️ لإعادة التدريب من الصفر فعّل خيار FORCE_REBUILD_DATASET في الخلية 1.", flush=True)
        if drive_test_wav.exists() and drive_test_wav.stat().st_size > 1000:
            shutil.copy2(str(drive_test_wav), str(test_wav))
            print(f"🔊 معاينة ملف ONNX المحفوظ مسبقاً: {test_text}", flush=True)
            display(Audio(str(test_wav)))
        else:
            try:
                piper_src = "/content/piper1-gpl/src"
                if Path(piper_src).exists() and piper_src not in sys.path:
                    sys.path.insert(0, piper_src)
                from piper_tts import PiperVoice
                import wave
                voice = PiperVoice.load(str(final_onnx), config_path=str(config_json))
                with wave.open(str(test_wav), "wb") as wf:
                    voice.synthesize_wav(test_text, wf)
                shutil.copy2(str(test_wav), str(drive_test_wav))
                print(f"🔊 معاينة ملف ONNX النهائي: {test_text}", flush=True)
                display(Audio(str(test_wav)))
            except Exception as _prev_exc:
                print(f"ℹ️ الملف جاهز في Google Drive (تعذرت المعاينة التلقائية: {_prev_exc})", flush=True)
    else:
        ensure_voice_runtime(need_xtts=False, need_whisper=False, need_piper=True)
        META_CSV, WAVS_DIR = build_or_restore_piper_dataset(force_rebuild=bool(FORCE_REBUILD_DATASET))

        from huggingface_hub import hf_hub_download
        import lightning as L
        from lightning.pytorch.callbacks import Callback

        piper_src = "/content/piper1-gpl/src"
        if Path(piper_src).exists() and piper_src not in sys.path:
            sys.path.insert(0, piper_src)
        sub_env = {**os.environ, "PYTHONPATH": f"{piper_src}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")}

        from piper_tts.train.checkpoint import allow_checkpoint_paths
        from piper_tts.train.vits.dataset import VitsDataModule
        from piper_tts.train.vits.lightning import VitsModel

        # Free XTTS GPU memory before launching Piper training
        if globals().get("xtts_model") is not None:
            del globals()["xtts_model"]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("📥 تنزيل نقطة البداية العربية (rhasspy/piper-checkpoints) ...", flush=True)
        ckpt_base = hf_hub_download(
            repo_id="rhasspy/piper-checkpoints",
            repo_type="dataset",
            filename="ar/ar_JO/kareem/medium/epoch=5079-step=1682020.ckpt",
        )
        print(f"✓ نقطة البداية: {ckpt_base}", flush=True)

        cache_dir = Path("/content/piper_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        run_root = Path("/content/piper_run")
        run_root.mkdir(parents=True, exist_ok=True)

        n_rows = sum(1 for l in META_CSV.read_text(encoding="utf-8").splitlines() if l.strip())
        piper_bs_int = 16 if n_rows >= 64 else (8 if n_rows >= 24 else 4)
        max_ep = int(PIPER_EPOCHS)
        use_gpu = torch.cuda.is_available()
        accel = "gpu" if use_gpu else "cpu"
        prec = "bf16-mixed" if (use_gpu and torch.cuda.get_device_capability(0)[0] >= 8) else "32-true"
        print(f"📊 مقاطع التدريب: {n_rows} | batch_size={piper_bs_int} | epochs={max_ep} | device={accel} | precision={prec}", flush=True)

        allow_checkpoint_paths()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        datamodule = VitsDataModule(
            csv_path=str(META_CSV),
            cache_dir=str(cache_dir),
            espeak_voice="ar",
            config_path=str(config_json),
            voice_name=VOICE_NAME,
            sample_rate=22050,
            audio_dir=str(WAVS_DIR),
            num_symbols=256,
            num_speakers=1,
            batch_size=piper_bs_int,
            num_workers=0,
            length_bucketing=True,
        )

        vits_model = VitsModel(
            batch_size=piper_bs_int,
            sample_rate=22050,
            num_symbols=256,
            num_speakers=1,
            mos_metric="none",
            warmstart_ckpt=str(ckpt_base),
        )

        class _LiveArabicProgressCallback(Callback):
            def __init__(self, total_epochs):
                super().__init__()
                self.total_epochs = total_epochs
                self.t0 = 0.0

            def on_train_start(self, trainer, pl_module):
                self.t0 = time.time()
                print(f"🚀 بدأ التدريب الفعلي لـ Piper ({self.total_epochs} جولة، بدون حفظ ملفات وسطية ثقيلة) ...", flush=True)

            def on_train_epoch_end(self, trainer, pl_module):
                if trainer.sanity_checking:
                    return
                ep = int(trainer.current_epoch) + 1
                if ep == 1 or ep % 5 == 0 or ep == self.total_epochs:
                    elapsed_s = max(1e-6, time.time() - self.t0)
                    elapsed_m = elapsed_s / 60.0
                    avg_ep_s = elapsed_s / ep
                    eta_m = max(0.0, avg_ep_s * (self.total_epochs - ep) / 60.0)
                    mel_val = trainer.callback_metrics.get("train_mel")
                    mel_txt = f" | train_mel={round(float(mel_val.item() if hasattr(mel_val, 'item') else mel_val), 3)}" if mel_val is not None else ""
                    print(f"⏳ الجولة {ep}/{self.total_epochs}{mel_txt} | مضى: {elapsed_m:.1f} د | المتبقي تقريباً: {eta_m:.1f} د", flush=True)

        trainer = L.Trainer(
            accelerator=accel,
            devices=1,
            precision=prec,
            max_epochs=max_ep,
            default_root_dir=str(run_root),
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            limit_val_batches=0,
            callbacks=[_LiveArabicProgressCallback(max_ep)],
        )

        trainer.fit(vits_model, datamodule=datamodule)

        # Save ONE lightweight weights-only checkpoint (~145 MB instead of ~255 GB!)
        best_ckpt = run_root / "final_piper_weights.ckpt"
        trainer.save_checkpoint(str(best_ckpt), weights_only=True)
        print(f"💾 تم حفظ الأوزان النهائية الخفيفة: {best_ckpt.name} ({round(best_ckpt.stat().st_size / 1024**2, 1)} MB)", flush=True)

        # Free GPU/RAM before ONNX export
        del trainer, vits_model, datamodule
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("📦 جاري تصدير ملف ONNX النهائي ...", flush=True)
        _exp_proc = subprocess.Popen(
            [
                sys.executable, "-m", "piper_tts.train.export_onnx",
                "--checkpoint", str(best_ckpt),
                "--output-file", str(final_onnx),
            ],
            env=sub_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for _ln in _exp_proc.stdout:
            _s = _ln.rstrip()
            if _s:
                print(_s, flush=True)
        if _exp_proc.wait() != 0:
            raise RuntimeError(f"فشل تصدير ONNX (رمز الخروج: {_exp_proc.returncode})")
        print(f"🎉 تم تصدير الصوت الأوفلاين بنجاح: {final_onnx.name} ({round(final_onnx.stat().st_size / 1024**2, 1)} MB)", flush=True)

        # Save ONNX + config to Google Drive IMMEDIATELY before preview synthesis
        if SAVE_TO_DRIVE and Path("/content/drive/MyDrive").exists():
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(final_onnx), str(drive_onnx))
            shutil.copy2(str(config_json), str(drive_json))
            print(f"☁️ تم حفظ ملفات ONNX فوراً في Google Drive: {dest_dir}", flush=True)

        # Quick live synthesis test from the exported ONNX file
        try:
            from piper_tts import PiperVoice
            import wave
            voice = PiperVoice.load(str(final_onnx), config_path=str(config_json))
            with wave.open(str(test_wav), "wb") as wf:
                voice.synthesize_wav(test_text, wf)
            print(f"🔊 معاينة ملف ONNX النهائي: {test_text}", flush=True)
            display(Audio(str(test_wav)))
            if SAVE_TO_DRIVE and Path("/content/drive/MyDrive").exists() and test_wav.exists():
                shutil.copy2(str(test_wav), str(drive_test_wav))
        except Exception as exc:
            print(f"ℹ️ تم التصدير والحفظ بنجاح (تعذرت المعاينة التلقائية: {exc})", flush=True)
else:
    print("✅ اكتملت المهمة (XTTS فقط).", flush=True)

if SAVE_TO_DRIVE and Path("/content/drive/MyDrive").exists():
    print("\\n📂 الملفات المحفوظة في Google Drive:", flush=True)
    for p in sorted(Path(DRIVE_OUTPUT_DIR).iterdir()):
        size_mb = round(p.stat().st_size / 1024**2, 2) if p.is_file() else "folder"
        print(f" - {p.name} ({size_mb})", flush=True)

if SAVE_TO_DRIVE and AUTO_DISCONNECT_GPU:
    try:
        from google.colab import runtime
        print("🔌 اكتمل الحفظ في Google Drive — جاري فصل الجلسة تلقائياً للحفاظ على رصيد وحدات Gemini Pro...", flush=True)
        runtime.unassign()
    except Exception:
        pass
""",
            title="form",
        ),
    ]
    return make_notebook(cells)


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    seed_path = DATA_DIR / "arabic_msa_gulf_seed.jsonl"
    prompts_path = DATA_DIR / "voice_arabic_prompts.txt"

    seed_lines = [l.strip() for l in seed_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    prompt_lines = [l.strip() for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    nb1 = build_gemma4_notebook(seed_lines)
    nb2 = build_voice_notebook(prompt_lines)

    validate_notebook_ast(nb1, "1_Train_Gemma4_E4B_Uncensored_Arabic_Gulf.ipynb")
    validate_notebook_ast(nb2, "2_Train_Arabic_Voice_Model.ipynb")

    nb1_path = NOTEBOOKS_DIR / "1_Train_Gemma4_E4B_Uncensored_Arabic_Gulf.ipynb"
    nb2_path = NOTEBOOKS_DIR / "2_Train_Arabic_Voice_Model.ipynb"

    nb1_path.write_text(json.dumps(nb1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    nb2_path.write_text(json.dumps(nb2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[ok] Generated {nb1_path} ({len(nb1['cells'])} cells, {len(seed_lines)} embedded seed convos)")
    print(f"[ok] Generated {nb2_path} ({len(nb2['cells'])} cells, {len(prompt_lines)} embedded Arabic voice prompts)")
    print("ALL_NOTEBOOK_CELLS_AST_VALID")


if __name__ == "__main__":
    main()
