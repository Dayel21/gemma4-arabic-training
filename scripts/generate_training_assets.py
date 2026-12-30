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

    cells = [
        md_cell(
            """# تدريب Gemma 4 E4B (Uncensored) على الفصحى واللهجة الخليجية

هذا النوتبوك جاهز للتشغيل **مباشرة من متصفح الجوال** على **Google Colab**.
إذا كان لديك اشتراك **Gemini Pro (Google AI Pro)** ستحصل تلقائياً على **200 وحدة حوسبة شهرية في Colab** تتيح لك اختيار كروت **`L4 GPU` أو `A100 GPU`** (يخلص التدريب في ~15–20 دقيقة تقريباً) بالإضافة إلى **`T4 GPU`**.

### خطوات سريعة من جوالك:
1. من القائمة العلوية اختر: **Runtime ← Change runtime type ← L4 GPU** (أو **`A100 GPU`** لمشتركي Gemini Pro، أو **`T4 GPU`**).
2. في الخلية الأولى بالأسفل يمكنك **تحديد النسخة (Uncensored)** التي تريد تدريبها أو كتابة أي مسار مخصص.
3. اضغط **Runtime ← Run all** واتركه يعمل حتى يحفظ النسخة المدربة تلقائياً في **Google Drive** ثم يفصل الجلسة للحفاظ على رصيد وحداتك.

> **تنبيه مهم:** هذه الصفحة مخصصة للتدريب فقط (تصدير `GGUF` / `SafeTensors` / `LoRA`)."""
        ),
        code_cell(
            """# @title 1️⃣ إعدادات التدريب وتحديد النسخة (عدّل ما يناسبك ثم شغّل الكل)
BASE_MODEL = "huihui-ai/Huihui-gemma-4-E4B-it-abliterated" # @param ["huihui-ai/Huihui-gemma-4-E4B-it-abliterated", "prithivMLmods/gemma-4-E4B-it-Uncensored-MAX", "llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic", "InfinimindCreations/gemma-4-E4B-it-uncensored", "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive", "unsloth/gemma-4-E4B-it", "unsloth/gemma-4-E2B-it"]
CUSTOM_MODEL_PATH = "" # @param {type:"string"}
DATASET_MODE = "البذرة المتقنة + بيانات عربية مفتوحة (موصى به)" # @param ["البذرة المتقنة + بيانات عربية مفتوحة (موصى به)", "البذرة المتقنة فقط (سريع)", "ملف JSONL خاص أرفعه بنفسي"]
DIALECT_BALANCE = "متوازن: فصحى + خليجي (50/50)" # @param ["متوازن: فصحى + خليجي (50/50)", "تركيز أكبر على اللهجة الخليجية (70/30)", "تركيز أكبر على الفصحى (70/30)"]
NUM_EPOCHS = 2 # @param {type:"slider", min:1, max:5, step:1}
LORA_RANK = 16 # @param [8, 16, 32] {type:"raw"}
LEARNING_RATE = 2e-4 # @param {type:"number"}
MAX_EXTERNAL_SAMPLES = 1200 # @param {type:"slider", min:300, max:3000, step:300}
SEED_REPEAT = 5 # @param {type:"slider", min:1, max:10, step:1}
EXPORT_FORMAT = "GGUF Q4_K_M للجوال (~4.5GB) + LoRA" # @param ["GGUF Q4_K_M للجوال (~4.5GB) + LoRA", "GGUF Q8_0 عالي الدقة (~8GB) + LoRA", "Merged 16-bit SafeTensors + LoRA", "LoRA Adapter فقط"]
SAVE_TO_DRIVE = True # @param {type:"boolean"}
DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/Gemma4_Uncensored_Arabic" # @param {type:"string"}
AUTO_DISCONNECT_GPU = True # @param {type:"boolean"}

SELECTED_MODEL = CUSTOM_MODEL_PATH.strip() or BASE_MODEL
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
تستخدم هذه الخلية تسلسل التثبيت الرسمي المتوافق مع **Gemma 4** و `transformers==5.5.0` في Colab (يستغرق عادةً 2 إلى 4 دقائق)."""
        ),
        code_cell(
            """# @title ربط Google Drive وتثبيت المكتبات
import importlib.metadata as _md
import os
import subprocess
import sys

if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
    print(f"📁 تم ربط Google Drive: {DRIVE_OUTPUT_DIR}")

def _pip_run(args):
    cmd = [sys.executable, "-m", "pip", "install", "-q"] + args
    print("▶", " ".join(cmd))
    subprocess.check_call(cmd)

in_colab = "COLAB_" in "".join(os.environ.keys())
if in_colab:
    _pip_run(["sentencepiece", "protobuf", "datasets==4.3.0", "huggingface_hub>=0.34.0", "hf_transfer"])
    _pip_run(["--no-deps", "unsloth_zoo", "bitsandbytes", "accelerate", "peft", "trl", "triton", "unsloth"])
    subprocess.check_call(["unsloth", "install-kernels"])
    _pip_run(["--no-deps", "--upgrade", "torchao>=0.16.0", "timm"])
else:
    _pip_run(["unsloth", "timm"])

_pip_run(["--no-deps", "transformers==5.5.0", "tokenizers>=0.22.0,<=0.23.0"])
_pip_run(["huggingface_hub>=1.5.0,<2.0"])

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
    _pip_run([_torchcodec])
except Exception as _exc:
    print(f"⚠️ تعذر تثبيت {_torchcodec} (غير ضروري للتدريب النصي): {_exc}")

import torch
torch._dynamo.config.recompile_limit = 64
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"🚀 كرت الشاشة جاهز: {props.name} ({round(props.total_memory / 1024**3, 1)} GB VRAM)")
else:
    print("⚠️ تنبيه: لم يتم اكتشاف GPU! غيّر نوع Runtime إلى T4 GPU.")
""",
            title="form",
        ),
        md_cell(
            """## 3️⃣ تحميل النسخة المحددة وتفعيل LoRA
يتم تحميل النسخة بضغط 4-bit (QLoRA) لتناسب كرت شاشة Colab المجاني، مع تفعيل التدريب على طبقات اللغة فقط والحفاظ على قدرات النموذج الأصلية في الفهم والاستماع."""
        ),
        code_cell(
            """# @title تحميل النموذج وتجهيز قالب محادثة Gemma 4
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template
import torch

MAX_SEQ_LENGTH = 2048

# Optional HF token if loading a gated/private repo
hf_token = None
try:
    from google.colab import userdata
    hf_token = userdata.get("HF_TOKEN")
except Exception:
    hf_token = os.environ.get("HF_TOKEN") or None

print(f"⏳ جاري تحميل: {SELECTED_MODEL} ...")
model, tokenizer = FastModel.from_pretrained(
    model_name=SELECTED_MODEL,
    dtype=None,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
    full_finetuning=False,
    token=hf_token,
)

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
print("✅ تم تحميل النموذج وتفعيل طبقات LoRA بنجاح!")
""",
            title="form",
        ),
        md_cell(
            """## 4️⃣ تجهيز ودمج بيانات الفصحى واللهجة الخليجية (مضمّنة بالكامل)
يحتوي النوتبوك تلقائياً على **129 محادثة منتقاة** بين الفصحى واللهجة الخليجية الطبيعية (بصياغة نظيفة خالية من الرموز التنسيقية لتناسب النطق الصوتي لاحقاً)، ويمكنه دمجها مع بيانات عربية مفتوحة من Hugging Face."""
        ),
        code_cell(
            f"""# @title بناء وتنظيف مجموعة البيانات وتطبيق قالب Gemma 4
import json
import random
import re
from collections import Counter
from pathlib import Path
from datasets import Dataset, load_dataset

DEFAULT_SYSTEM_PROMPT = (
    "أنت مساعد ذكي يتحدث العربية الفصحى واللهجة الخليجية بطلاقة وطبيعية. "
    "جاوب بنفس أسلوب ولهجة المتحدث بصياغة سلسة وواضحة مناسبة للنطق الصوتي "
    "المباشر دون رموز تنسيق."
)

{embedded_seed_py}

def clean_for_speech(text: str) -> str:
    if not text:
        return ""
    out = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    out = re.sub(r"https?://\\S+|www\\.\\S+", "", out, flags=re.IGNORECASE)
    out = re.sub(r"`([^`]+)`", r"\\1", out)
    out = re.sub(r"^\\s*#{{1,6}}\\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"\\*{{1,3}}([^*]+)\\*{{1,3}}", r"\\1", out)
    out = re.sub(r"_{{1,2}}([^_]+)_{{1,2}}", r"\\1", out)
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
        print(f"📝 تم إنشاء ملف البذرة تلقائياً: {{path}} ({{len(EMBEDDED_SEED_LINES)}} محادثة)")
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        obj = json.loads(raw)
        convos = []
        for t in obj["conversations"]:
            role = t["role"]
            content = clean_for_speech(t["content"]) if role == "assistant" else t["content"].strip()
            convos.append({{"role": role, "content": content}})
        rows.append({{"dialect": obj.get("dialect", "msa"), "conversations": convos}})
    return rows

def extract_pair(row):
    if "instruction" in row and "output" in row:
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        return (f"{{inst}}\\n{{inp}}".strip() if inp else inst), out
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
            print(f"🌐 سحب عينات من {{repo}} ...")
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
                external_records.append({{
                    "dialect": d_label,
                    "conversations": [
                        {{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}},
                        {{"role": "user", "content": u}},
                        {{"role": "assistant", "content": a}},
                    ],
                }})
                kept += 1
            print(f"   ✓ أُخذت {{kept}} عينة نظيفة من {{repo}}")
        except Exception as exc:
            print(f"   ⚠️ تم تخطي {{repo}}: {{exc}}")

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
    elif "الفصحى" in DIALECT_BALANCE:
        combined.extend(external_records)
    else:
        combined.extend(external_records)

rng.shuffle(combined)
print("📊 توزيع اللهجات قبل التنسيق:", dict(Counter(r["dialect"] for r in combined)))

def to_gemma4_text(convo):
    return tokenizer.apply_chat_template(
        convo,
        tokenize=False,
        add_generation_prompt=False,
    )

dataset = Dataset.from_list([
    {{"text": to_gemma4_text(r["conversations"])}}
    for r in combined
])
print(f"✅ إجمالي أمثلة التدريب الجاهزة: {{len(dataset)}}")
print("\\n--- مثال من النص المنسّق ---")
print(dataset[0]["text"][:450])
""",
            title="form",
        ),
        md_cell(
            """## 5️⃣ بدء التدريب (مع حساب الخسارة على ردود المساعد فقط)
> **ملاحظة مطمئنة حول قيمة `loss`:** في نماذج **Gemma 4 E4B** متعددة الوسائط قد يبدأ `loss` حول **`10` إلى `15`** ثم ينزل تدريجياً — هذا سلوك طبيعي تماماً وموثق رسمياً في Unsloth بسبب بنية المفردات والطبقات المدمجة (`PLE`)."""
        ),
        code_cell(
            """# @title تشغيل التدريب (QLoRA)
from trl import SFTConfig, SFTTrainer
from unsloth.chat_templates import train_on_responses_only

batch_size = 1
grad_accum = 4
if torch.cuda.is_available():
    gpu_stats = torch.cuda.get_device_properties(0)
    vram_gb = gpu_stats.total_memory / 1024**3
    if vram_gb >= 20.0:
        batch_size = 2
        grad_accum = 2
    print(f"⚙️ إعدادات الذاكرة التلقائية ({gpu_stats.name} / {round(vram_gb, 1)} GB): batch_size={batch_size}, grad_accum={grad_accum}")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    eval_dataset=None,
    args=SFTConfig(
        dataset_text_field="text",
        max_length=MAX_SEQ_LENGTH,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        warmup_steps=10,
        num_train_epochs=int(NUM_EPOCHS),
        learning_rate=float(LEARNING_RATE),
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=3407,
        output_dir="/content/gemma4_outputs",
        report_to="none",
    ),
)

trainer = train_on_responses_only(trainer)

if torch.cuda.is_available():
    gpu_stats = torch.cuda.get_device_properties(0)
    start_mem = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
    print(f"GPU: {gpu_stats.name} | الذاكرة المحجوزة قبل التدريب: {start_mem} GB")

trainer_stats = trainer.train()
runtime_min = round(trainer_stats.metrics["train_runtime"] / 60, 2)
print(f"🎉 اكتمل التدريب بنجاح خلال {runtime_min} دقيقة!")
""",
            title="form",
        ),
        md_cell(
            """## 6️⃣ اختبار المحادثة مباشرة (خليجي + فصحى)
تأكد من طلاقة النموذج في اللهجتين وخلو الردود من الرموز التنسيقية المزعجة للنطق الصوتي."""
        ),
        code_cell(
            """# @title تجربة النموذج المدرب الآن
from transformers import TextStreamer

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
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\\n🧑 المستخدم: {prompt}")
    print("🤖 جيما: ", end="", flush=True)
    _ = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        top_p=0.95,
        top_k=64,
        streamer=TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True),
        use_cache=True,
    )

test_reply("هلا والله، وش رأيك أرتب يومي بدون ضغط؟")
test_reply("اشرح لي بإيجاز كيف تتكون السحب وينزل المطر؟")
""",
            title="form",
        ),
        md_cell(
            """## 7️⃣ التصدير والحفظ التلقائي في Google Drive
- يُحفظ دائماً مجلد `lora_adapter/` الخفيف أولاً كنسخة احتياطية سريعة.
- **معلومة تقنية مهمة تم التعامل معها تلقائياً:** التصدير المباشر عبر Unsloth لـ `Gemma 4` يدعم `Q8_0` و `BF16` و `F16` فقط؛ لذلك عند اختيار **`GGUF Q4_K_M للجوال`** يقوم الكود تلقائياً بالتصدير إلى `Q8_0` أولاً ثم ضغطه بأداة `llama-quantize` إلى **`gemma4-e4b-uncensored-ar-gulf-Q4_K_M.gguf`** ونسخه مباشرة إلى **Google Drive**."""
        ),
        code_cell(
            """# @title حفظ LoRA وتصدير GGUF / SafeTensors إلى Google Drive
import glob
import os
import shutil
import subprocess
from pathlib import Path

OUT_DIR = Path(DRIVE_OUTPUT_DIR) if SAVE_TO_DRIVE else Path("/content/gemma4_exported")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Always save lightweight LoRA adapter first
lora_dir = OUT_DIR / "lora_adapter"
lora_dir.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(lora_dir))
tokenizer.save_pretrained(str(lora_dir))
print(f"✅ تم حفظ LoRA Adapter في: {lora_dir}")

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
    matches = glob.glob("/content/**/llama-quantize", recursive=True)
    for m in matches:
        if os.path.isfile(m) and os.access(m, os.X_OK):
            return m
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

def find_exported_q8(base_name: str):
    patterns = [
        f"{base_name}/**/*Q8_0*.gguf",
        f"{base_name}_gguf/**/*Q8_0*.gguf",
        f"{base_name}/**/*.gguf",
        f"{base_name}_gguf/**/*.gguf",
    ]
    for pat in patterns:
        found = sorted(glob.glob(pat, recursive=True))
        if found:
            return Path(found[0])
    return None

if "Q4_K_M" in EXPORT_FORMAT or "Q8_0" in EXPORT_FORMAT:
    export_base = "/content/gemma4_ar_gguf"
    print("⏳ جاري تصدير النسخة المدمجة بصيغة GGUF (Q8_0) ...")
    model.save_pretrained_gguf(
        export_base,
        tokenizer,
        quantization_method="Q8_0",
    )
    q8_path = find_exported_q8(export_base)
    if not q8_path:
        raise FileNotFoundError("لم يُعثر على ملف Q8_0 GGUF الناتج.")
    print(f"📦 ملف Q8_0 الناتج: {q8_path} ({round(q8_path.stat().st_size / 1024**3, 2)} GB)")

    if "Q4_K_M" in EXPORT_FORMAT:
        qbin = ensure_llama_quantize()
        q4_local = Path("/content/gemma4-e4b-uncensored-ar-gulf-Q4_K_M.gguf")
        print("⏳ جاري ضغط النموذج إلى Q4_K_M للجوال ...")
        subprocess.check_call([qbin, str(q8_path), str(q4_local), "Q4_K_M"])
        dest_q4 = OUT_DIR / q4_local.name
        shutil.copy2(str(q4_local), str(dest_q4))
        print(f"🎉 تم حفظ ملف الجوال Q4_K_M بنجاح: {dest_q4} ({round(dest_q4.stat().st_size / 1024**3, 2)} GB)")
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
    model.save_pretrained_merged(str(merged_dir), tokenizer)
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

    # Shared compact self-healing config + audio loader snippet for Cells 3, 4, 5
    # Kept free of outer f-string braces so it can be inserted verbatim into plain strings.
    self_heal_config_py = """import json as _json
import os as _os
from pathlib import Path as _Path

_CFG_PATH = _Path("/content/voice_config.json")
_cfg = {}
if _CFG_PATH.exists():
    try:
        _cfg = _json.loads(_CFG_PATH.read_text(encoding="utf-8"))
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
    PIPER_EPOCHS = int(_cfg.get("PIPER_EPOCHS", 25))
if "SYNTHETIC_CLIPS_COUNT" not in globals():
    SYNTHETIC_CLIPS_COUNT = int(_cfg.get("SYNTHETIC_CLIPS_COUNT", 250))
if "SAVE_TO_DRIVE" not in globals():
    SAVE_TO_DRIVE = bool(_cfg.get("SAVE_TO_DRIVE", True))
if "DRIVE_OUTPUT_DIR" not in globals():
    DRIVE_OUTPUT_DIR = _cfg.get("DRIVE_OUTPUT_DIR", "/content/drive/MyDrive/Gemma4_Arabic_Voice")
if "AUTO_DISCONNECT_GPU" not in globals():
    AUTO_DISCONNECT_GPU = bool(_cfg.get("AUTO_DISCONNECT_GPU", True))

VOICE_NAME = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(VOICE_NAME).strip()) or "gemma_arabic_voice"
NEED_PIPER = "Piper ONNX" in TRAINING_TARGET
NEED_XTTS_EXPORT = "XTTS" in TRAINING_TARGET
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

    cells = [
        md_cell(
            """# تدريب الصوت العربي المخصص (XTTS-v2 + Piper ONNX أوفلاين للجوال)

هذا النوتبوك مخصص **لتدريب الصوت فقط** مباشرة من متصفح الجوال على **Google Colab**.
تم ترتيب الخطوات ليناسب الجوال: **ترفع ملف الصوت في البداية فوراً (الخلية 2)** قبل التثبيتات الثقيلة، مع **حفظ احتياطي واسترجاع تلقائي** في كل خلية حتى لو أُعيد اتصال الصفحة!

### ماذا ينتج لك؟
1. **بصمة صوت فورية (`gemma_voice_xtts_latents.pth`)** لاستنساخ صوتك بالعربية الفصحى واللهجة الخليجية.
2. **موديل صوت خفيف أوفلاين (`ar_SA-<اسم_الصوت>-medium.onnx` + `.onnx.json`)** عبر **Piper1-GPL** جاهز للعمل على الجوال بدون إنترنت.

### التعامل الذكي مع مدة المقطع الصوتي:
- إذا كان تسجيلك **أقل من 10 دقائق** (مثلاً 15–60 ثانية): يستخرج بصمة الصوت بـ `XTTS-v2` ويولّد بها مئات الجمل العربية والخليجية المشكّلة تلقائياً ثم يدرّب موديل `Piper ONNX`.
- إذا كان تسجيلك **10 دقائق فأكثر**: يقطّعه تلقائياً عند السكتات ويفرّغه عبر `faster-whisper` بالعربية ثم يدرّب موديل `Piper ONNX` مباشرة من صوتك الحقيقي."""
        ),
        code_cell(
            """# @title 1️⃣ إعدادات تدريب الصوت (عدّل ما يناسبك ثم شغّل الكل)
import json
from pathlib import Path

VOICE_NAME = "gemma_arabic_voice" # @param {type:"string"}
AUDIO_SOURCE = "رفع ملف الصوت من الجوال الآن" # @param ["رفع ملف الصوت من الجوال الآن", "مسار ملف صوتي في Google Drive"]
DRIVE_AUDIO_PATH = "/content/drive/MyDrive/voice_sample.mp3" # @param {type:"string"}
TRAINING_TARGET = "الاثنان معاً: بصمة XTTS الفورية + موديل Piper ONNX أوفلاين للجوال (موصى به)" # @param ["الاثنان معاً: بصمة XTTS الفورية + موديل Piper ONNX أوفلاين للجوال (موصى به)", "موديل Piper ONNX أوفلاين للجوال فقط", "بصمة XTTS-v2 الصوتية فقط"]
PIPER_EPOCHS = 25 # @param {type:"slider", min:10, max:50, step:5}
SYNTHETIC_CLIPS_COUNT = 250 # @param {type:"slider", min:150, max:350, step:25}
SAVE_TO_DRIVE = True # @param {type:"boolean"}
DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/Gemma4_Arabic_Voice" # @param {type:"string"}
AUTO_DISCONNECT_GPU = True # @param {type:"boolean"}

VOICE_NAME = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in VOICE_NAME.strip()) or "gemma_arabic_voice"
NEED_PIPER = "Piper ONNX" in TRAINING_TARGET
NEED_XTTS_EXPORT = "XTTS" in TRAINING_TARGET

Path("/content/voice_config.json").write_text(
    json.dumps(
        {
            "VOICE_NAME": VOICE_NAME,
            "AUDIO_SOURCE": AUDIO_SOURCE,
            "DRIVE_AUDIO_PATH": DRIVE_AUDIO_PATH,
            "TRAINING_TARGET": TRAINING_TARGET,
            "PIPER_EPOCHS": int(PIPER_EPOCHS),
            "SYNTHETIC_CLIPS_COUNT": int(SYNTHETIC_CLIPS_COUNT),
            "SAVE_TO_DRIVE": bool(SAVE_TO_DRIVE),
            "DRIVE_OUTPUT_DIR": DRIVE_OUTPUT_DIR,
            "AUTO_DISCONNECT_GPU": bool(AUTO_DISCONNECT_GPU),
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print(f"🎙️ اسم الصوت: {VOICE_NAME}")
print(f"🎯 الهدف: {TRAINING_TARGET}")
print(f"💾 حفظ في Google Drive: {SAVE_TO_DRIVE} -> {DRIVE_OUTPUT_DIR}")
print(f"🔌 فصل GPU تلقائياً بعد الحفظ: {AUTO_DISCONNECT_GPU}")
""",
            title="form",
        ),
        md_cell(
            """## 2️⃣ ربط Google Drive ورفع ملف الصوت فوراً (قبل تثبيت المكتبات)
تعمل هذه الخلية **فوراً في البداية** حتى ترفع ملف الصوت من جوالك وأنت أمام الشاشة قبل أن تبدأ التثبيتات الطويلة، وتحفظ منه نسخة احتياطية في **Google Drive** حتى لا تضطر لإعادة الرفع إذا انقطع الاتصال."""
        ),
        code_cell(
            """# @title ربط Google Drive ورفع ملف الصوت الآن
"""
            + self_heal_config_py
            + """import glob
import os
import shutil
from pathlib import Path

if SAVE_TO_DRIVE or AUDIO_SOURCE == "مسار ملف صوتي في Google Drive":
    from google.colab import drive
    drive.mount("/content/drive")
    if SAVE_TO_DRIVE:
        os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)
        print(f"📁 تم ربط Google Drive: {DRIVE_OUTPUT_DIR}")

drive_dir = Path(DRIVE_OUTPUT_DIR)
raw_audio_path = None

if AUDIO_SOURCE == "رفع ملف الصوت من الجوال الآن":
    # Reuse already uploaded file if present locally or on Drive backup
    existing_local = sorted(glob.glob("/content/raw_voice_input*"))
    existing_drive = sorted(glob.glob(str(drive_dir / "raw_voice_backup*"))) if (SAVE_TO_DRIVE and drive_dir.exists()) else []
    if existing_local and Path(existing_local[0]).stat().st_size > 0:
        raw_audio_path = Path(existing_local[0])
        print(f"♻️ تم العثور على ملف صوتي مرفوع مسبقاً: {raw_audio_path.name}")
    elif existing_drive and Path(existing_drive[0]).stat().st_size > 0:
        src_d = Path(existing_drive[0])
        raw_audio_path = Path(f"/content/raw_voice_input{src_d.suffix or '.mp3'}")
        shutil.copy2(str(src_d), str(raw_audio_path))
        print(f"♻️ تم استرجاع الملف الصوتي من نسخة Google Drive الاحتياطية: {src_d.name}")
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

# Persist raw_audio_path for reconnect recovery
_cfg["raw_audio_path"] = str(raw_audio_path)
_CFG_PATH.write_text(_json.dumps(_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
""",
            title="form",
        ),
        md_cell(
            """## 3️⃣ تثبيت مكتبات الصوت وتنظيف ملف الصوت تلقائياً
يثبّت `espeak-ng` و `ffmpeg` و `python3-dev` و `coqui-tts` (`idiap/coqui-ai-TTS`) و `faster-whisper`، وعند تفعيل `Piper ONNX` يبني **`OHF-Voice/piper1-gpl`**. وبعد التثبيت ينظف ملف الصوت ويحوّله تلقائياً إلى **Mono 22050 Hz WAV**."""
        ),
        code_cell(
            """# @title تثبيت مكتبات الصوت وتنظيف الملف الصوتي
"""
            + self_heal_config_py
            + """import os
import subprocess
import sys
from pathlib import Path

os.environ["COQUI_TOS_AGREED"] = "1"

if SAVE_TO_DRIVE and not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)

import glob
import importlib.util
import shutil

if shutil.which("espeak-ng") is None or shutil.which("ffmpeg") is None:
    print("📦 تثبيت حزم النظام (espeak-ng, ffmpeg, build tools, python3-dev)...")
    subprocess.check_call(["apt-get", "update", "-qq"])
    subprocess.check_call([
        "apt-get", "install", "-y", "-qq",
        "espeak-ng", "ffmpeg", "build-essential", "cmake", "ninja-build", "python3-dev"
    ])
else:
    print("⚡ حزم النظام (espeak-ng, ffmpeg) مثبّتة مسبقاً — تم التخطي.")

def _pip(args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + args)

_missing_pkgs = [
    pkg for mod, pkg in (
        ("TTS", "coqui-tts"),
        ("faster_whisper", "faster-whisper"),
        ("soundfile", "soundfile"),
        ("librosa", "librosa"),
        ("huggingface_hub", "huggingface_hub"),
        ("onnxruntime", "onnxruntime"),
    )
    if importlib.util.find_spec(mod) is None
]
if _missing_pkgs:
    print(f"📦 تثبيت المكتبات الناقصة: {_missing_pkgs} ...")
    _pip(_missing_pkgs)
else:
    print("⚡ مكتبات الصوت (coqui-tts, faster-whisper, onnxruntime) مثبّتة مسبقاً — تم التخطي.")

if NEED_PIPER:
    piper_dir = Path("/content/piper1-gpl")
    if not piper_dir.exists():
        print("📥 استنساخ مستودع OHF-Voice/piper1-gpl ...")
        subprocess.check_call([
            "git", "clone", "--depth=1",
            "https://github.com/OHF-Voice/piper1-gpl.git", str(piper_dir)
        ])
    _mono_so = glob.glob(str(piper_dir / "src/piper_tts/train/vits/monotonic_align/monotonic_align/core*.so"))
    _espeak_so = glob.glob(str(piper_dir / "src/piper_tts/espeakbridge*.so"))
    if _mono_so and _espeak_so:
        print("⚡ piper1-gpl مبني وجاهز مسبقاً — تم تخطي إعادة البناء.")
    else:
        print("🔧 تثبيت piper1-gpl[train] وبناء إضافة monotonic_align ...")
        _pip(["-e", f"{piper_dir}[train]"])
        subprocess.check_call(["bash", "build_monotonic_align.sh"], cwd=str(piper_dir))
        subprocess.check_call([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=str(piper_dir))
    piper_src = str(piper_dir / "src")
    if piper_src not in sys.path:
        sys.path.insert(0, piper_src)

import torch
from IPython.display import Audio, display
print("🚀 GPU متاح:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

"""
            + ensure_clean_helper_py
            + """
clean_wav_path, clean_duration_sec = ensure_clean_voice_wav()
clean_duration_min = round(clean_duration_sec / 60.0, 2)
print(f"✅ اكتمل تجهيز البيئة وتنظيف الصوت! المدة الصافية: {round(clean_duration_sec, 1)} ثانية ({clean_duration_min} دقيقة)")
display(Audio(str(clean_wav_path)))
""",
            title="form",
        ),
        md_cell(
            """## 4️⃣ استخراج بصمة الصوت (`XTTS-v2`) وتجربتها بالفصحى والخليجي
تُحفظ البصمة الصوتية الرقمية في ملف **`gemma_voice_xtts_latents.pth`** (حجم صغير جداً) وتُسمعك عينتين حيتين مباشرة داخل المتصفح. حتى لو اخترت `Piper ONNX فقط` وكانت مدة ملفك أقل من 10 دقائق فسيُستخرج المرجع لتوليد بيانات التدريب."""
        ),
        code_cell(
            """# @title استخراج بصمة XTTS-v2 وسماع تجربة فورية
"""
            + self_heal_config_py
            + """import os
import shutil
import subprocess
from pathlib import Path
import torch
import soundfile as sf
from IPython.display import Audio, display

os.environ["COQUI_TOS_AGREED"] = "1"
if SAVE_TO_DRIVE and not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)

if "ensure_clean_voice_wav" not in globals():
"""
            + "\n".join("    " + ln for ln in ensure_clean_helper_py.splitlines())
            + """

clean_wav_path, clean_duration_sec = ensure_clean_voice_wav()
print(f"🎧 مدة الصوت الصافية: {round(clean_duration_sec, 1)} ثانية")

xtts_model = None
gpt_cond_latent = None
speaker_embedding = None
latents_path = Path("/content/gemma_voice_xtts_latents.pth")

# Needed whenever user exports XTTS OR needs synthetic distillation (< 10 min)
NEED_XTTS_MODEL = NEED_XTTS_EXPORT or (NEED_PIPER and clean_duration_sec < 600.0)

if NEED_XTTS_MODEL:
    from TTS.api import TTS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("⏳ جاري تحميل محرك XTTS-v2 متعدد اللغات ...")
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

    print("🧬 جاري استخراج البصمة الصوتية الرقمية ...")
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
    print(f"✅ تم حفظ بصمة الصوت: {latents_path}")

    if NEED_XTTS_EXPORT:
        if SAVE_TO_DRIVE:
            shutil.copy2(str(latents_path), str(Path(DRIVE_OUTPUT_DIR) / latents_path.name))
            print(f"☁️ تم نسخ البصمة إلى Google Drive: {DRIVE_OUTPUT_DIR}/{latents_path.name}")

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
            print(f"🔊 {label}: {sentence}")
            display(Audio(str(out_preview)))
else:
    print("ℹ️ تم تخطي XTTS-v2 لأن تسجيلك طويل (>= 10 دقائق) واخترت Piper ONNX فقط.")
""",
            title="form",
        ),
        md_cell(
            """## 5️⃣ بناء بيانات تدريب الصوت الأوفلاين (`wavs/` + `metadata.csv`)
- **تسجيل قصير (< 10 دقائق):** يستخدم **331 جملة عربية فصحى وخليجية مشكّلة** مضمّنة في النوتبوك لتوليد عينات بصوتك عبر `XTTS-v2` (بتردد `22050 Hz`).
- **تسجيل طويل (>= 10 دقائق):** يقطّع صوتك الحقيقي عند لحظات الصمت ويفرّغ النص العربي تلقائياً عبر `faster-whisper` (`large-v3-turbo`).
- **استرجاع تلقائي:** حتى لو انقطع الاتصال وأُعيد تشغيل الجلسة، تستعيد هذه الخلية الملف الصوتي والبصمة الصوتية تلقائياً دون `NameError`."""
        ),
        code_cell(
            """# @title تجهيز مقاطع WAV وملف metadata.csv لتدريب Piper
import csv
import os
import shutil
import subprocess
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
import torch

os.environ["COQUI_TOS_AGREED"] = "1"
"""
            + self_heal_config_py
            + """
if SAVE_TO_DRIVE and not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)

if "ensure_clean_voice_wav" not in globals():
"""
            + "\n".join("    " + ln for ln in ensure_clean_helper_py.splitlines())
            + """

clean_wav_path, clean_duration_sec = ensure_clean_voice_wav()
print(f"🎧 مدة الصوت الصافية الجاهزة لبناء البيانات: {round(clean_duration_sec, 1)} ثانية")

"""
            + embedded_prompts_py
            + """

DATASET_DIR = Path("/content/piper_dataset")
WAVS_DIR = DATASET_DIR / "wavs"
META_CSV = DATASET_DIR / "metadata.csv"

if NEED_PIPER:
    if WAVS_DIR.exists():
        shutil.rmtree(WAVS_DIR)
    WAVS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    if clean_duration_sec < 600.0:
        # Self-heal XTTS model & conditioning latents if kernel restarted/skipped Cell 4
        if globals().get("xtts_model") is None:
            from TTS.api import TTS
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print("♻️ إعادة تحميل محرك XTTS-v2 تلقائياً ...")
            tts_api = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
            xtts_model = tts_api.synthesizer.tts_model

        if globals().get("gpt_cond_latent") is None or globals().get("speaker_embedding") is None:
            latents_candidates = [
                Path("/content/gemma_voice_xtts_latents.pth"),
                Path(DRIVE_OUTPUT_DIR) / "gemma_voice_xtts_latents.pth",
            ]
            found_latents = next((p for p in latents_candidates if p.exists()), None)
            if found_latents is not None:
                print(f"♻️ استرجاع البصمة الصوتية من: {found_latents}")
                data_lat = torch.load(str(found_latents), map_location="cpu", weights_only=False)
                gpt_cond_latent = data_lat["gpt_cond_latent"]
                speaker_embedding = data_lat["speaker_embedding"]
            else:
                print("🧬 حساب البصمة الصوتية تلقائياً من الملف المنظف ...")
                ref_cond_wav = Path("/content/ref_cond_clip.wav")
                if clean_duration_sec > 60.0:
                    subprocess.check_call([
                        "ffmpeg", "-y", "-i", str(clean_wav_path),
                        "-t", "60", "-ac", "1", "-ar", "22050", str(ref_cond_wav)
                    ])
                else:
                    shutil.copy2(str(clean_wav_path), str(ref_cond_wav))
                gpt_cond_latent, speaker_embedding = xtts_model.get_conditioning_latents(
                    audio_path=[str(ref_cond_wav)]
                )
                torch.save(
                    {
                        "voice_name": VOICE_NAME,
                        "gpt_cond_latent": gpt_cond_latent.detach().cpu(),
                        "speaker_embedding": speaker_embedding.detach().cpu(),
                    },
                    "/content/gemma_voice_xtts_latents.pth",
                )

        # Move latents to model device if needed
        _dev = next(xtts_model.parameters()).device
        gpt_cond_latent = gpt_cond_latent.to(_dev)
        speaker_embedding = speaker_embedding.to(_dev)

        target_n = min(int(SYNTHETIC_CLIPS_COUNT), len(EMBEDDED_ARABIC_PROMPTS))
        print(f"🎙️ التسجيل أقل من 10 دقائق -> جاري توليد {target_n} مقطعاً مشكّلاً بصوتك عبر XTTS-v2 ...")
        for i, txt in enumerate(EMBEDDED_ARABIC_PROMPTS[:target_n], start=1):
            try:
                out = xtts_model.inference(
                    text=txt,
                    language="ar",
                    gpt_cond_latent=gpt_cond_latent,
                    speaker_embedding=speaker_embedding,
                    temperature=0.6,
                )
                wav_24k = np.asarray(out["wav"], dtype=np.float32)
                wav_22k = librosa.resample(wav_24k, orig_sr=24000, target_sr=22050)
                if len(wav_22k) < int(0.6 * 22050) or len(wav_22k) > int(18.0 * 22050):
                    continue
                clip_name = f"utt_{i:04d}.wav"
                sf.write(str(WAVS_DIR / clip_name), wav_22k, 22050, subtype="PCM_16")
                rows.append((clip_name, txt))
                if i % 25 == 0 or i == target_n:
                    print(f"   ✓ تم توليد {i}/{target_n}")
            except Exception as exc:
                print(f"   ⚠️ تخطي الجملة {i}: {exc}")
    else:
        print("✂️ التسجيل طويل (>= 10 دقائق) -> جاري التقطيع عند السكتات والتفريغ بـ faster-whisper ...")
        from faster_whisper import WhisperModel
        audio_full, sr = librosa.load(str(clean_wav_path), sr=22050, mono=True)
        intervals = librosa.effects.split(audio_full, top_db=28, frame_length=1024, hop_length=256)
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

        whisper = WhisperModel("large-v3-turbo", device="cuda" if torch.cuda.is_available() else "cpu", compute_type="float16" if torch.cuda.is_available() else "int8")
        print(f"   تم العثور على {len(segments)} مقطعاً، جاري تفريغها بالعربية ...")
        for i, (s, e) in enumerate(segments, start=1):
            clip = audio_full[s:e]
            clip_name = f"utt_{i:04d}.wav"
            clip_path = WAVS_DIR / clip_name
            sf.write(str(clip_path), clip, 22050, subtype="PCM_16")
            segs, _ = whisper.transcribe(str(clip_path), language="ar", beam_size=5)
            text = " ".join(seg.text.strip() for seg in segs).strip()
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

    print(f"✅ اكتمل بناء مجموعة التدريب: {len(rows)} مقطعاً في {META_CSV}")
    if len(rows) < 20:
        raise RuntimeError("عدد المقاطع الصالحة قليل جداً (< 20). تأكد من وضوح الصوت ثم أعد المحاولة.")
else:
    print("ℹ️ تم تخطي بناء بيانات Piper لأنك اخترت XTTS فقط.")
""",
            title="form",
        ),
        md_cell(
            """## 6️⃣ تدريب موديل الصوت العربي الأوفلاين وتصديره إلى `.onnx` (`Piper1-GPL`)
ينزّل نقطة البداية العربية الرسمية (`ar/ar_JO/kareem/medium`) لتسريع التدريب وتحسين مخارج الحروف العربية، ثم يصدر:
- **`ar_SA-<اسم_الصوت>-medium.onnx`**
- **`ar_SA-<اسم_الصوت>-medium.onnx.json`**
وينسخهما مباشرة إلى **Google Drive** مع معاينة صوتية من ملف `.onnx` النهائي!"""
        ),
        code_cell(
            """# @title تدريب Piper VITS وتصدير ملف ONNX النهائي إلى Google Drive
"""
            + self_heal_config_py
            + """import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download
from IPython.display import Audio, display

if SAVE_TO_DRIVE and not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)

DATASET_DIR = Path("/content/piper_dataset")
WAVS_DIR = DATASET_DIR / "wavs"
META_CSV = DATASET_DIR / "metadata.csv"

if NEED_PIPER:
    if not META_CSV.exists() or not WAVS_DIR.exists():
        raise FileNotFoundError(
            "ملف بيانات التدريب /content/piper_dataset/metadata.csv غير موجود. "
            "شغّل الخلية رقم 5 أولاً لتجهيز المقاطع الصوتية ثم أعد تشغيل هذه الخلية."
        )

    piper_src = "/content/piper1-gpl/src"
    if Path(piper_src).exists() and piper_src not in sys.path:
        sys.path.insert(0, piper_src)
    sub_env = {**os.environ, "PYTHONPATH": f"{piper_src}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")}

    # Free XTTS GPU memory before launching Piper training
    if globals().get("xtts_model") is not None:
        del xtts_model
        xtts_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("📥 تنزيل نقطة البداية العربية (rhasspy/piper-checkpoints) ...")
    ckpt_base = hf_hub_download(
        repo_id="rhasspy/piper-checkpoints",
        repo_type="dataset",
        filename="ar/ar_JO/kareem/medium/epoch=5079-step=1682020.ckpt",
    )
    print(f"✓ نقطة البداية: {ckpt_base}")

    cache_dir = Path("/content/piper_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    run_root = Path("/content/piper_run")
    run_root.mkdir(parents=True, exist_ok=True)
    config_json = Path(f"/content/ar_SA-{VOICE_NAME}-medium.onnx.json")
    final_onnx = Path(f"/content/ar_SA-{VOICE_NAME}-medium.onnx")

    n_rows = sum(1 for l in META_CSV.read_text(encoding="utf-8").splitlines() if l.strip())
    piper_bs = "16" if n_rows >= 64 else ("8" if n_rows >= 24 else "4")
    print(f"📊 عدد مقاطع التدريب: {n_rows} | batch_size={piper_bs}")

    train_cmd = [
        sys.executable, "-m", "piper_tts.train", "fit",
        "--data.voice_name", VOICE_NAME,
        "--data.csv_path", str(META_CSV),
        "--data.audio_dir", str(WAVS_DIR),
        "--model.sample_rate", "22050",
        "--data.espeak_voice", "ar",
        "--data.cache_dir", str(cache_dir),
        "--data.config_path", str(config_json),
        "--data.batch_size", piper_bs,
        "--data.length_bucketing", "true",
        "--model.mos_metric", "none",
        "--model.warmstart_ckpt", str(ckpt_base),
        "--trainer.max_epochs", str(int(PIPER_EPOCHS)),
        "--trainer.default_root_dir", str(run_root),
    ]
    print("🚀 بدء تدريب Piper1-GPL ...")
    subprocess.check_call(train_cmd, env=sub_env)

    # Pick latest checkpoint (prefer last.ckpt, else most recent *.ckpt)
    ckpt_candidates = sorted(
        glob.glob(str(run_root / "lightning_logs" / "**" / "*.ckpt"), recursive=True),
        key=lambda p: (0 if p.endswith("last.ckpt") else 1, -Path(p).stat().st_mtime),
    )
    if not ckpt_candidates:
        raise FileNotFoundError("لم يُعثر على أي ملف checkpoint بعد انتهاء التدريب.")
    best_ckpt = ckpt_candidates[0]
    print(f"📦 جاري تصدير ONNX من: {best_ckpt}")

    subprocess.check_call(
        [
            sys.executable, "-m", "piper_tts.train.export_onnx",
            "--checkpoint", str(best_ckpt),
            "--output-file", str(final_onnx),
        ],
        env=sub_env,
    )
    print(f"🎉 تم تصدير الصوت الأوفلاين بنجاح: {final_onnx.name} ({round(final_onnx.stat().st_size / 1024**2, 1)} MB)")

    # Quick live synthesis test from the exported ONNX file
    test_wav = Path("/content/test_piper_onnx.wav")
    test_text = "مَرْحَبًا، أَنَا صَوْتُ جِيمَا الْعَرَبِيُّ بَعْدَ التَّدْرِيبِ الأُوفْلَايْنِ."
    try:
        from piper_tts import PiperVoice
        import wave
        voice = PiperVoice.load(str(final_onnx), config_path=str(config_json))
        with wave.open(str(test_wav), "wb") as wf:
            voice.synthesize_wav(test_text, wf)
        print(f"🔊 معاينة ملف ONNX النهائي: {test_text}")
        display(Audio(str(test_wav)))
    except Exception as exc:
        print(f"ℹ️ تم التصدير بنجاح (تعذرت المعاينة التلقائية: {exc})")

    if SAVE_TO_DRIVE:
        dest_dir = Path(DRIVE_OUTPUT_DIR)
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(final_onnx), str(dest_dir / final_onnx.name))
        shutil.copy2(str(config_json), str(dest_dir / config_json.name))
        if test_wav.exists():
            shutil.copy2(str(test_wav), str(dest_dir / test_wav.name))
        print(f"☁️ تم حفظ ملفات ONNX في Google Drive: {dest_dir}")
else:
    print("✅ اكتملت المهمة (XTTS فقط).")

if SAVE_TO_DRIVE:
    print("\\n📂 الملفات المحفوظة في Google Drive:")
    for p in sorted(Path(DRIVE_OUTPUT_DIR).iterdir()):
        size_mb = round(p.stat().st_size / 1024**2, 2) if p.is_file() else "folder"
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
