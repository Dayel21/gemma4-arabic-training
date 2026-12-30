# حزمة تدريب Gemma 4 E4B (Uncensored) — فصحى وخليجي + الصوت المخصص

هذه الحزمة مخصصة **للتدريب فقط**، ومصممة لتشتغل **مباشرة من متصفح جوالك (أندرويد)** عبر **Google Colab** بكرت شاشة مجاني (`T4 GPU`)، مع حفظ كل الملفات الناتجة تلقائياً في **Google Drive**.

---

## محتويات الحزمة
- `notebooks/1_Train_Gemma4_E4B_Uncensored_Arabic_Gulf.ipynb` — نوتبوك تدريب **Gemma 4 E4B (Uncensored)** على العربية الفصحى واللهجة الخليجية وتصدير `GGUF` (`Q4_K_M` للجوال أو `Q8_0`) و `LoRA` و `SafeTensors`.
- `notebooks/2_Train_Arabic_Voice_Model.ipynb` — نوتبوك تدريب **الصوت العربي المخصص** لاستخراج بصمة `XTTS-v2` وتدريب موديل صوت أوفلاين **`Piper ONNX`**.
- `data/arabic_msa_gulf_seed.jsonl` — 129 محادثة عربية متقنة (65 خليجي + 64 فصحى، بينها حوارات متعددة الأدوار وأمثلة تحويل بين الفصحى والخليجي، كلها نظيفة ومناسبة للنطق الصوتي بدون رموز تنسيق).
- `data/voice_arabic_prompts.txt` — 331 جملة عربية مشكّلة صوتياً (فصحى + خليجي) تغطي جميع الحروف العربية الـ 28.
- `scripts/build_dataset.py` — أداة مساعدة لدمج البذرة مع بيانات عربية مفتوحة وتنظيفها للنطق الصوتي.
- `scripts/generate_training_assets.py` — سكربت توليد النوتبوكين والتحقق من سلامة الكود (`AST`).

---

## 1) كيف تشغّل تدريب اللغة (`Gemma 4 E4B Uncensored`) من جوالك؟
1. افتح **[Google Colab](https://colab.research.google.com/)** في متصفح Chrome على جوالك وسجّل دخولك بحساب قوقل.
2. اضغط **Upload** وارفع ملف:
   `notebooks/1_Train_Gemma4_E4B_Uncensored_Arabic_Gulf.ipynb` *(أو افتحه مباشرة بضغطة وحدة من رابط Colab الخاص بالمستودع)*
3. من القائمة العلوية اختر:
   **Runtime ← Change runtime type ← L4 GPU** (أو **`A100 GPU`** — اشتراك **Gemini Pro / Google AI Pro** يمنحك **200 وحدة حوسبة شهرية في Colab**، أو اختر **`T4 GPU`**).
4. في **الخلية رقم 1**، اختر النسخة التي تريدها من القائمة المنسدلة `BASE_MODEL` (الافتراضية: **`huihui-ai/Huihui-gemma-4-E4B-it-abliterated`**)، أو اكتب أي مستودع Hugging Face أو مسار في Drive داخل خانة **`CUSTOM_MODEL_PATH`**.
   - الخيارات الجاهزة داخل القائمة:
     - `huihui-ai/Huihui-gemma-4-E4B-it-abliterated` *(الافتراضي — Uncensored/Abliterated)*
     - `prithivMLmods/gemma-4-E4B-it-Uncensored-MAX`
     - `llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic`
     - `InfinimindCreations/gemma-4-E4B-it-uncensored`
     - `HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive`
     - `unsloth/gemma-4-E4B-it` *(الرسمية العادية)*
     - `unsloth/gemma-4-E2B-it` *(الأخف)*
5. عدّل توازن اللهجة (`DIALECT_BALANCE`) وعدد الجولات (`NUM_EPOCHS`) وصيغة التصدير (`EXPORT_FORMAT`) ثم اضغط **Runtime ← Run all**.
6. وافق على ربط **Google Drive** عند ظهور النافذة. يحفظ النوتبوك **`gemma4_config.json`** و **`lora_adapter/`** فور انتهاء التدريب (مع استرجاع تلقائي عند التصدير لو أُعيد تشغيل الجلسة)، ويفصل ملف النموذج الأساسي عن `mmproj` قبل ضغطه إلى `Q4_K_M`، ثم يفصل كرت الشاشة تلقائياً (`AUTO_DISCONNECT_GPU = True`) للحفاظ على رصيد وحدات Gemini Pro.

> **ملاحظة مهمة:** إذا ظهر رقم `loss` في بداية التدريب بين `10` و `15` ثم بدأ ينخفض فهذا طبيعي تماماً في نماذج **Gemma 4 E4B**.

### أين تجد ملفات اللغة بعد الانتهاء؟
في مجلد **Google Drive**:
`MyDrive/Gemma4_Uncensored_Arabic/`
وستجد بداخله:
- `lora_adapter/` *(طبقة التدريب الخفيفة)*
- `gemma4-e4b-uncensored-ar-gulf-Q4_K_M.gguf` *(أو `Q8_0.gguf` / `merged_16bit/` حسب اختيارك)*

---

## 2) كيف تشغّل تدريب الصوت المخصص من جوالك؟
1. ارفع ملف **`notebooks/2_Train_Arabic_Voice_Model.ipynb`** في Google Colab (أو افتحه مباشرة بضغطة وحدة من رابط Colab) وفعّل **`L4 GPU`** أو **`T4 GPU`**.
2. في **الخلية رقم 1**، حدد اسم الصوت (`VOICE_NAME`) وطريقة رفع الملف (`رفع ملف الصوت من الجوال الآن` أو مساره في Drive) — القيمة الافتراضية لعدد جولات تدريب Piper هي **`PIPER_EPOCHS = 80`** (~3–4 دقائق مع تقدم عربي حي كل 5 جولات وبدون حفظ checkpoints ثقيلة تملأ القرص).
3. اضغط **Runtime ← Run all**، ووافق على ربط **Google Drive**.
4. **مباشرة في البداية (الخلية رقم 2)** وقبل بدء التثبيتات الطويلة، سيطلع لك زر **`Choose Files`** لاختيار ملف الصوت من جوالك (`.mp3` أو `.wav` أو `.m4a` أو `.ogg` أو `.aac`)، وسيحفظ نسخة احتياطية منه ومن الإعدادات تلقائياً في Drive.
5. بعدها سيعمل النوتبوك تلقائياً مع **استرجاع كامل من Google Drive حتى لو استبدل Colab السيرفر بالكامل**:
   - يثبّت المكتبات تلقائياً في أي خلية لو كانت ناقصة، وينظف الصوت ويوحّد مستواه (`Mono 22050 Hz`).
   - يستخرج بصمة **`XTTS-v2`** وينسخها فوراً إلى Drive ويُسمعك عينتين حيتين (فصحى وخليجي).
   - إذا كان تسجيلك **أقل من 10 دقائق**: يولّد تلقائياً حتى 331 جملة عربية مشكّلة بصوتك ويحفظها في **`piper_dataset_backup.tar`** على Google Drive.
   - إذا كان تسجيلك **10 دقائق فأكثر**: يقطّعه عند السكتات ويفرّغه عبر `faster-whisper` بالعربية (مع تشكيل تلقائي إن توفر) ويحفظ الأرشيف **`piper_dataset_backup.tar`** في Drive.
   - يدرّب موديل الصوت الأوفلاين مباشرة عبر **`OHF-Voice/piper1-gpl`** (`80` جولة افتراضياً، ~3–4 دقائق مع عرض التقدم والوقت المتبقي) انطلاقاً من نقطة البداية العربية (`ar_JO-kareem-medium`).

### أين تجد ملفات الصوت بعد الانتهاء؟
في مجلد **Google Drive**:
`MyDrive/Gemma4_Arabic_Voice/`
وستجد بداخله:
- `voice_config.json` *(نسخة الإعدادات للاسترجاع التلقائي)*
- `gemma_voice_xtts_latents.pth` *(بصمة الصوت الفورية لـ XTTS-v2)*
- `piper_dataset_backup.tar` *(نسخة احتياطية من مقاطع WAV و `metadata.csv`)*
- `ar_SA-<VOICE_NAME>-medium.onnx` *(ملف الصوت الأوفلاين للجوال)*
- `ar_SA-<VOICE_NAME>-medium.onnx.json` *(ملف الإعدادات المرافق له)*
- `test_piper_onnx.wav` *(عينة اختبار مسموعة من ملف ONNX النهائي)*

---

## 3) تشغيل `build_dataset.py` محلياً (اختياري)
لبناء ملف التدريب الممزوج خارج Colab:
```bash
python3 scripts/build_dataset.py --seed-only --output train_seed.jsonl
python3 scripts/build_dataset.py --include-open-datasets --balance gulf_heavy --output train_gulf.jsonl
```
