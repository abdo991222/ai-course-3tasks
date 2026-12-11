---
title: Egypt Climate RAG
emoji: 🌍
colorFrom: green
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
---

# مساعد استراتيجية مصر لتغير المناخ (RAG)

مساعد بيجاوب **من مستندين بس**:

1. `egypt-nccs-2050.pdf` - استراتيجية مصر لتغير المناخ 2050 (ملخص صانعي القرار)
2. `wb-ccdr-egypt-2022.pdf` - تقرير البنك الدولي: المناخ والتنمية في مصر 2022

ولو السؤال إجابته مش في المستندين، بيقول: **"المعلومة دي مش موجودة في المستندات المتاحة."**

## إزاي بيشتغل

```
PDF  ->  تنظيف النص  ->  تقطيع (chunks)  ->  embeddings  ->  Chroma
                                                              |
سؤال  ->  embedding  ->  أقرب 4 مقاطع  ->  gate  ->  موديل  ->  إجابة + مصادر
```

## الملفات

| الملف | بيعمل إيه |
|---|---|
| `ingest.py` | يقرأ الـ PDF وينضّفه ويقطّعه ويعمل embeddings ويحطها في Chroma |
| `rag.py` | منطق الإجابة: الاسترجاع + الـ prompt + fallback + التحقق من المصادر |
| `app.py` | واجهة Gradio |
| `tests/test_grounding.py` | 4 اختبارات للحمايات |
| `data/raw/` | ملفات الـ PDF الأصلية |
| `data/clean/` | النص بعد التنضيف (تقدر تقراه) |
| `chroma_db/` | قاعدة البيانات الـ vector |

## التشغيل محلياً

```bash
pip install -r requirements.txt
cp .env.example .env        # وحط HF_TOKEN
python ingest.py            # مرة واحدة (أو لو غيّرت الداتا)
python app.py
```

## Secrets المطلوبة على الـ Space

| الاسم | القيمة |
|---|---|
| `HF_TOKEN` | توكن Hugging Face (بيشغّل الموديل عن طريق Router) |

اختياري: `PROVIDER` و `PRIMARY_MODEL` و `FALLBACK_MODEL` كـ Variables.
