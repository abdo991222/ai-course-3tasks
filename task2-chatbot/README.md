---
title: Mr Zaka - AI Study Buddy
emoji: 🎓
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# مستر ذكاء - شات بوت مذاكرة بـ LangChain

شات بوت لمادة الذكاء الاصطناعي، مبني بـ LangChain، فيه:

1. **System prompt** قوي بيحدد شخصية البوت وقواعده
2. **Memory** - بيفتكر اللي قلته قبل كده في نفس المحادثة
3. **Streaming** - الرد بيظهر كلمة كلمة مش مرة واحدة
4. **Gradio** - الواجهة

## الملفات

| الملف | بيعمل إيه |
|---|---|
| `app.py` | كل حاجة: الـ prompt، الموديل، الذاكرة، الـ streaming، الواجهة |
| `tests/test_memory.py` | اختبار يثبت إن الذاكرة شغالة |
| `requirements.txt` | المكتبات |

## التشغيل محلياً

```bash
pip install -r requirements.txt
cp .env.example .env      # وحط HF_TOKEN
python app.py
```

## إزاي بيشتغل بالترتيب

```
سؤال المستخدم
   |
   +--> ChatPromptTemplate:  system prompt + تاريخ المحادثة + السؤال
   |
   +--> الموديل (عن طريق Hugging Face Router)
   |
   +--> StrOutputParser: يحوّل الرد نص عادي
   |
   +--> chain.stream(): يطلّع النص شوية شوية
   |
   +--> Gradio: يعرضه في الشات
```

## Secrets المطلوبة

| الاسم | القيمة |
|---|---|
| `HF_TOKEN` | توكن Hugging Face (بيشغّل الموديل) |

اختياري كـ Variables: `PROVIDER` (hf/google/groq/openai) و `MODEL`.
