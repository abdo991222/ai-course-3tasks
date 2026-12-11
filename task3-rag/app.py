"""
app.py - واجهة Gradio لمشروع الـ RAG
=====================================
الملف ده صغير مقصود: كل الذكاء في rag.py، وهنا بس الواجهة.
الواجهة بتستقبل سؤال -> تنادي answer_question -> تعرض الإجابة + المصادر.
"""

import os

import gradio as gr

from rag import FALLBACK_MODEL, PRIMARY_MODEL, answer_question

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if not os.path.isdir(os.path.join(BASE_DIR, "chroma_db")):
    raise SystemExit("مفيش chroma_db - شغّل الأول: python ingest.py")


def memory_from_history(history: list[dict]) -> list[dict]:
    """
    الذاكرة: بناخد آخر 6 رسائل من المحادثة (3 أسئلة + 3 أجوبة).
    بنشيل بلوك المصادر من إجابة المساعد عشان الـ prompt ما يتزحمش.
    """
    clean = []
    for msg in history[-6:]:
        content = msg["content"]
        if msg["role"] == "assistant":
            content = content.split("\n\n---\n")[0]
        clean.append({"role": msg["role"], "content": content})
    return clean


def chat(message: str, history: list[dict]) -> str:
    result = answer_question(message, memory_from_history(history))

    if result["found"]:
        sources_md = "\n".join(
            f"- **{s['document']}** - صفحة {s['page']}\n  > {s['quote']}"
            for s in result["sources"]
        )
        body = f"{result['answer']}\n\n---\n**المصادر:**\n{sources_md}"
    else:
        body = f"{result['answer']}\n\n---\n*مفيش مصادر: الإجابة مش موجودة في المستندات.*"

    return f"{body}\n\n<sub>موديل: {result['used_model']} | أعلى تشابه: {result['top_score']:.2f}</sub>"


demo = gr.ChatInterface(
    fn=chat,
    title="مساعد استراتيجية مصر لتغير المناخ",
    description=(
        "بجاوب من مستندين بس: استراتيجية مصر لتغير المناخ 2050، وتقرير البنك الدولي "
        "عن المناخ والتنمية في مصر 2022. لو الإجابة مش موجودة فيهم، بقولك إنها مش موجودة."
    ),
    examples=[
        "إيه هدف مصر لنسبة الطاقة المتجددة في الكهرباء بحلول 2035؟",
        "إيه أهداف استراتيجية المناخ 2050؟",
        "What are the main sources of greenhouse gas emissions in Egypt?",
        "إيه عاصمة اليابان؟",
    ],
    cache_examples=False,
)

if __name__ == "__main__":
    # PORT: الاستضافة (زي Render) هي اللي بتحدده. محلياً 7860
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
