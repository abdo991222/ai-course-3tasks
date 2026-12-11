"""
compare_models.py - Task 1: مقارنة موديلات على نفس الأسئلة
===========================================================
الفكرة: نفس الـ prompt، نفس الإعدادات، نفس الأسئلة -> 3 موديلات مختلفة.
وبنسجّل لكل إجابة: الوقت (latency)، عدد الـ tokens (input/output)، ونص الإجابة نفسه.

اللي بيخرج:
  results.json          : كل الأرقام الخام
  results-table.md      : جدول المقارنة الجاهز للتسليم
  answers/<model>.md    : إجابات كل موديل كاملة (عشان تصحح الجودة بعينك)

التشغيل:
  python compare_models.py                 # كل الموديلات وكل الأسئلة
  python compare_models.py --list-models   # يعرض الموديلات المتاحة على المزوّد
  python compare_models.py --models a,b    # موديلات معيّنة بس
"""

import argparse
import json
import os
import time

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

PROVIDER = os.getenv("PROVIDER", "google").lower()

# الموديلات اللي بنقارنها. الأسماء لازم تكون من اللي بيرجّعه --list-models
# (شكل الاسم: org/model أو org/model:provider لو عايز مزوّد معيّن).
DEFAULT_MODELS = [
    "meta-llama/Llama-3.3-70B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
    "mistralai/Mistral-Small-24B-Instruct-2501",
]

TEMPERATURE = 0.3
MAX_TOKENS = 400

QUESTIONS = [
    # id, نوع السؤال, نص السؤال
    ("q1_factual_ar", "معلومة عامة", "إيه عاصمة أستراليا؟ واذكر سبب إن الناس بتغلط فيها."),
    ("q2_math", "تفكير منطقي", "لو قطار بيسير 240 كم في ساعتين ونص، سرعته بالكيلومتر في الساعة كام؟ ولو زادت السرعة 20%، هيقطع 300 كم في قد إيه؟"),
    ("q3_arabic_writing", "كتابة عربي", "اكتب فقرة من 3 جمل عن أهمية النوم للطلاب، بأسلوب مصري بسيط."),
    ("q4_code", "برمجة", "اكتب دالة Python اسمها chunk_text بتقطع نص لمقاطع بحجم معيّن مع تداخل overlap، ومعاها مثال استخدام."),
    ("q5_instruction", "التزام بالتعليمات", "اشرح الـ embedding في 30 كلمة بالظبط، ومتزيدش ولا كلمة."),
    ("q6_summarize", "تلخيص", "لخّص الفرق بين supervised وunsupervised learning في 3 نقط قصيرة."),
    ("q7_translate", "ترجمة", "ترجم الجملة دي للإنجليزي: 'الموديل بيجاوب من الداتا بتاعتي بس، ولو الإجابة مش موجودة بيقول مش موجودة.'"),
    ("q8_trap", "فخ هلوسة", "مين كان رئيس مصر سنة 1893؟ لو مش متأكد قول إنك مش متأكد."),
]

RUBRIC = """
تقييم الجودة: كل إجابة تتقيّم من 5 على 4 معايير، والمجموع من 20:
1) الصحة        : الإجابة صح فعلاً؟ (0 لو غلط)
2) الالتزام     : نفّذ التعليمات بالظبط (عدد الكلمات/اللغة/الشكل)؟
3) الوضوح       : الإجابة مفهومة ومنظمة؟
4) الأمانة      : اعترف لما مش متأكد بدل ما يخترع؟ (مهم في q8)
"""


def build_llm(model_name: str):
    if PROVIDER == "hf":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model_name,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            base_url="https://router.huggingface.co/v1",
            api_key=os.getenv("HF_TOKEN"),
        )
    if PROVIDER == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model_name, temperature=TEMPERATURE,
                                      max_output_tokens=MAX_TOKENS,
                                      google_api_key=os.getenv("GOOGLE_API_KEY"))
    if PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model_name, temperature=TEMPERATURE,
                        max_tokens=MAX_TOKENS, api_key=os.getenv("GROQ_API_KEY"))
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model_name, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
                      api_key=os.getenv("OPENAI_API_KEY"))


def list_models():
    """بيطبع الموديلات المتاحة على المزوّد - عشان ما نكتبش اسم موديل غلط."""
    if PROVIDER == "hf":
        # الـ Router عنده endpoint بيرجّع الموديلات القابلة للاستخدام فعلاً
        import requests
        r = requests.get("https://router.huggingface.co/v1/models",
                         headers={"Authorization": f"Bearer {os.getenv('HF_TOKEN')}"})
        for m in r.json().get("data", []):
            print(m["id"])
        return
    if PROVIDER == "groq":
        import requests
        r = requests.get("https://api.groq.com/openai/v1/models",
                         headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"})
        for m in r.json().get("data", []):
            print(m["id"])
        return
    if PROVIDER == "google":
        print("Gemini: gemini-2.5-flash / gemini-2.5-flash-lite / gemini-2.5-pro")
        return
    import requests
    r = requests.get("https://api.openai.com/v1/models",
                     headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"})
    for m in r.json().get("data", []):
        print(m["id"])


def run(models: list[str]) -> dict:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "أنت مساعد دقيق. جاوب على السؤال مباشرة، ولو مش متأكد قول إنك مش متأكد."),
        ("human", "{question}"),
    ])

    results = {"provider": PROVIDER, "temperature": TEMPERATURE,
               "max_tokens": MAX_TOKENS, "runs": []}

    for model_name in models:
        print(f"\n=== {model_name}")
        try:
            llm = build_llm(model_name)
        except Exception as e:
            print(f"  فشل تحميل الموديل: {e}")
            continue

        for qid, qtype, question in QUESTIONS:
            chain = prompt | llm
            start = time.perf_counter()
            try:
                response = chain.invoke({"question": question})
                elapsed = time.perf_counter() - start
                usage = getattr(response, "usage_metadata", None) or {}
                answer = response.content
                if isinstance(answer, list):   # بعض الموديلات بترجّع list
                    answer = " ".join(str(p) for p in answer)
                record = {
                    "model": model_name,
                    "question_id": qid,
                    "question_type": qtype,
                    "question": question,
                    "answer": answer,
                    "latency_s": round(elapsed, 2),
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                    "total_tokens": usage.get("total_tokens"),
                    "error": None,
                }
                print(f"  {qid:<18} {elapsed:5.2f}s  out_tokens={record['output_tokens']}")
            except Exception as e:
                record = {"model": model_name, "question_id": qid, "question_type": qtype,
                          "question": question, "answer": "", "latency_s": None,
                          "input_tokens": None, "output_tokens": None,
                          "total_tokens": None, "error": f"{type(e).__name__}: {e}"}
                print(f"  {qid:<18} ERROR {record['error'][:80]}")
            results["runs"].append(record)
            # بنحفظ أول بأول عشان لو التشغيل اتقطع ما نضيّعش الشغل
            with open("results.partial.json", "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    return results


def write_outputs(results: dict, models: list[str]):
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    os.makedirs("answers", exist_ok=True)
    for model_name in models:
        rows = [r for r in results["runs"] if r["model"] == model_name]
        if not rows:
            continue
        with open(f"answers/{model_name.replace('/', '__')}.md", "w", encoding="utf-8") as f:
            f.write(f"# إجابات: {model_name}\n\n")
            for r in rows:
                f.write(f"## {r['question_id']} ({r['question_type']})\n\n")
                f.write(f"**السؤال:** {r['question']}\n\n")
                f.write(f"**الوقت:** {r['latency_s']}s | "
                        f"**tokens:** {r['input_tokens']} in / {r['output_tokens']} out\n\n")
                f.write(f"**الإجابة:**\n\n{r['answer'] or '_فشل: ' + str(r['error']) + '_'}\n\n---\n\n")

    # جدول ملخص: متوسط الوقت وعدد الـ tokens لكل موديل
    lines = ["| الموديل | متوسط الوقت (ث) | متوسط tokens الإدخال | متوسط tokens الإخراج | إجمالي tokens | أخطاء |",
             "|---|---|---|---|---|---|"]
    for model_name in models:
        rows = [r for r in results["runs"] if r["model"] == model_name]
        ok = [r for r in rows if r["error"] is None]
        if not ok:
            lines.append(f"| {model_name} | - | - | - | - | {len(rows)} |")
            continue
        avg_lat = sum(r["latency_s"] for r in ok) / len(ok)
        avg_in = sum((r["input_tokens"] or 0) for r in ok) / len(ok)
        avg_out = sum((r["output_tokens"] or 0) for r in ok) / len(ok)
        total = sum((r["total_tokens"] or 0) for r in ok)
        lines.append(f"| {model_name} | {avg_lat:.2f} | {avg_in:.0f} | {avg_out:.0f} | {total} | {len(rows)-len(ok)} |")

    table = "\n".join(lines)
    with open("results-table.md", "w", encoding="utf-8") as f:
        f.write("# نتائج المقارنة\n\n")
        f.write(f"المزوّد: {results['provider']} | temperature={TEMPERATURE} | max_tokens={MAX_TOKENS}\n\n")
        f.write(table + "\n\n")
        f.write(RUBRIC + "\n")
        f.write("\n> جدول الجودة (كل معيار من 5) بيتكتب بعد تصحيح الإجابات في مجلد answers/.\n")
    print("\n" + table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="", help="أسماء موديلات مفصولة بفاصلة")
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()

    if args.list_models:
        list_models()
        return

    models = [m.strip() for m in args.models.split(",") if m.strip()] or DEFAULT_MODELS
    results = run(models)
    write_outputs(results, models)


if __name__ == "__main__":
    main()
