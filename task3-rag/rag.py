"""
rag.py - قلب مشروع الـ RAG
============================
الملف ده فيه كل منطق "الإجابة من الداتا بس":

  - get_vectorstore()   : يفتح Chroma اللي عملناه في ingest.py
  - retrieve()          : يجيب أقرب 4 مقاطع للسؤال + درجة التشابه
  - answer_question()   : يبني الـ prompt، ينادي الموديل (وفيه fallback)،
                          ويرجّع إجابة structured: answer + found + sources

أهم فكرتين في الملف:
  1) Gate قبل الموديل: لو أعلى درجة تشابه أقل من العتبة -> "مش موجود في الداتا"
     من غير ما نكلّف الموديل أصلاً.
  2) Check بعد الموديل: نتأكد إن الاقتباس اللي الموديل قاله موجود فعلاً
     في النص اللي إحنا بعتناه له (مش من دماغه).
"""

import os
import re

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel, Field

from ingest import COLLECTION, DB_DIR, EMBED_MODEL

# ----------------------------- الإعدادات -----------------------------
PROVIDER = os.getenv("PROVIDER", "google").lower()   # google | hf | groq | openai

# الموديل الأساسي والموديل البديل. لو الأساسي وقع (rate limit / خطأ شبكة)
# بنكمّل بالبديل بدل ما الصفحة تبوظ.
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-3.1-flash-lite")

TOP_K = 4                 # عدد المقاطع اللي بتدخل للموديل
SCORE_THRESHOLD = 0.40    # أقل درجة تشابه نقبلها (اتظبطت بتجارب على الداتا دي)
MAX_HISTORY_TURNS = 3     # كام سؤال/جواب قديم يفضل في الذاكرة


# ----------------------------- الموديلات -----------------------------
def build_llm(model_name: str, temperature: float = 0.0):
    """دالة واحدة بترجّع الموديل حسب الـ PROVIDER - تغيير سطر واحد يغيّر الشركة."""
    if PROVIDER == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
        )
    if PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model_name,
            temperature=temperature,
            api_key=os.getenv("GROQ_API_KEY"),
        )
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=os.getenv("OPENAI_API_KEY"),
    )


# ----------------------------- الشكل المنظّم للإجابة -----------------------------
class SourceItem(BaseModel):
    """مصدر واحد: من أنهي ملف، أنهي صفحة، والجملة اللي اتبنى عليها الكلام."""
    document: str = Field(description="اسم الملف اللي الإجابة جت منه")
    page: int = Field(description="رقم الصفحة في الملف")
    quote: str = Field(description="الجملة الأصلية من النص اللي الإجابة مبنية عليها، منقولة حرفياً")


class RAGAnswer(BaseModel):
    """الشكل النهائي اللي الموديل لازم يرجّعه."""
    found: bool = Field(description="True لو الإجابة موجودة فعلاً في المقاطع، False لو مش موجودة")
    answer: str = Field(description="الإجابة بالعربي في 2-5 جمل، أو رسالة إن المعلومة مش موجودة")
    sources: list[SourceItem] = Field(
        default_factory=list,
        description="المصادر اللي الإجابة اتبنت عليها. لازم تكون فاضية لو found = False",
    )


# ----------------------------- Chroma -----------------------------
_store = None


def get_vectorstore():
    """بنفتح الـ DB مرة واحدة بس ونحتفظ بيها (lazy) عشان التطبيق يبقى سريع."""
    global _store
    if _store is None:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        _store = Chroma(
            collection_name=COLLECTION,
            embedding_function=embeddings,
            persist_directory=DB_DIR,
        )
    return _store


def retrieve(question: str, k: int = TOP_K):
    """يرجّع list من (المقطع، درجة التشابه). الدرجة من 0 لـ 1، الأعلى أقرب."""
    pairs = get_vectorstore().similarity_search_with_relevance_scores(question, k=k)
    # نرتّب تنازلي ونشيل أي درجة سالبة (بيحصل مع cosine)
    return [(doc, max(0.0, float(score))) for doc, score in pairs]


# ----------------------------- الـ Prompt -----------------------------
SYSTEM_PROMPT = """أنت مساعد بيجاوب على أسئلة عن استراتيجية مصر لتغير المناخ،
وبتستخدم المقاطع اللي هتوصلك بس. ممنوع تماماً تستخدم أي معلومة من بره المقاطع.

القواعد:
1. لو الإجابة مش موجودة صراحةً في المقاطع، خلّي found = False واكتب في answer:
   "المعلومة دي مش موجودة في المستندات المتاحة." وما تحطش أي مصادر.
2. لو موجودة، جاوب بالعربي المبسّط في 2-5 جمل، واذكر الأرقام زي ما هي في النص.
3. في sources حط لكل مصدر: اسم الملف ورقم الصفحة، وquote منقولة حرفياً من المقطع.
4. ما تخترعش أرقام ولا تواريخ ولا أسماء مش مكتوبة في المقاطع.
"""

USER_TEMPLATE = """المقاطع المتاحة:
{context}

سؤال المستخدم: {question}"""


def format_context(pairs) -> str:
    lines = []
    for doc, score in pairs:
        lines.append(
            f"[مصدر: {doc.metadata['source']} | صفحة {doc.metadata['page']} | تشابه {score:.2f}]\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(lines)


# ----------------------------- التحقق من الاقتباسات -----------------------------
def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_is_in_context(quote: str, pairs) -> bool:
    """هل الاقتباس اللي الموديل كتبه موجود فعلاً في المقاطع؟ (أول 8 كلمات كفاية)"""
    words = _normalize(quote).split()[:8]
    if not words:
        return False
    needle = " ".join(words)
    haystack = _normalize(" ".join(doc.page_content for doc, _ in pairs))
    return needle in haystack


# ----------------------------- الدالة الرئيسية -----------------------------
def answer_question(question: str, history: list[dict] | None = None) -> dict:
    """
    history: آخر رسائل المحادثة [{role, content}] - دي الذاكرة.
    بترجّع dict: {found, answer, sources, used_model, top_score}
    """
    history = history or []
    pairs = retrieve(question)
    top_score = pairs[0][1] if pairs else 0.0

    # ---- Gate 1: مفيش أي حاجة قريبة من السؤال -> رفض من غير موديل ----
    if not pairs or top_score < SCORE_THRESHOLD:
        return {
            "found": False,
            "answer": "المعلومة دي مش موجودة في المستندات المتاحة.",
            "sources": [],
            "used_model": "none (similarity gate)",
            "top_score": top_score,
        }

    # ---- الذاكرة: بنحوّل آخر الأدوار لنص قصير جوه الـ prompt ----
    memory_text = ""
    for turn in history[-MAX_HISTORY_TURNS * 2:]:
        role = "المستخدم" if turn.get("role") == "user" else "المساعد"
        memory_text += f"{role}: {turn.get('content', '')}\n"

    user_message = USER_TEMPLATE.format(context=format_context(pairs), question=question)
    if memory_text:
        user_message = f"سياق المحادثة السابقة:\n{memory_text}\n\n{user_message}"

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{user_message}"),
    ])

    # ---- Fallback: جرّب الأساسي، ولو وقع جرّب البديل ----
    errors = []
    for model_name in (PRIMARY_MODEL, FALLBACK_MODEL):
        try:
            llm = build_llm(model_name)
            structured_llm = llm.with_structured_output(RAGAnswer)
            result: RAGAnswer = (prompt | structured_llm).invoke({"user_message": user_message})
            break
        except Exception as e:                     # rate limit, quota, timeout...
            errors.append(f"{model_name}: {type(e).__name__}")
            result = None
    else:
        return {
            "found": False,
            "answer": "حصل خطأ في الاتصال بالموديل. جرّب تاني بعد شوية.",
            "sources": [],
            "used_model": f"failed ({'; '.join(errors)})",
            "top_score": top_score,
        }

    used_model = model_name

    # ---- Gate 2: الموديل قال "مش موجود" ----
    if not result.found or not result.answer.strip():
        return {
            "found": False,
            "answer": result.answer or "المعلومة دي مش موجودة في المستندات المتاحة.",
            "sources": [],
            "used_model": used_model,
            "top_score": top_score,
        }

    # ---- Gate 3: نتحقق من كل اقتباس ----
    good_sources = []
    for s in result.sources:
        if quote_is_in_context(s.quote, pairs):
            good_sources.append({"document": s.document, "page": s.page, "quote": s.quote})

    if not good_sources:
        # الموديل جاوب بس مفيش اقتباس متأكد منه -> مش واثقين، نعتبره مش موجود
        return {
            "found": False,
            "answer": "المعلومة دي مش موجودة في المستندات المتاحة.",
            "sources": [],
            "used_model": used_model,
            "top_score": top_score,
        }

    return {
        "found": True,
        "answer": result.answer.strip(),
        "sources": good_sources,
        "used_model": used_model,
        "top_score": top_score,
    }
