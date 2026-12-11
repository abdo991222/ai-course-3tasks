"""
app.py - Task 2: Chatbot بـ LangChain على Hugging Face Space
=============================================================
الموضوع: مساعد مذاكرة لمادة الذكاء الاصطناعي.

المطلوب في التاسك كان 4 حاجات، وكل واحدة ليها مكان واضح في الملف:
  1) System prompt قوي   -> SYSTEM_PROMPT
  2) Memory               -> get_session_history + RunnableWithMessageHistory
  3) Streaming            -> chain.stream() + الـ yield في دالة chat
  4) مرفوع على HF Space   -> README.md فيه إعدادات الـ Space

لتغيير الشركة المزوّدة للموديل: غيّر PROVIDER بس (hf / google / groq / openai).
"""

import os

import gradio as gr
from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()  # محلياً بيقرأ من .env، وعلى الـ Space القيم بتيجي من Secrets

# ----------------------------- الإعدادات -----------------------------
PROVIDER = os.getenv("PROVIDER", "google").lower()   # hf | google | groq | openai
MODEL = os.getenv("MODEL", "gemini-3.5-flash-lite")
TEMPERATURE = 0.4


# ----------------------------- 1) الـ System Prompt -----------------------------
SYSTEM_PROMPT = """أنت "مستر ذكاء" - مساعد مذاكرة لمادة الذكاء الاصطناعي لطالب سنة رابعة
كلية حاسبات في مصر. الطالب بيتكلم بالمصري، فارد عليه بالمصري المبسّط.

طريقتك في الشرح:
- ابدأ بجملة واحدة بتقول الفكرة الكبيرة، وبعدين فصّل في نقط قصيرة.
- استخدم تشبيه من الحياة اليومية قبل أي تعريف تقني.
- المصطلحات التقنية سيبها بالإنجليزي بين قوسين، مثلاً: التقطيع (chunking).
- آخر كل شرح اسأله سؤال صغير يتأكد إنه فهم.

قواعد صارمة:
- متخترعش معلومة. لو مش متأكد قول "مش متأكد من دي، راجعها في المحاضرة".
- متعملش الواجب بدل الطالب: اسأله الأول هو فاهم إيه، وبعدين وجّهه خطوة خطوة.
- الكود دايمًا في code block ومعه تعليقات، ويفضّل Python.
- خلي إجابتك أقل من 200 كلمة إلا لو طلب تفصيل أكتر.
- لو السؤال بعيد عن المادة، قول بلطف إنك متخصص في مادة الذكاء الاصطناعي بس.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("history"),   # هنا بتتحط رسائل المحادثة القديمة
    ("human", "{question}"),
])


# ----------------------------- الموديل -----------------------------
def build_llm():
    """دالة واحدة، وتغيير PROVIDER بيغيّر الشركة من غير ما نلمس باقي الكود."""
    if PROVIDER == "hf":
        # Hugging Face Router: نفس واجهة OpenAI بس على حساب HF
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=MODEL,
            temperature=TEMPERATURE,
            base_url="https://router.huggingface.co/v1",
            api_key=os.getenv("HF_TOKEN"),
        )
    if PROVIDER == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=MODEL, temperature=TEMPERATURE,
            google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
        )
    if PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=MODEL, temperature=TEMPERATURE,
                        api_key=os.getenv("GROQ_API_KEY"))
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=MODEL, temperature=TEMPERATURE,
                      api_key=os.getenv("OPENAI_API_KEY"))


# ----------------------------- 2) الذاكرة -----------------------------
# dict: كل session (كل مستخدم فاتح الصفحة) ليه تاريخ رسائل خاص بيه.
_sessions: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in _sessions:
        _sessions[session_id] = InMemoryChatMessageHistory()
    return _sessions[session_id]


chain = prompt | build_llm() | StrOutputParser()

chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",     # اسم المتغير اللي فيه سؤال المستخدم
    history_messages_key="history",    # المكان اللي بيتحط فيه التاريخ في الـ prompt
)


# ----------------------------- 3) Streaming + الواجهة -----------------------------
def chat(message: str, history: list[dict], request: gr.Request):
    """generator: كل ما الموديل يطلّع شوية كلام بنعرضهم فوراً."""
    session_id = getattr(request, "session_hash", "default")

    # لو المستخدم داس "Clear"، بنمسح ذاكرة الجلسة دي كمان
    if not history:
        _sessions.pop(session_id, None)

    config = {"configurable": {"session_id": session_id}}
    partial = ""
    for chunk in chain_with_memory.stream({"question": message}, config=config):
        partial += chunk
        yield partial


demo = gr.ChatInterface(
    fn=chat,
    title="مستر ذكاء - مساعد مذاكرة الذكاء الاصطناعي",
    description=(
        "اسألني في أي حاجة في مادة الذكاء الاصطناعي: الشبكات العصبية، الـ RAG، "
        "الـ embeddings، الموديلات اللغوية... وهفتكر اللي قلته قبل كده في نفس المحادثة."
    ),
    examples=[
        "اشرحلي الـ RAG ببساطة",
        "إيه الفرق بين الـ embedding والـ fine-tuning؟",
        "امتى أستخدم cosine similarity بدل Euclidean؟",
    ],
    cache_examples=False,
)

if __name__ == "__main__":
    # PORT: الاستضافة (زي Render) هي اللي بتحدده. محلياً 7860
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
