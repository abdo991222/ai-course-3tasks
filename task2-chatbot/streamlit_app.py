"""
streamlit_app.py - نفس الشات بوت بس بواجهة Streamlit
=====================================================
نفس المنطق اللي في app.py (الـ Gradio):
  - نفس الـ SYSTEM_PROMPT بالحرف
  - نفس فكرة الذاكرة، بس هنا Streamlit بيحتفظ بالرسائل في st.session_state
  - نفس الـ streaming، بس بـ st.write_stream

ليه نسختين؟ التاسك مطلوب بـ Gradio (الملف app.py)، ودي نسخة إضافية
عشان نقدر نرفعها على Streamlit Community Cloud مجاناً.

التشغيل:  streamlit run streamlit_app.py
"""

import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

# على Streamlit Community Cloud المفاتيح بتتحط في Secrets (مش env vars)،
# فبننسخها هنا عشان باقي الكود يقراها من os.getenv عادي.
import streamlit as _st
try:
    for _k in ("GOOGLE_API_KEY", "HF_TOKEN", "GROQ_API_KEY", "OPENAI_API_KEY", "PROVIDER", "MODEL"):
        if not os.getenv(_k) and _k in _st.secrets:
            os.environ[_k] = str(_st.secrets[_k])
except Exception:
    pass

PROVIDER = os.getenv("PROVIDER", "google").lower()
MODEL = os.getenv("MODEL", "gemini-3.5-flash-lite")
TEMPERATURE = 0.4

# نفس الـ system prompt اللي في app.py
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


def build_llm():
    if PROVIDER == "hf":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=MODEL, temperature=TEMPERATURE,
                          base_url="https://router.huggingface.co/v1",
                          api_key=os.getenv("HF_TOKEN"))
    if PROVIDER == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=MODEL, temperature=TEMPERATURE,
                                      google_api_key=os.getenv("GOOGLE_API_KEY"))
    if PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=MODEL, temperature=TEMPERATURE,
                        api_key=os.getenv("GROQ_API_KEY"))
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=MODEL, temperature=TEMPERATURE,
                      api_key=os.getenv("OPENAI_API_KEY"))


prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

# الذاكرة: Streamlit بيعيد تشغيل السكريبت مع كل تفاعل، فالرسائل لازم تتحفظ في session_state
if "messages" not in st.session_state:
    st.session_state.messages = []

st.set_page_config(page_title="مستر ذكاء", page_icon="🎓")
st.title("🎓 مستر ذكاء - مساعد مذاكرة الذكاء الاصطناعي")
st.caption("اسألني في أي حاجة في المادة، وهفتكر اللي قلته قبل كده في نفس المحادثة.")

with st.sidebar:
    st.subheader("المحادثة")
    if st.button("مسح المحادثة"):
        st.session_state.messages = []
        st.rerun()
    st.caption(f"الموديل: {MODEL}")

# نعرض الرسائل القديمة
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("اكتب سؤالك...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # نحوّل الرسائل القديمة لرسائل LangChain
    from langchain_core.messages import AIMessage, HumanMessage
    history = [
        HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
        for m in st.session_state.messages[:-1]   # كل حاجة ما عدا السؤال الجديد
    ]

    chain = prompt | build_llm() | StrOutputParser()

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(chain.stream({"history": history, "question": question}))
        except Exception as e:
            answer = f"حصل خطأ في الاتصال بالموديل: {type(e).__name__}"
            st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
