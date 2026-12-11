"""
streamlit_app.py - نفس مشروع الـ RAG بس بواجهة Streamlit
========================================================
نفس المنطق بالحرف: كل الحمايات والـ fallback والـ structured output
موجودين في rag.py، والملف ده واجهة بس.

الفرق عن نسخة Gradio: هنا بنستخدم st.chat_input و st.session_state
للذاكرة، وبنعرض المصادر جوه expander.

التشغيل:  streamlit run streamlit_app.py
"""

import os

import streamlit as st

# على Streamlit Community Cloud المفاتيح بتتحط في Secrets (مش env vars)،
# فبننسخها هنا عشان باقي الكود يقراها من os.getenv عادي.
import streamlit as _st
try:
    for _k in ("GOOGLE_API_KEY", "HF_TOKEN", "GROQ_API_KEY", "OPENAI_API_KEY", "PROVIDER", "MODEL"):
        if not os.getenv(_k) and _k in _st.secrets:
            os.environ[_k] = str(_st.secrets[_k])
except Exception:
    pass

from rag import FALLBACK_MODEL, PRIMARY_MODEL, answer_question

st.set_page_config(page_title="مساعد استراتيجية مصر لتغير المناخ", page_icon="🌍")
st.title("🌍 مساعد استراتيجية مصر لتغير المناخ")
st.caption(
    "بجاوب من مستندين بس: استراتيجية مصر لتغير المناخ 2050، وتقرير البنك الدولي "
    "عن المناخ والتنمية في مصر 2022. لو الإجابة مش موجودة فيهم، بقولك إنها مش موجودة."
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if not os.path.isdir(os.path.join(BASE_DIR, "chroma_db")):
    st.error("مفيش chroma_db - شغّل الأول: python ingest.py")
    st.stop()

@st.cache_resource(show_spinner="بحمّل موديل الـ embeddings مرة واحدة...")
def warm_up():
    """بنفتح الـ DB بدري عشان تحميل الموديل يحصل وانت فاتح الصفحة، مش في أول سؤال."""
    from rag import get_vectorstore
    return get_vectorstore()


warm_up()

if "messages" not in st.session_state:
    st.session_state.messages = []   # [{"role","content","sources"}]

with st.sidebar:
    st.subheader("إزاي بجاوب")
    st.markdown(
        "1. بدوّر على أقرب 4 مقاطع في الـ Chroma\n"
        "2. لو أعلى تشابه أقل من العتبة، بقول مش موجودة\n"
        "3. الموديل يرجّع إجابة منظمة: الإجابة + المصادر\n"
        "4. بتأكد إن الاقتباس موجود حرفياً في النص"
    )
    st.caption(f"الأساسي: {PRIMARY_MODEL} | البديل: {FALLBACK_MODEL}")
    if st.button("مسح المحادثة"):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"المصادر ({len(msg['sources'])})"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['document']}** - صفحة {s['page']}")
                    st.caption(f"> {s['quote']}")

question = st.chat_input("اسأل عن استراتيجية المناخ...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # الذاكرة: آخر 6 رسائل (3 أدوار)
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages[-6:-1]]

    with st.chat_message("assistant"):
        with st.spinner("بدوّر في المستندات..."):
            result = answer_question(question, history)

        st.markdown(result["answer"])
        if result["found"]:
            with st.expander(f"المصادر ({len(result['sources'])})"):
                for s in result["sources"]:
                    st.markdown(f"**{s['document']}** - صفحة {s['page']}")
                    st.caption(f"> {s['quote']}")
        else:
            st.caption("مفيش مصادر: الإجابة مش موجودة في المستندات.")
        st.caption(f"موديل: {result['used_model']} | أعلى تشابه: {result['top_score']:.2f}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"] if result["found"] else [],
    })
