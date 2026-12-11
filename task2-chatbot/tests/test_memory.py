"""
test_memory.py - إثبات إن الذاكرة شغالة فعلاً
==============================================
الفكرة: بنحط موديل وهمي (fake) بيسجّل كل اللي بيوصله من رسائل، بدل ما ننادي موديل حقيقي.
بعدين بنسأل سؤالين في نفس الـ session، ونتأكد إن السؤال التاني وصل للموديل
ومعه السؤال الأول -> يعني الذاكرة شغالة.

التشغيل:  python tests/test_memory.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_TOKEN", "dummy-key-for-test")

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables.history import RunnableWithMessageHistory

import app  # نستخدم نفس الـ prompt ونفس دالة الذاكرة بتاعت التطبيق


class RecordingModel(BaseChatModel):
    """موديل وهمي: بيسجّل الرسائل اللي وصلته ويرد بجملة ثابتة."""

    seen: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="تمام"))])

    @property
    def _llm_type(self) -> str:
        return "recording-fake"


def main():
    fake = RecordingModel(seen=[])
    chain = app.prompt | fake | StrOutputParser()
    chain_with_memory = RunnableWithMessageHistory(
        chain,
        app.get_session_history,
        input_messages_key="question",
        history_messages_key="history",
    )
    config = {"configurable": {"session_id": "test-session-1"}}

    chain_with_memory.invoke({"question": "اسمي أحمد وبذاكر RAG"}, config=config)
    chain_with_memory.invoke({"question": "اسمي إيه؟"}, config=config)

    first_call = "\n".join(str(m.content) for m in fake.seen[0])
    second_call = "\n".join(str(m.content) for m in fake.seen[1])

    print("رسائل أول نداء:", len(fake.seen[0]))
    print("رسائل تاني نداء:", len(fake.seen[1]))

    # أول نداء: رسالتين بس (system + السؤال) - يعني مفيش تاريخ قبل كده
    assert len(fake.seen[0]) == 2, f"أول نداء المفروض رسالتين، لقينا {len(fake.seen[0])}"
    # تاني نداء: 4 رسائل (system + سؤال + رد + سؤال جديد) - يعني الذاكرة اتضافت
    assert len(fake.seen[1]) == 4, f"تاني نداء المفروض 4 رسائل، لقينا {len(fake.seen[1])}"
    assert "اسمي أحمد" in second_call, "الذاكرة مش شغالة: السؤال الأول مش موجود في النداء التاني"
    assert "تمام" in second_call, "رد الموديل الأول المفروض يبقى في التاريخ"

    # جلسة تانية لازم تبقى فاضية (كل مستخدم ليه ذاكرة لوحده)
    other = {"configurable": {"session_id": "test-session-2"}}
    chain_with_memory.invoke({"question": "سؤال جديد"}, config=other)
    assert "اسمي أحمد" not in "\n".join(str(m.content) for m in fake.seen[2]), \
        "الجلسة التانية اتسرّبت ليها ذاكرة الجلسة الأولى"

    print("\nPASS: الذاكرة شغالة، وكل session معزولة عن التانية.")


if __name__ == "__main__":
    main()
