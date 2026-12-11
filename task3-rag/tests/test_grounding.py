"""
test_grounding.py - إثبات إن الـ RAG بيجاوب من الداتا بس
=========================================================
4 اختبارات، كل واحد بيختبر حاجة من الحمايات اللي في rag.py:

  1) سؤال مش في الداتا           -> يرفض من غير ما ينادي موديل أصلاً (Similarity gate)
  2) سؤال في الداتا + موديل وهمي -> يرجّع إجابة + مصادر متأكد منها
  3) موديل بيخترع اقتباس        -> الاقتباس مش موجود في النص -> يترفض
  4) الموديل الأساسي بيفشل      -> يتحوّل للـ fallback ويكمّل

التشغيل:  python tests/test_grounding.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.runnables import RunnableLambda

import rag

OUT_OF_SCOPE = "إيه عاصمة اليابان وكام عدد سكانها؟"
IN_SCOPE = "What are the five goals of Egypt's National Climate Change Strategy 2050?"


class StubLLM:
    """موديل وهمي بيرجّع إجابة جاهزة، عشان نختبر باقي الكود من غير API."""

    def __init__(self, answer):
        self.answer = answer

    def with_structured_output(self, schema):
        return RunnableLambda(lambda _: self.answer)


class BrokenLLM:
    """موديل بيفشل دايمًا - بيحاكي rate limit أو انقطاع الشبكة."""

    def with_structured_output(self, schema):
        def _boom(_):
            raise RuntimeError("429 rate limit")
        return RunnableLambda(_boom)


def test_gate_blocks_before_llm():
    def must_not_be_called(*args, **kwargs):
        raise AssertionError("الموديل اتنادى مع إن السؤال مش في الداتا!")

    original = rag.build_llm
    rag.build_llm = must_not_be_called
    try:
        result = rag.answer_question(OUT_OF_SCOPE)
    finally:
        rag.build_llm = original

    assert result["found"] is False, result
    assert "gate" in result["used_model"], result
    assert result["sources"] == []
    print(f"1) PASS - سؤال خارج الداتا اترفض (top_score={result['top_score']:.2f})")


def test_in_scope_with_sources():
    pairs = rag.retrieve(IN_SCOPE)
    real_quote = pairs[0][0].page_content[:120]
    stub_answer = rag.RAGAnswer(
        found=True,
        answer="الاستراتيجية فيها 5 أهداف رئيسية.",
        sources=[rag.SourceItem(document=pairs[0][0].metadata["source"],
                                page=pairs[0][0].metadata["page"],
                                quote=real_quote)],
    )
    original = rag.build_llm
    rag.build_llm = lambda name, temperature=0.0: StubLLM(stub_answer)
    try:
        result = rag.answer_question(IN_SCOPE)
    finally:
        rag.build_llm = original

    assert result["found"] is True, result
    assert len(result["sources"]) == 1
    assert result["sources"][0]["page"] == pairs[0][0].metadata["page"]
    print(f"2) PASS - إجابة بمصدر متأكد منه (صفحة {result['sources'][0]['page']})")


def test_hallucinated_quote_rejected():
    fake = rag.RAGAnswer(
        found=True,
        answer="مصر بتستهدف 90% طاقة متجددة بحلول 2030.",
        sources=[rag.SourceItem(document="x.pdf", page=1,
                                quote="مصر بتستهدف تسعين في المية طاقة متجددة")],
    )
    original = rag.build_llm
    rag.build_llm = lambda name, temperature=0.0: StubLLM(fake)
    try:
        result = rag.answer_question(IN_SCOPE)
    finally:
        rag.build_llm = original

    assert result["found"] is False, result
    assert result["sources"] == []
    print("3) PASS - اقتباس مخترع اترفض (الاقتباس مش موجود في المقاطع)")


def test_fallback_model():
    good = rag.RAGAnswer(
        found=True, answer="إجابة من الموديل البديل.",
        sources=[rag.SourceItem(document="d.pdf", page=2, quote="نص موجود")],
    )
    calls = []

    def fake_build(name, temperature=0.0):
        calls.append(name)
        return BrokenLLM() if name == rag.PRIMARY_MODEL else StubLLM(good)

    # نقتبس نص حقيقي من المقاطع عشان اختبار الاقتباس يعدّي
    pairs = rag.retrieve(IN_SCOPE)
    good.sources = [rag.SourceItem(document=pairs[0][0].metadata["source"],
                                   page=pairs[0][0].metadata["page"],
                                   quote=pairs[0][0].page_content[:100])]

    original = rag.build_llm
    rag.build_llm = fake_build
    try:
        result = rag.answer_question(IN_SCOPE)
    finally:
        rag.build_llm = original

    assert calls == [rag.PRIMARY_MODEL, rag.FALLBACK_MODEL], calls
    assert result["found"] is True, result
    assert result["used_model"] == rag.FALLBACK_MODEL
    print(f"4) PASS - الموديل الأساسي فشل، اتحوّل لـ {rag.FALLBACK_MODEL} وكمّل")


if __name__ == "__main__":
    test_gate_blocks_before_llm()
    test_in_scope_with_sources()
    test_hallucinated_quote_rejected()
    test_fallback_model()
    print("\nكل الاختبارات نجحت.")
