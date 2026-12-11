"""
ingest.py - المرحلة الأولى في مشروع الـ RAG
=============================================
الملف ده بيعمل 4 خطوات بالترتيب:

  1) LOAD   : يقرأ ملفات الـ PDF صفحة صفحة (pypdf)
  2) CLEAN  : ينضّف النص (يشيل الهيدر المتكرر، يصلّح الكلمات المقطوعة، ...)
  3) CHUNK  : يقطّع النص لمقاطع صغيرة (RecursiveCharacterTextSplitter)
  4) EMBED  : يحوّل كل مقطع لـ vector ويحفظه في Chroma

التشغيل:  python ingest.py
الناتج:   data/clean/*.txt   (النص بعد التنضيف، عشان تقدر تشوفه بعينك)
          chunks.jsonl       (كل المقاطع اللي دخلت الـ DB)
          chroma_db/         (قاعدة البيانات الـ vector)
"""

import json
import os
import re
from collections import Counter

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# ----------------------------- الإعدادات -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # عشان يشتغل من أي مجلد

RAW_DIR = os.path.join(BASE_DIR, "data/raw")          # ملفات الـ PDF الأصلية
CLEAN_DIR = os.path.join(BASE_DIR, "data/clean")      # النص بعد التنضيف
DB_DIR = os.path.join(BASE_DIR, "chroma_db")          # مكان قاعدة البيانات
COLLECTION = "egypt_climate"  # اسم الـ collection جوه Chroma
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

CHUNK_SIZE = 900        # حجم المقطع بالحروف (مش tokens)
CHUNK_OVERLAP = 150     # تداخل بين كل مقطعين عشان ما نضيّعش جملة في النص
MIN_PAGE_CHARS = 200    # أي صفحة أقل من كده بعد التنضيف = صفحة فاضية/غلاف، تتشال


# ----------------------------- 1) LOAD -----------------------------
def load_pages(pdf_path: str) -> list[dict]:
    """يقرأ الـ PDF ويرجّع list: كل عنصر = صفحة فيها نصها ورقمها."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({"page": i, "text": text})
    return pages


# ----------------------------- 2) CLEAN -----------------------------
# أخطاء OCR شائعة في ملف الاستراتيجية (0 بدل o، حروف زيادة).
# قائمة قصيرة ومقصودة: بنصلّح اللي شفناه بعيننا في الملف، مش بنخمّن.
OCR_FIXES = {
    "lmpact": "Impact",
    "lmpacts": "Impacts",
    "lmpacts": "Impacts",
    "Generral": "General",
    "ectors": "sectors",
    "Egyption": "Egyptian",
    "improvment": "improvement",
}

UNICODE_MAP = {
    "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\xa0": " ", "\ufb01": "fi", "\ufb02": "fl",
}


def normalize_unicode(text: str) -> str:
    for bad, good in UNICODE_MAP.items():
        text = text.replace(bad, good)
    return text


def fix_ocr_words(text: str) -> str:
    """يصلّح كلمات OCR معروفة، بكلمة كاملة بس (word boundary) عشان ما يخرّبش كلام تاني."""
    for bad, good in OCR_FIXES.items():
        text = re.sub(rf"\b{bad}\b", good, text)
    return text


def find_repeated_lines(pages: list[dict]) -> set[str]:
    """
    بيدوّر على السطور اللي بتتكرر في أكتر من 25% من الصفحات
    (زي اسم الملف فوق ورقم الصفحة تحت) ويرجّعها عشان نشيلها.
    """
    counter = Counter()
    for p in pages:
        # set عشان السطر اللي متكرر مرتين في نفس الصفحة يتحسب مرة واحدة
        seen = {line.strip() for line in p["text"].splitlines() if line.strip()}
        for line in seen:
            if len(line) < 90:          # السطور الطويلة غالباً كلام حقيقي
                counter[line] += 1
    threshold = max(3, int(len(pages) * 0.25))
    return {line for line, n in counter.items() if n >= threshold}


def clean_page_text(text: str, repeated: set[str]) -> str:
    text = normalize_unicode(text)
    text = text.replace("\r", "\n")

    # كلمة مقطوعة على سطرين: "decarbon-\nization" -> "decarbonization"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # نقاط الفهرس: "Introduction .......... 7"
    text = re.sub(r"\.{4,}\s*\d*", "", text)

    kept_lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            kept_lines.append("")
            continue
        if stripped in repeated:                 # هيدر/فوتر متكرر
            continue
        if re.fullmatch(r"\d{1,3}", stripped):   # رقم صفحة لوحده
            continue
        if re.fullmatch(r"[ivxlcdm]{1,6}", stripped, re.IGNORECASE):  # ترقيم روماني
            continue
        kept_lines.append(stripped)

    text = "\n".join(kept_lines)
    text = fix_ocr_words(text)
    text = re.sub(r"[ \t]+", " ", text)          # مسافات زيادة
    text = re.sub(r"\n{3,}", "\n\n", text)       # سطور فاضية زيادة
    return text.strip()


def clean_document(name: str, pages: list[dict]) -> list[dict]:
    repeated = find_repeated_lines(pages)
    cleaned = []
    for p in pages:
        text = clean_page_text(p["text"], repeated)
        if len(text) < MIN_PAGE_CHARS:   # صفحة غلاف / صفحة صور
            continue
        cleaned.append({"page": p["page"], "text": text})
    print(f"  {name}: {len(pages)} صفحة -> {len(cleaned)} صفحة بعد التنضيف "
          f"(اتشال {len(repeated)} سطر متكرر)")
    return cleaned


# ----------------------------- 3) CHUNK -----------------------------
def split_into_chunks(docs: list[dict]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # الترتيب مهم: بيحاول يقسّم عند فقرة، لو مش لاقي عند سطر، وبعدين عند نقطة...
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for doc in docs:
        pieces = splitter.split_text(doc["text"])
        for j, piece in enumerate(pieces):
            chunks.append(Document(
                page_content=piece,
                metadata={
                    "source": doc["source"],          # اسم الملف
                    "page": doc["page"],              # رقم الصفحة (عشان المصادر)
                    "chunk_index": j,
                },
            ))
    return chunks


# ----------------------------- 4) EMBED + STORE -----------------------------
def get_embeddings():
    """نفس الـ model لازم يتستخدم وقت السؤال، عشان الأرقام تبقى في نفس المساحة."""
    # موديل متعدد اللغات: السؤال العربي بيلاقي المقطع الإنجليزي.
    # (فيه بديل gemini_embeddings.py لو الاستضافة رامها صغيرة - شوف SHARH-AR)
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vectorstore(chunks: list[Document]):
    # بنمسح الـ collection القديمة لو موجودة، عشان ما نكررش المقاطع
    embeddings = get_embeddings()
    vectorstore = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=DB_DIR,
    )
    try:
        vectorstore.delete_collection()
    except Exception:
        pass
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=DB_DIR,
    )
    return vectorstore


def main():
    os.makedirs(CLEAN_DIR, exist_ok=True)
    pdf_files = sorted(f for f in os.listdir(RAW_DIR) if f.lower().endswith(".pdf"))
    if not pdf_files:
        raise SystemExit(f"مفيش PDF في {RAW_DIR}")

    all_docs = []
    for filename in pdf_files:
        path = os.path.join(RAW_DIR, filename)
        print(f"LOAD {filename}")
        pages = load_pages(path)
        cleaned = clean_document(filename, pages)

        # نحفظ النص المنضّف عشان تقدر تقراه وتقارنه بالأصل
        out_path = os.path.join(CLEAN_DIR, filename.replace(".pdf", ".txt"))
        with open(out_path, "w", encoding="utf-8") as f:
            for p in cleaned:
                f.write(f"\n===== PAGE {p['page']} =====\n{p['text']}\n")

        for p in cleaned:
            all_docs.append({"source": filename, "page": p["page"], "text": p["text"]})

    print(f"\nCHUNK: {len(all_docs)} صفحة")
    chunks = split_into_chunks(all_docs)
    print(f"  -> {len(chunks)} مقطع (حجم {CHUNK_SIZE} حرف، تداخل {CHUNK_OVERLAP})")

    with open(os.path.join(BASE_DIR, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"page_content": c.page_content, "metadata": c.metadata},
                               ensure_ascii=False) + "\n")

    print(f"EMBED: بنعمل embedding لـ {len(chunks)} مقطع بـ {EMBED_MODEL}")
    build_vectorstore(chunks)
    print(f"تم. الـ DB في مجلد {DB_DIR}")


if __name__ == "__main__":
    main()
