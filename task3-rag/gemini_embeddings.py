"""
gemini_embeddings.py - embeddings من Gemini عن طريق الـ API
============================================================
ليه مش موديل محلي؟
  موديل الـ embeddings المحلي (sentence-transformers) بيجيب معاه torch،
  والرام بتوصل 1.2 جيجا. على استضافة مجانية بـ 512 ميجا ده مستحيل.
  فالـ embedding بقى بيتعمل عند Gemini، وإحنا بنستقبل الأرقام بس.

نقطة مهمة: بنبعت النصوص في دفعات (batch) مش واحد واحد، عشان الـ free tier
مسموح له 100 طلب في الدقيقة - والدفعة الواحدة فيها لحد 50 نص.
"""

import os
import time

import requests
from langchain_core.embeddings import Embeddings

API_URL = "https://generativelanguage.googleapis.com/v1beta/{model}:batchEmbedContents"
BATCH_SIZE = 50


class GeminiEmbeddings(Embeddings):
    def __init__(self, model: str = "models/gemini-embedding-001"):
        self.model = model
        self.api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("محتاج GOOGLE_API_KEY أو GEMINI_API_KEY")

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        payload = {
            "requests": [
                {
                    "model": self.model,
                    "content": {"parts": [{"text": t}]},
                    "taskType": task_type,
                }
                for t in texts
            ]
        }
        for attempt in range(5):
            r = requests.post(API_URL.format(model=self.model), params={"key": self.api_key},
                              json=payload, timeout=120)
            if r.status_code == 200:
                return [e["values"] for e in r.json()["embeddings"]]
            # 429 = تعدّينا الحد، نستنى ونحاول تاني
            wait = 12 * (attempt + 1)
            print(f"  retry {attempt + 1}/5 بعد {wait}ث (HTTP {r.status_code})")
            time.sleep(wait)
        r.raise_for_status()

    def _embed_all(self, texts: list[str], task_type: str) -> list[list[float]]:
        out = []
        for i in range(0, len(texts), BATCH_SIZE):
            out.extend(self._embed_batch(texts[i:i + BATCH_SIZE], task_type))
            if i + BATCH_SIZE < len(texts):
                time.sleep(1)   # نحترم حد الدقيقة
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_all(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text], "RETRIEVAL_QUERY")[0]
