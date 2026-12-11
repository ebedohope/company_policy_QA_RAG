import json
import os
import re
import time
from pathlib import Path
from typing import List

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

load_dotenv(override=True)


class Citation(BaseModel):
    doc_id: str = Field(description="Policy filename without .md, e.g. 01_annual_leave_policy")
    section: str = Field(description="Top-level section number from ## heading, e.g. '3'")
    quote: str = Field(description="Short, exact word-for-word substring copied verbatim from the policy excerpt")


class RAGResponse(BaseModel):
    answered: bool = Field(description="True if answered strictly from provided policy sections; False otherwise")
    answer: str = Field(description="Concise plain-language answer, or brief refusal if not in documents")
    citations: List[Citation] = Field(default_factory=list)


def _normalize_for_match(text: str) -> str:
    """Strip markdown emphasis/headings/bullets and collapse whitespace to mirror contract grading."""
    cleaned = re.sub(r"[*_`#>-]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _find_policy_dir() -> Path:
    candidates = [
        Path("Policies") / "policies",
        Path("policies"),
        Path("Policies"),
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            has_files = any(
                p.is_file() and not p.name.startswith(".")
                for p in candidate.iterdir()
            )
            if has_files:
                return candidate
    raise FileNotFoundError("No policy files found in Policies/policies, policies, or Policies.")


class PolicyRAGEngine:
    def __init__(self, top_k: int = 7, similarity_threshold: float = 0.22):
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.policy_dir = _find_policy_dir()
        self.full_docs: dict[str, str] = {}
        self.chunks: list[dict] = []

        self._load_policies()

        self.embed_model_name = "sentence-transformers/all-MiniLM-L6-v2"
        self.embedder = SentenceTransformer(self.embed_model_name)
        chunk_texts = [f"{c['doc_id']} — Section {c['section']} ({c['title']}): {c['content']}" for c in self.chunks]
        embeddings = self.embedder.encode(chunk_texts, normalize_embeddings=True, show_progress_bar=False)
        self.chunk_embeddings = np.asarray(embeddings, dtype=np.float32)

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing. Set it in your .env file or environment.")
        self.llm_model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.client = genai.Client(api_key=api_key)

    def _load_policies(self) -> None:
        files = sorted(
            [
                p for p in self.policy_dir.iterdir()
                if p.is_file() and not p.name.startswith(".") and p.suffix in {".md", ".txt", ""}
            ],
            key=lambda p: p.name.lower(),
        )
        if not files:
            raise RuntimeError(f"No policy files found in {self.policy_dir}")

        section_pattern = re.compile(r"^##\s+(\d+)\.\s+(.*)$", re.MULTILINE)

        for path in files:
            raw_text = path.read_text(encoding="utf-8")
            doc_id = path.stem
            self.full_docs[doc_id] = raw_text

            matches = list(section_pattern.finditer(raw_text))
            if not matches:
                self.chunks.append({
                    "doc_id": doc_id,
                    "section": "0",
                    "title": doc_id,
                    "content": raw_text.strip(),
                })
                continue

            for idx, match in enumerate(matches):
                sec_num = match.group(1).strip()
                sec_title = match.group(2).strip()
                start = match.end()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
                body = raw_text[start:end].strip()
                if body:
                    self.chunks.append({
                        "doc_id": doc_id,
                        "section": sec_num,
                        "title": sec_title,
                        "content": body,
                    })

    def _retrieve(self, question: str) -> list[tuple[float, dict]]:
        q_emb = self.embedder.encode([question], normalize_embeddings=True, show_progress_bar=False)
        q_vec = np.asarray(q_emb[0], dtype=np.float32)
        scores = self.chunk_embeddings @ q_vec

        top_indices = np.argsort(scores)[::-1][: self.top_k]
        return [(float(scores[i]), self.chunks[i]) for i in top_indices]

    def _verify_citations(self, citations: list[Citation]) -> list[Citation]:
        verified: list[Citation] = []
        seen: set[tuple[str, str, str]] = set()

        for c in citations:
            doc_text = self.full_docs.get(c.doc_id)
            if not doc_text:
                continue
            norm_doc = _normalize_for_match(doc_text)
            norm_quote = _normalize_for_match(c.quote)
            if not norm_quote or norm_quote not in norm_doc:
                continue

            key = (c.doc_id, str(c.section).strip(), norm_quote)
            if key not in seen:
                seen.add(key)
                verified.append(Citation(
                    doc_id=c.doc_id,
                    section=str(c.section).strip(),
                    quote=c.quote.strip(),
                ))
        return verified

    def _call_llm_with_retry(self, system_instruction: str, prompt: str, max_retries: int = 4) -> str:
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.llm_model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=RAGResponse,
                    ),
                )
                if not response.text:
                    raise RuntimeError("Empty response received from language model.")
                return response.text
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if ("503" in err_str or "429" in err_str or "UNAVAILABLE" in err_str) and attempt < max_retries - 1:
                    time.sleep(2 ** (attempt + 1))  # 2s, 4s, 8s backoff
                    continue
                raise
        raise RuntimeError(f"LLM failed after {max_retries} attempts: {last_err}")

    def ask(self, question: str) -> dict:
        retrieved = self._retrieve(question)
        best_score = retrieved[0][0] if retrieved else 0.0

        if best_score < self.similarity_threshold:
            return {
                "question": question,
                "answered": False,
                "answer": "The policy documents do not contain information about this.",
                "citations": [],
            }

        context_blocks = []
        for rank, (score, ch) in enumerate(retrieved, start=1):
            context_blocks.append(
                f"[Excerpt {rank} | doc_id: {ch['doc_id']} | section: {ch['section']} | heading: {ch['title']} | score: {score:.3f}]\n{ch['content']}"
            )
        context_str = "\n\n".join(context_blocks)

        system_instruction = (
            "You are a strict company policy Q&A assistant for Kestrel Nova Ltd.\n"
            "Rules:\n"
            "1. Rely ONLY on the provided policy excerpts. Never use outside knowledge or guess.\n"
            "2. If the provided excerpts do not clearly answer the question (including multi-part questions where any part is missing), set answered=false, write a brief refusal stating the policy documents do not contain this information, and return citations=[].\n"
            "3. When answered=true, every claim in your answer must be supported by at least one citation.\n"
            "4. For each citation, set doc_id to the exact doc_id shown, section to the exact section number string (e.g. '4'), and quote to a short, exact word-for-word sentence or bullet copied verbatim from a single excerpt without altering or combining words.\n"
            "5. If multiple documents or sections are needed, cite each relevant one separately and omit unrelated excerpts."
        )

        prompt = f"Policy Excerpts:\n{context_str}\n\nEmployee Question:\n{question}"
        raw_json = self._call_llm_with_retry(system_instruction, prompt)
        parsed = RAGResponse.model_validate(json.loads(raw_json))

        if not parsed.answered:
            return {
                "question": question,
                "answered": False,
                "answer": parsed.answer.strip() or "The policy documents do not contain information about this.",
                "citations": [],
            }

        valid_citations = self._verify_citations(parsed.citations)
        if not valid_citations:
            return {
                "question": question,
                "answered": False,
                "answer": "The policy documents do not contain information about this.",
                "citations": [],
            }

        return {
            "question": question,
            "answered": True,
            "answer": parsed.answer.strip(),
            "citations": [c.model_dump() for c in valid_citations],
        }