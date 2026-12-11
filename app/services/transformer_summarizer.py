import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class ChunkingConfig:
    chunk_size: int = 900
    overlap: int = 140


class TokenChunker:
    """Token-based chunking with overlap for long documents."""

    def __init__(self, model_name: str = "sshleifer/distilbart-cnn-12-6"):
        self.model_name = model_name
        self._tokenizer = None

    def _load_tokenizer(self):
        if self._tokenizer is not None:
            return self._tokenizer if self._tokenizer is not False else None
        try:
            from transformers import AutoTokenizer

            # Try loading locally cached tokenizer first to avoid network timeout hangs
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            except Exception:
                if os.getenv("SUMMARIZER_PROVIDER") in ["bart", "t5", "local"]:
                    self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                else:
                    self._tokenizer = False
        except Exception:
            self._tokenizer = False
        return self._tokenizer if self._tokenizer is not False else None

    def tokenize(self, text: str) -> Tuple[List[int], bool]:
        tokenizer = self._load_tokenizer()
        if tokenizer is not None:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            return token_ids, True

        # Fallback tokenization (word-level token IDs are synthetic).
        words = re.findall(r"\S+", text)
        return list(range(len(words))), False

    def decode_chunk(self, text: str, token_ids: List[int], use_model_tokenizer: bool) -> str:
        tokenizer = self._load_tokenizer()
        if use_model_tokenizer and tokenizer is not None:
            return tokenizer.decode(token_ids, skip_special_tokens=True)

        words = re.findall(r"\S+", text)
        return " ".join(words[token_ids[0]: token_ids[-1] + 1]) if token_ids else ""

    def create_chunks(self, text: str, config: Optional[ChunkingConfig] = None) -> List[str]:
        cfg = config or ChunkingConfig()
        token_ids, use_model_tokenizer = self.tokenize(text)
        if not token_ids:
            return []

        chunks = []
        start = 0
        size = max(120, cfg.chunk_size)
        overlap = max(0, min(cfg.overlap, size - 1))

        while start < len(token_ids):
            end = min(start + size, len(token_ids))
            chunk_ids = token_ids[start:end]
            chunk_text = self.decode_chunk(text, chunk_ids, use_model_tokenizer).strip()
            if chunk_text:
                chunks.append(chunk_text)
            if end >= len(token_ids):
                break
            start = end - overlap

        return chunks


class TransformerSummarizerService:
    """Real summarizer service using GPT API or local BART/T5 pipeline."""

    def __init__(self):
        self.provider = os.getenv("SUMMARIZER_PROVIDER", "auto").lower()
        self.local_model_name = os.getenv("HF_LOCAL_MODEL", "sshleifer/distilbart-cnn-12-6")
        self.gpt_model_name = os.getenv("OPENAI_SUMMARY_MODEL", "gpt-4o-mini")
        self.chunker = TokenChunker(self.local_model_name)
        self._local_pipeline = None

    def _load_local_pipeline(self):
        if self._local_pipeline is not None:
            return self._local_pipeline if self._local_pipeline is not False else None
        try:
            import importlib.util
            if not (importlib.util.find_spec("torch") or importlib.util.find_spec("tensorflow")):
                self._local_pipeline = False
                return None

            from transformers import pipeline

            self._local_pipeline = pipeline("summarization", model=self.local_model_name)
        except Exception:
            self._local_pipeline = False
        return self._local_pipeline if self._local_pipeline is not False else None

    def _summarize_local(self, text: str, max_length: int, min_length: int) -> Optional[str]:
        pipe = self._load_local_pipeline()
        if pipe is None:
            return None
        try:
            out = pipe(text, max_length=max_length, min_length=min_length, do_sample=False)
            if not out:
                return None
            return out[0].get("summary_text", "").strip() or None
        except Exception:
            return None

    def _summarize_gpt(self, text: str, style: str) -> Optional[str]:
        try:
            from openai import OpenAI
        except Exception:
            return None

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None

        prompt_map = {
            "short": "Summarize this content into a concise paragraph of around 90 words.",
            "detailed": "Create a detailed summary preserving key ideas, method, and conclusions in around 220 words.",
        }
        system_prompt = "You are an expert NLP summarizer. Return clear, factual summaries only."
        user_prompt = f"{prompt_map.get(style, prompt_map['short'])}\n\nCONTENT:\n{text}"

        try:
            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=self.gpt_model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return None

    def _summarize_chunks_with_local_model(self, chunks: List[str], style: str) -> Optional[str]:
        if not chunks:
            return None

        if style == "short":
            chunk_max, chunk_min = 110, 40
            merge_max, merge_min = 120, 60
        else:
            chunk_max, chunk_min = 190, 80
            merge_max, merge_min = 260, 120

        partials = []
        for chunk in chunks:
            part = self._summarize_local(chunk, max_length=chunk_max, min_length=chunk_min)
            if part:
                partials.append(part)

        if not partials:
            return None

        merged_input = " ".join(partials)
        merged = self._summarize_local(merged_input, max_length=merge_max, min_length=merge_min)
        return merged or merged_input[:1500]

    def summarize_document(self, text: str) -> Optional[dict]:
        chunks = self.chunker.create_chunks(text)
        if not chunks:
            return None

        short_summary = None
        detailed_summary = None

        # 1) Prefer GPT API when configured.
        if self.provider in ["auto", "gpt"]:
            short_inputs = chunks[: min(3, len(chunks))]
            detailed_inputs = chunks
            short_summary = self._summarize_gpt("\n\n".join(short_inputs), "short")
            detailed_summary = self._summarize_gpt("\n\n".join(detailed_inputs), "detailed")

        # 2) Fallback to local BART/T5 pipeline.
        if (not short_summary or not detailed_summary) and self.provider in ["auto", "local", "bart", "t5", "gpt"]:
            short_summary = short_summary or self._summarize_chunks_with_local_model(chunks, "short")
            detailed_summary = detailed_summary or self._summarize_chunks_with_local_model(chunks, "detailed")

        if not short_summary and not detailed_summary:
            return None

        return {
            "short": short_summary or detailed_summary,
            "detailed": detailed_summary or short_summary,
            "chunk_count": len(chunks),
            "provider": "gpt_or_local_transformer",
        }


_service_singleton = None


def get_transformer_service() -> TransformerSummarizerService:
    global _service_singleton
    if _service_singleton is None:
        _service_singleton = TransformerSummarizerService()
    return _service_singleton
