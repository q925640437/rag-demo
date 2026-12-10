"""向量化模块：封装 sentence-transformers 的 BGE 模型。

模型是懒加载的：服务启动时不会立刻下载/占用内存，第一次建立索引或提问时才加载。
BGE 中文检索模型建议给“查询”加检索指令，文档本身不加指令。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence

from sentence_transformers import SentenceTransformer

from .config import settings

LOGGER = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """模型加载或编码失败。"""


class Embedder:
    """线程安全的嵌入器封装。"""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        batch_size: int = 32,
        query_instruction: str = "",
    ) -> None:
        self.model_name = model_name
        self.device = None if device.lower() == "auto" else device
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self._model: SentenceTransformer | None = None
        self._load_lock = threading.Lock()
        self._encode_lock = threading.Lock()

    def _ensure_model(self) -> SentenceTransformer:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is None:
                LOGGER.info("正在加载嵌入模型：%s（device=%s）", self.model_name, self.device or "auto")
                try:
                    self._model = SentenceTransformer(self.model_name, device=self.device)
                except Exception as exc:
                    raise EmbeddingError(
                        f"嵌入模型加载失败：{exc}。请检查网络、模型名称或本地缓存。"
                    ) from exc
                LOGGER.info("嵌入模型加载完成，向量维度：%s", self._model.get_sentence_embedding_dimension())
        return self._model

    def encode_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """编码文档块，返回与 texts 顺序一致的向量列表。"""
        values = [text.strip() for text in texts]
        if not values:
            return []
        if any(not value for value in values):
            raise EmbeddingError("待编码文本中存在空字符串")
        return self._encode(values)

    def encode_query(self, query: str) -> list[float]:
        """编码用户问题；按 BGE 约定给查询加检索指令。"""
        value = query.strip()
        if not value:
            raise EmbeddingError("问题不能为空")
        query_text = f"{self.query_instruction}{value}" if self.query_instruction else value
        vectors = self._encode([query_text])
        return vectors[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure_model()
        try:
            # encode 内部会按 batch_size 分批，normalize 后可用余弦距离。
            with self._encode_lock:
                matrix = model.encode(
                    texts,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )
        except Exception as exc:
            raise EmbeddingError(f"文本向量化失败：{exc}") from exc
        return [vector.tolist() for vector in matrix]


_embedder: Embedder | None = None
_embedder_lock = threading.Lock()


def get_embedder() -> Embedder:
    """进程内单例，避免重复加载模型。"""
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                _embedder = Embedder(
                    model_name=settings.embed_model,
                    device=settings.embed_device,
                    batch_size=settings.embed_batch_size,
                    query_instruction=settings.query_instruction,
                )
    return _embedder
