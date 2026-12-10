"""ChromaDB 持久化向量库。

集合统一使用余弦距离；对外返回的 score 是余弦相似度（越大越相关）。
每次 /index 都会整体替换旧索引，避免删除文档后残留旧片段。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from typing import Any

import chromadb

LOGGER = logging.getLogger(__name__)

_ADD_BATCH_SIZE = 500
_DELETE_BATCH_SIZE = 500


class StoreError(RuntimeError):
    """向量库读写失败。"""


@dataclass(frozen=True, slots=True)
class StoreChunk:
    """写入向量库的一条切片。file 是相对于索引目录的路径。"""

    file: str
    chunk_id: int
    text: str


class VectorStore:
    """ChromaDB 的轻量封装，所有操作串行化以保证线程安全。"""

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self._lock = threading.RLock()
        try:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self._create_collection()
        except Exception as exc:
            raise StoreError(f"初始化 ChromaDB 失败：{exc}") from exc
        LOGGER.info("ChromaDB 已就绪：%s（集合：%s）", self.persist_dir, self.collection_name)

    def _create_collection(self) -> Any:
        """创建/打开集合，并显式指定余弦距离。

        Chroma 1.x 使用 configuration 配置 HNSW；0.5 及更早版本只支持
        metadata={"hnsw:space": "cosine"}。这里先走新接口，遇到旧版本
        （只有 configuration 参数不存在时）再回退，兼容两种安装环境。
        """
        try:
            return self._client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=None,
                configuration={"hnsw": {"space": "cosine"}},
            )
        except TypeError as exc:
            if "configuration" not in str(exc):
                raise
            LOGGER.warning("当前 ChromaDB 版本不支持 configuration 参数，回退到旧版写法")
            return self._client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )

    def count(self) -> int:
        """当前索引中的切片数量。"""
        with self._lock:
            try:
                return int(self._collection.count())
            except Exception as exc:
                raise StoreError(f"读取索引数量失败：{exc}") from exc

    def replace(self, chunks: Sequence[StoreChunk], embeddings: Sequence[Sequence[float]]) -> None:
        """清空旧索引并写入新索引。调用前应已完成全部向量化，避免中途失败丢数据。"""
        if len(chunks) != len(embeddings):
            raise StoreError("切片数量与向量数量不一致")
        if not chunks:
            raise StoreError("没有可写入的切片")

        with self._lock:
            try:
                self._clear()
                for begin in range(0, len(chunks), _ADD_BATCH_SIZE):
                    batch = chunks[begin : begin + _ADD_BATCH_SIZE]
                    batch_vectors = embeddings[begin : begin + _ADD_BATCH_SIZE]
                    self._collection.add(
                        ids=[_chunk_key(item) for item in batch],
                        documents=[item.text for item in batch],
                        metadatas=[
                            {"file": item.file, "chunk_id": int(item.chunk_id)}
                            for item in batch
                        ],
                        embeddings=[list(vector) for vector in batch_vectors],
                    )
            except Exception as exc:
                raise StoreError(f"写入向量库失败：{exc}") from exc

    def query(self, query_embedding: Sequence[float], top_k: int) -> list[dict[str, Any]]:
        """按余弦相似度返回 top_k 个切片。"""
        with self._lock:
            try:
                total = int(self._collection.count())
                if total == 0:
                    return []
                result = self._collection.query(
                    query_embeddings=[list(query_embedding)],
                    n_results=min(max(1, top_k), total),
                    include=["documents", "metadatas", "distances"],
                )
            except Exception as exc:
                raise StoreError(f"检索向量库失败：{exc}") from exc

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for index, text in enumerate(documents):
            metadata = metadatas[index] if index < len(metadatas) else {}
            metadata = metadata or {}
            distance = float(distances[index]) if index < len(distances) else 1.0
            # 余弦距离转余弦相似度，并限制到 [0, 1] 方便前端展示。
            score = max(0.0, min(1.0, 1.0 - distance))
            hits.append(
                {
                    "file": str(metadata.get("file", "未知文件")),
                    "chunk_id": int(metadata.get("chunk_id", 0)),
                    "text": str(text or ""),
                    "score": round(score, 4),
                }
            )
        hits.sort(key=lambda item: item["score"], reverse=True)
        return hits

    def _clear(self) -> None:
        """分批删除现有 ID，保留集合本身的配置。"""
        existing = self._collection.get(include=[])
        ids = existing.get("ids") or []
        for begin in range(0, len(ids), _DELETE_BATCH_SIZE):
            self._collection.delete(ids=ids[begin : begin + _DELETE_BATCH_SIZE])
        if ids:
            LOGGER.info("已清空旧索引：%s 个切片", len(ids))


def _chunk_key(chunk: StoreChunk) -> str:
    """由文件、块号、内容生成稳定 ID；重新索引时不会产生重复记录。"""
    raw = f"{chunk.file}\x00{chunk.chunk_id}\x00{chunk.text}".encode("utf-8")
    return sha1(raw).hexdigest()
