"""FastAPI 入口。

启动：
    uvicorn app.main:app --reload --port 8000

核心接口：
    POST /index   建立索引
    POST /chat    检索并回答
额外接口：
    POST /upload  前端上传文档（保存到 data/uploads）
    GET  /health  前端读取服务和索引状态
"""

from __future__ import annotations

import logging
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import PROJECT_ROOT, settings
from .embedder import EmbeddingError, get_embedder
from .llm import LLMClient, LLMError, MissingAPIKeyError
from .loader import SUPPORTED_EXTENSIONS, DocumentLoadError, iter_supported_files, load_file
from .splitter import split_text
from .store import StoreChunk, StoreError, VectorStore

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOGGER = logging.getLogger("rag-qa")

NO_MATCH_ANSWER = "未找到相关内容"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_UPLOAD_FILES = 20
UPLOAD_CHUNK_SIZE = 1024 * 1024

app = FastAPI(
    title="知库 RAG 文档问答",
    description="基于 FastAPI + ChromaDB + BGE 的本地文档问答服务",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = VectorStore(settings.chroma_dir, settings.collection_name)
embedder = get_embedder()
llm = LLMClient(settings)
_index_lock = threading.Lock()


class IndexRequest(BaseModel):
    dir: str = Field(default="data", min_length=1, max_length=500, description="项目内的文档目录")


class SkippedFile(BaseModel):
    file: str
    error: str


class IndexResponse(BaseModel):
    dir: str
    files: int
    chunks: int
    skipped: list[SkippedFile] = Field(default_factory=list)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, description="用户问题")


class SourceItem(BaseModel):
    file: str
    chunk_id: int
    text: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem] = Field(default_factory=list)


class UploadedItem(BaseModel):
    file: str
    size: int


class UploadResponse(BaseModel):
    saved: list[UploadedItem]
    upload_dir: str


class HealthResponse(BaseModel):
    status: str
    provider: str
    model: str
    embed_model: str
    indexed_chunks: int


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """前端用它展示当前模型和索引规模。"""
    try:
        count = store.count()
    except StoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return HealthResponse(
        status="ok",
        provider=settings.llm_provider,
        model=settings.model,
        embed_model=settings.embed_model,
        indexed_chunks=count,
    )


@app.post("/index", response_model=IndexResponse)
def build_index(payload: IndexRequest) -> IndexResponse:
    """加载目录下全部 PDF/DOCX/TXT，切块、向量化并整体替换索引。"""
    directory = _resolve_project_dir(payload.dir)
    if not directory.exists() or not directory.is_dir():
        raise HTTPException(status_code=400, detail=f"目录不存在：{payload.dir}")

    files = iter_supported_files(directory)
    if not files:
        raise HTTPException(
            status_code=400,
            detail=f"目录中没有可索引的文档（支持：{', '.join(sorted(SUPPORTED_EXTENSIONS))}）",
        )

    records: list[StoreChunk] = []
    skipped: list[SkippedFile] = []

    with _index_lock:
        for path in files:
            relative_name = _relative_name(path, directory)
            try:
                text = load_file(path)
                chunks = split_text(
                    text,
                    chunk_size=settings.chunk_size,
                    overlap=settings.chunk_overlap,
                )
                if not chunks:
                    skipped.append(SkippedFile(file=relative_name, error="切块结果为空"))
                    continue
                records.extend(
                    StoreChunk(file=relative_name, chunk_id=chunk.chunk_id, text=chunk.text)
                    for chunk in chunks
                )
                LOGGER.info("已解析 %s：%s 个切块", relative_name, len(chunks))
            except DocumentLoadError as exc:
                LOGGER.warning("跳过 %s：%s", relative_name, exc)
                skipped.append(SkippedFile(file=relative_name, error=str(exc)))
            except Exception as exc:
                LOGGER.exception("处理 %s 时发生未预期错误", relative_name)
                skipped.append(SkippedFile(file=relative_name, error=f"处理失败：{exc}"))

        if not records:
            raise HTTPException(
                status_code=400,
                detail="没有成功索引任何文件，请检查文档格式或查看服务日志",
            )

        try:
            vectors = embedder.encode_documents([item.text for item in records])
        except EmbeddingError as exc:
            LOGGER.exception("向量化失败")
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        try:
            store.replace(records, vectors)
        except StoreError as exc:
            LOGGER.exception("写入向量库失败")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    indexed_files = len(files) - len(skipped)
    LOGGER.info("索引完成：%s 个文件，%s 个切块", indexed_files, len(records))
    return IndexResponse(
        dir=_relative_name(directory, PROJECT_ROOT),
        files=indexed_files,
        chunks=len(records),
        skipped=skipped,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """检索资料，低于阈值直接拒答；否则携带出处调用大模型。"""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    try:
        if store.count() == 0:
            raise HTTPException(status_code=400, detail="索引为空，请先调用 /index 建立索引")
    except StoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        query_vector = embedder.encode_query(question)
    except EmbeddingError as exc:
        LOGGER.exception("问题向量化失败")
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        hits = store.query(query_vector, top_k=settings.top_k)
    except StoreError as exc:
        LOGGER.exception("检索失败")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    relevant = [item for item in hits if item["score"] >= settings.score_threshold]
    LOGGER.info(
        "问题：%s | 召回 %s 条，阈值内 %s 条 | 分数：%s",
        question[:50],
        len(hits),
        len(relevant),
        [item["score"] for item in hits],
    )

    if not relevant:
        return ChatResponse(answer=NO_MATCH_ANSWER, sources=[])

    sources = [SourceItem(**item) for item in relevant]
    try:
        answer = llm.chat(question, [item.model_dump() for item in sources])
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        LOGGER.exception("大模型调用失败")
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ChatResponse(answer=answer, sources=sources)


@app.post("/upload", response_model=UploadResponse)
async def upload_documents(
    files: Annotated[list[UploadFile], File(description="PDF、DOCX 或 TXT 文件")],
) -> UploadResponse:
    """把前端选择的文件保存到 data/uploads，随后由前端调用 /index。"""
    if not files:
        raise HTTPException(status_code=400, detail="没有选择文件")
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(status_code=400, detail=f"单次最多上传 {MAX_UPLOAD_FILES} 个文件")

    # 先整体校验扩展名，避免写了一半才发现不支持。
    checked: list[tuple[UploadFile, str]] = []
    for upload in files:
        filename = _safe_filename(upload.filename or "")
        if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件类型：{filename}（仅支持 PDF/DOCX/TXT）",
            )
        checked.append((upload, filename))

    upload_dir = settings.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved: list[UploadedItem] = []

    for upload, filename in checked:
        try:
            target = await _save_upload(upload, upload_dir, filename)
        except HTTPException:
            raise
        except OSError as exc:
            LOGGER.exception("保存上传文件失败：%s", filename)
            raise HTTPException(status_code=500, detail=f"保存文件失败：{exc}") from exc
        saved.append(
            UploadedItem(
                file=target.relative_to(settings.data_dir).as_posix(),
                size=target.stat().st_size,
            )
        )

    LOGGER.info("上传完成：%s 个文件", len(saved))
    return UploadResponse(saved=saved, upload_dir="data/uploads")


async def _save_upload(upload: UploadFile, upload_dir: Path, filename: str) -> Path:
    """流式写入磁盘，限制单文件大小，失败时清理临时文件。"""
    target = _unique_target(upload_dir / filename)
    temp = upload_dir / f".{target.name}.{uuid.uuid4().hex}.part"
    size = 0
    try:
        with temp.open("wb") as handle:
            while True:
                chunk = await upload.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB：{filename}",
                    )
                handle.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail=f"文件为空：{filename}")
        temp.replace(target)
        return target
    except Exception:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        await upload.close()


def _resolve_project_dir(raw: str) -> Path:
    """只允许索引项目目录内的文件夹，防止任意读取本机文件。"""
    value = raw.strip()
    if not value:
        raise HTTPException(status_code=400, detail="dir 不能为空")
    try:
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        resolved = candidate.resolve()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"dir 不是合法路径：{exc}") from exc
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="dir 必须位于项目目录内") from exc
    return resolved


def _relative_name(path: Path, base: Path) -> str:
    """返回相对路径，统一使用 /，用于展示和写入元数据。"""
    try:
        relative = path.resolve().relative_to(base.resolve())
        return relative.as_posix() or "."
    except ValueError:
        return path.name


def _safe_filename(raw: str) -> str:
    """去掉路径和 Windows 非法字符，只保留文件名。"""
    name = Path(raw.replace("\\", "/")).name.strip()
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if not name or name in {".", ".."}:
        raise HTTPException(status_code=400, detail="文件名无效")
    return name


def _unique_target(target: Path) -> Path:
    """同名文件不覆盖，自动追加 _1、_2。"""
    if not target.exists():
        return target
    stem, suffix = target.stem, target.suffix
    for index in range(1, 1000):
        candidate = target.with_name(f"{stem}_{index}{suffix}")
        if not candidate.exists():
            return candidate
    raise HTTPException(status_code=409, detail=f"同名文件过多：{target.name}")


# 静态页面挂在最后，保证 /index、/chat 等 API 路由优先匹配。
if settings.frontend_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(settings.frontend_dir), html=True), name="frontend")
else:
    LOGGER.warning("未找到前端目录：%s", settings.frontend_dir)
