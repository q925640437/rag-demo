"""全局配置。

所有可变项都从项目根目录的 .env 读取；没有配置时使用适合本地演示的默认值。
API_KEY 只在服务端使用，不会返回给前端。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录（rag-qa/），与启动时的工作目录无关。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

# override=False：已经存在于系统环境变量中的值优先，方便容器部署。
load_dotenv(ENV_FILE, override=False)

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def _env_str(name: str, default: str = "") -> str:
    """读取字符串配置，并去掉首尾空白。"""
    value = os.getenv(name)
    return default if value is None else value.strip()


def _env_int(name: str, default: int, minimum: int | None = None, maximum: int | None = None) -> int:
    """读取整数配置，同时做范围校验。"""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"环境变量 {name} 必须是整数，当前值为：{raw!r}") from exc
    if minimum is not None and value < minimum:
        raise RuntimeError(f"环境变量 {name} 不能小于 {minimum}，当前值为：{value}")
    if maximum is not None and value > maximum:
        raise RuntimeError(f"环境变量 {name} 不能大于 {maximum}，当前值为：{value}")
    return value


def _env_float(name: str, default: float, minimum: float | None = None, maximum: float | None = None) -> float:
    """读取浮点数配置，同时做范围校验。"""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"环境变量 {name} 必须是数字，当前值为：{raw!r}") from exc
    if minimum is not None and value < minimum:
        raise RuntimeError(f"环境变量 {name} 不能小于 {minimum}，当前值为：{value}")
    if maximum is not None and value > maximum:
        raise RuntimeError(f"环境变量 {name} 不能大于 {maximum}，当前值为：{value}")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    """运行期配置快照。"""

    llm_provider: str
    api_key: str = field(repr=False)
    base_url: str
    model: str
    embed_model: str
    embed_device: str
    embed_batch_size: int
    query_instruction: str
    top_k: int
    score_threshold: float
    chunk_size: int
    chunk_overlap: int
    chroma_dir: Path
    collection_name: str
    llm_timeout: float
    llm_max_tokens: int
    llm_temperature: float
    cors_origins: tuple[str, ...]

    @property
    def data_dir(self) -> Path:
        """文档目录；上传接口会把文件放到 data/uploads。"""
        return PROJECT_ROOT / "data"

    @property
    def frontend_dir(self) -> Path:
        """单文件前端所在目录。"""
        return PROJECT_ROOT / "frontend"

    @classmethod
    def from_env(cls) -> "Settings":
        provider = _env_str("LLM_PROVIDER", "deepseek").lower()
        if provider not in {"deepseek", "local"}:
            raise RuntimeError("LLM_PROVIDER 只能是 deepseek 或 local")

        default_base_url = DEFAULT_DEEPSEEK_BASE_URL if provider == "deepseek" else DEFAULT_LOCAL_BASE_URL
        base_url = _env_str("BASE_URL", default_base_url).rstrip("/")
        if not base_url:
            raise RuntimeError("BASE_URL 不能为空")

        # deepseek 有稳定的默认模型名；local 的模型名取决于本地服务，必须自己配置。
        default_model = "deepseek-chat" if provider == "deepseek" else ""
        model = _env_str("MODEL", default_model)
        if not model:
            raise RuntimeError("LLM_PROVIDER=local 时必须通过 MODEL 指定本地模型名称")

        chunk_size = _env_int("CHUNK_SIZE", 500, minimum=100, maximum=4000)
        chunk_overlap = _env_int("CHUNK_OVERLAP", 50, minimum=0, maximum=chunk_size - 1)
        if chunk_overlap >= chunk_size:
            raise RuntimeError("CHUNK_OVERLAP 必须小于 CHUNK_SIZE")

        chroma_value = _env_str("CHROMA_DIR", "chroma_db")
        chroma_dir = Path(chroma_value).expanduser()
        if not chroma_dir.is_absolute():
            chroma_dir = PROJECT_ROOT / chroma_dir
        chroma_dir = chroma_dir.resolve()

        origins = tuple(
            item.strip()
            for item in _env_str("CORS_ORIGINS", "*").split(",")
            if item.strip()
        ) or ("*",)

        return cls(
            llm_provider=provider,
            api_key=_env_str("API_KEY", ""),
            base_url=base_url,
            model=model,
            embed_model=_env_str("EMBED_MODEL", "BAAI/bge-small-zh-v1.5"),
            embed_device=_env_str("EMBED_DEVICE", "auto") or "auto",
            embed_batch_size=_env_int("EMBED_BATCH_SIZE", 32, minimum=1, maximum=256),
            query_instruction=_env_str("QUERY_INSTRUCTION", DEFAULT_QUERY_INSTRUCTION),
            top_k=_env_int("TOP_K", 5, minimum=1, maximum=20),
            score_threshold=_env_float("SCORE_THRESHOLD", 0.35, minimum=0.0, maximum=1.0),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chroma_dir=chroma_dir,
            collection_name=_env_str("COLLECTION_NAME", "rag_documents") or "rag_documents",
            llm_timeout=_env_float("LLM_TIMEOUT", 90.0, minimum=5.0, maximum=600.0),
            llm_max_tokens=_env_int("LLM_MAX_TOKENS", 1024, minimum=64, maximum=8192),
            llm_temperature=_env_float("LLM_TEMPERATURE", 0.1, minimum=0.0, maximum=2.0),
            cors_origins=origins,
        )


# 导入本模块时即完成校验，配置错误会直接给出明确提示。
settings = Settings.from_env()
