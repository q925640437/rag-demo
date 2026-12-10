"""文档加载：支持 PDF、DOCX、TXT。

PDF 针对可复制文字的文档；扫描件需要先做 OCR，本模块会给出明确提示。
"""

from __future__ import annotations

import codecs
import logging
import re
from pathlib import Path

from docx import Document
from pypdf import PdfReader

LOGGER = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class DocumentLoadError(RuntimeError):
    """文档无法读取或没有可用文本。"""


def iter_supported_files(directory: Path) -> list[Path]:
    """递归列出目录下支持的文档，按路径排序，保证每次索引顺序稳定。"""
    directory = Path(directory)
    files = [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files, key=lambda item: item.as_posix().lower())


def load_file(path: str | Path) -> str:
    """读取单个文档并返回清洗后的纯文本。"""
    path = Path(path)
    if not path.is_file():
        raise DocumentLoadError(f"文件不存在：{path}")

    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            text = _load_pdf(path)
        elif suffix == ".docx":
            text = _load_docx(path)
        elif suffix == ".txt":
            text = _load_txt(path)
        else:
            raise DocumentLoadError(f"不支持的文件类型：{suffix or '无后缀'}")
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(f"读取失败：{exc}") from exc

    text = _clean_text(text)
    if not text:
        hint = "（可能是扫描版 PDF，请先 OCR）" if suffix == ".pdf" else ""
        raise DocumentLoadError(f"没有提取到可用文本{hint}")
    return text


def _load_pdf(path: Path) -> str:
    """逐页提取 PDF 文本，坏页跳过并记录日志，不影响其他页面。"""
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception as exc:
            raise DocumentLoadError("PDF 已加密，无法读取") from exc
        if not unlocked:
            raise DocumentLoadError("PDF 已加密，需要密码才能读取")

    pages: list[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:  # 单页损坏时尽量保住其余页
            LOGGER.warning("PDF 第 %s 页提取失败，已跳过：%s（%s）", page_number, path.name, exc)
            continue
        if page_text.strip():
            pages.append(page_text)
    return "\n\n".join(pages)


def _load_docx(path: Path) -> str:
    """提取 Word 段落和表格；表格按“单元格 | 单元格”的形式展开。"""
    document = Document(str(path))
    parts: list[str] = []

    for paragraph in document.paragraphs:
        value = paragraph.text.strip()
        if value:
            parts.append(value)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    return "\n".join(parts)


def _load_txt(path: Path) -> str:
    """兼容常见中文文本编码，避免 Windows 下 GBK 文件乱码。"""
    raw = path.read_bytes()
    # 只有带 BOM 时才优先按 UTF-16 解码；否则任意偶数长度的 GBK 字节
    # 也可能被 UTF-16“成功”解成乱码。没有 BOM 时先按 UTF-8/GB18030 尝试。
    has_utf16_bom = raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    encodings = ("utf-16", "utf-8-sig", "utf-8", "gb18030") if has_utf16_bom else (
        "utf-8-sig",
        "utf-8",
        "gb18030",
        "utf-16",
    )
    for encoding in encodings:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentLoadError("TXT 编码无法识别，请另存为 UTF-8")


def _clean_text(text: str) -> str:
    """统一换行、去掉零宽字符和多余空白，同时保留段落边界。"""
    text = text.replace("\x00", "").replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u3000]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
