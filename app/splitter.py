"""中文文本切块。

优先在句号、问号、分号、换行等“强标点”处断开，其次在逗号、顿号等
“弱标点”处断开；实在没有标点时才按字符硬切。每个块不超过 chunk_size，
相邻块保留 overlap 个字符的上下文，chunk_id 从 1 开始。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# 强标点：优先作为块边界，切完通常语义完整。
_STRONG_PUNCTUATION = "。！？!?；;…\n"
# 弱标点：强标点找不到时的次选。
_WEAK_PUNCTUATION = "，、,：:"
# 标点后的右引号、右括号应跟随前一句，不要落到下一块开头。
_TRAILING_MARKS = "”’」』】）》"


@dataclass(frozen=True, slots=True)
class TextChunk:
    """一个切块；chunk_id 在单篇文档内从 1 递增。"""

    chunk_id: int
    text: str


def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[TextChunk]:
    """按中文标点切分文本。

    Args:
        text: 原始文本。
        chunk_size: 单块最大字符数。
        overlap: 相邻块重叠字符数，必须小于 chunk_size。
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须大于等于 0 且小于 chunk_size")

    normalized = _normalize(text)
    total = len(normalized)
    if total == 0:
        return []

    chunks: list[TextChunk] = []
    start = 0
    # 每块至少推进 1 个字符，避免 overlap 设置异常时死循环。
    minimum_advance = max(1, chunk_size - overlap)
    # 切口至少越过 overlap，保证下一块的起点一定向前推进，避免高重叠参数下原地打转。
    minimum_cut = max(1, chunk_size // 4, overlap + 1)

    while start < total:
        hard_end = min(start + chunk_size, total)
        if hard_end >= total:
            end = total
        else:
            end = _choose_boundary(
                normalized,
                start=start,
                hard_end=hard_end,
                minimum_cut=start + minimum_cut,
            )

        # 最后剩余部分如果完全落在上一块的重叠区，就不再产生重复块。
        if end >= total and chunks and total - start <= overlap:
            break

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(TextChunk(chunk_id=len(chunks) + 1, text=piece))

        if end >= total:
            break

        next_start = end - overlap
        if next_start <= start:
            next_start = start + minimum_advance
        start = next_start

    return chunks


def _choose_boundary(text: str, start: int, hard_end: int, minimum_cut: int) -> int:
    """在 (start, hard_end] 内挑一个尽量靠后的标点边界。"""
    if minimum_cut >= hard_end:
        return hard_end

    best = _last_punctuation_position(
        text,
        punctuation=_STRONG_PUNCTUATION,
        begin=minimum_cut,
        end=hard_end,
    )
    if best < 0:
        best = _last_punctuation_position(
            text,
            punctuation=_WEAK_PUNCTUATION,
            begin=minimum_cut,
            end=hard_end,
        )
    if best < 0:
        return hard_end

    boundary = best + 1
    # 把紧跟在句末标点后的右引号/右括号并入当前块。
    while boundary < hard_end and text[boundary] in _TRAILING_MARKS:
        boundary += 1
    return boundary


def _last_punctuation_position(text: str, punctuation: str, begin: int, end: int) -> int:
    """返回 [begin, end) 范围内最靠后的标点下标，找不到返回 -1。"""
    best = -1
    for mark in punctuation:
        position = text.rfind(mark, begin, end)
        if position > best:
            best = position
    return best


def _normalize(text: str) -> str:
    """切块前统一空白，避免一个块里出现大量无意义空行。"""
    text = text.replace("\x00", "").replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u3000]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
