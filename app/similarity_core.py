import re
from dataclasses import dataclass
from html import escape
from typing import Iterable

import jieba
from rapidfuzz.distance import Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class MatchBlock:
    text: str
    a_start: int
    b_start: int
    length: int


def normalize_text(text: str) -> str:
    text = text or ""
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def split_units(text: str) -> list[str]:
    text = normalize_text(text)
    if not text:
        return []
    # Chinese text works better at character granularity for block matching.
    return [ch for ch in text if not ch.isspace()]


def split_sentences(text: str) -> list[tuple[str, int]]:
    norm = normalize_text(text)
    parts: list[tuple[str, int]] = []
    cursor = 0
    for match in re.finditer(r"[^。！？!?；;.\n]+[。！？!?；;.]?", norm):
        sentence = match.group(0).strip()
        if len(sentence) < 4:
            continue
        char_start = len(split_units(norm[: match.start()]))
        parts.append((sentence, char_start))
        cursor = match.end()
    if not parts and norm:
        parts.append((norm, 0))
    return parts


def sentence_mapping_blocks(a_text: str, b_text: str) -> list[MatchBlock]:
    a_sentences = split_sentences(a_text)
    b_sentences = split_sentences(b_text)
    used_b: set[int] = set()
    blocks: list[MatchBlock] = []
    for a_sentence, a_start in a_sentences:
        best_index = -1
        best_score = 0.0
        for index, (b_sentence, _b_start) in enumerate(b_sentences):
            if index in used_b:
                continue
            score = Levenshtein.normalized_similarity(a_sentence, b_sentence)
            if score > best_score:
                best_score = score
                best_index = index
        if best_index >= 0 and best_score >= 0.72:
            used_b.add(best_index)
            b_sentence, b_start = b_sentences[best_index]
            block_text = a_sentence if len(a_sentence) <= len(b_sentence) else b_sentence
            length = min(len(split_units(a_sentence)), len(split_units(b_sentence)))
            blocks.append(
                MatchBlock(
                    text=block_text,
                    a_start=a_start,
                    b_start=b_start,
                    length=length,
                )
            )
    return sorted(blocks, key=lambda block: (block.a_start, block.b_start))


def tokenize_for_tfidf(text: str) -> str:
    words = [w.strip() for w in jieba.lcut(normalize_text(text)) if w.strip()]
    return " ".join(words)


def longest_common_block(a: list[str], b: list[str]) -> tuple[int, int, int]:
    previous: dict[int, int] = {}
    best_len = best_a = best_b = 0
    for i, token_a in enumerate(a):
        current: dict[int, int] = {}
        for j, token_b in enumerate(b):
            if token_a != token_b:
                continue
            length = previous.get(j - 1, 0) + 1
            current[j] = length
            if length > best_len:
                best_len = length
                best_a = i - length + 1
                best_b = j - length + 1
        previous = current
    return best_a, best_b, best_len


def extract_maximal_common_blocks(
    a: list[str],
    b: list[str],
    min_len: int = 6,
    offset_a: int = 0,
    offset_b: int = 0,
) -> list[MatchBlock]:
    a_start, b_start, length = longest_common_block(a, b)
    if length < min_len:
        return []
    block = MatchBlock(
        text="".join(a[a_start : a_start + length]),
        a_start=offset_a + a_start,
        b_start=offset_b + b_start,
        length=length,
    )
    blocks: list[MatchBlock] = []
    blocks.extend(
        extract_maximal_common_blocks(
            a[:a_start], b[:b_start], min_len, offset_a, offset_b
        )
    )
    blocks.append(block)
    blocks.extend(
        extract_maximal_common_blocks(
            a[a_start + length :],
            b[b_start + length :],
            min_len,
            offset_a + a_start + length,
            offset_b + b_start + length,
        )
    )
    return blocks


def count_inversions(values: Iterable[int]) -> int:
    arr = list(values)
    if len(arr) < 2:
        return 0

    def sort_count(items: list[int]) -> tuple[list[int], int]:
        if len(items) <= 1:
            return items, 0
        mid = len(items) // 2
        left, left_inv = sort_count(items[:mid])
        right, right_inv = sort_count(items[mid:])
        merged: list[int] = []
        i = j = inv = 0
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                inv += len(left) - i
                j += 1
        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged, left_inv + right_inv + inv

    return sort_count(arr)[1]


def tfidf_similarity(a_text: str, b_text: str) -> float:
    prepared = [normalize_text(a_text), normalize_text(b_text)]
    if not prepared[0] or not prepared[1]:
        return 0.0
    try:
        matrix = TfidfVectorizer(analyzer="char", ngram_range=(2, 4)).fit_transform(
            prepared
        )
        return float(cosine_similarity(matrix[0], matrix[1])[0][0])
    except ValueError:
        prepared = [tokenize_for_tfidf(a_text), tokenize_for_tfidf(b_text)]
        if not prepared[0] or not prepared[1]:
            return 0.0
        matrix = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit_transform(prepared)
        return float(cosine_similarity(matrix[0], matrix[1])[0][0])


def jaccard_similarity(a_text: str, b_text: str) -> float:
    a_tokens = set(tokenize_for_tfidf(a_text).split())
    b_tokens = set(tokenize_for_tfidf(b_text).split())
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def baseline_scores(a_text: str, b_text: str) -> dict:
    a_norm = normalize_text(a_text)
    b_norm = normalize_text(b_text)
    if not a_norm or not b_norm:
        return {"编辑距离": 0.0, "TF-IDF": 0.0, "Jaccard": 0.0}
    edit_distance = Levenshtein.distance(a_norm, b_norm)
    edit_similarity = 1 - edit_distance / max(len(a_norm), len(b_norm), 1)
    return {
        "编辑距离": max(0.0, edit_similarity),
        "TF-IDF": tfidf_similarity(a_norm, b_norm),
        "Jaccard": jaccard_similarity(a_norm, b_norm),
    }


def risk_level(score: float, topology: float, content: float) -> tuple[str, str]:
    if score >= 0.82 or (content >= 0.75 and topology >= 0.35):
        return "高风险", "文本存在较高实质相似或明显块级重组迹象，建议人工复核。"
    if score >= 0.58 or content >= 0.55:
        return "中风险", "文本存在一定相似内容，需结合引用、题目和写作背景判断。"
    return "低风险", "未发现明显实质重复特征，可作为低风险样本处理。"


def analyze_similarity(a_text: str, b_text: str, min_block_len: int = 8) -> dict:
    a_norm = normalize_text(a_text)
    b_norm = normalize_text(b_text)
    a_units = split_units(a_norm)
    b_units = split_units(b_norm)
    if not a_units or not b_units:
        return {
            "content_overlap": 0.0,
            "topology_dissipation": 0.0,
            "edit_similarity": 0.0,
            "tfidf_similarity": 0.0,
            "final_score": 0.0,
            "risk": "无法判断",
            "risk_note": "请输入两段有效文本。",
            "blocks": [],
            "mapping": [],
            "report": "请输入两段有效文本。",
        }

    char_blocks = extract_maximal_common_blocks(a_units, b_units, max(3, min_block_len))
    char_blocks = sorted(char_blocks, key=lambda block: (block.a_start, block.b_start))
    sent_blocks = sentence_mapping_blocks(a_norm, b_norm)
    char_coverage = sum(block.length for block in char_blocks)
    sent_coverage = sum(block.length for block in sent_blocks)
    blocks = sent_blocks if sent_coverage >= char_coverage * 0.7 and len(sent_blocks) > 1 else char_blocks
    matched_chars = sum(block.length for block in blocks)
    matched_energy = sum(block.length**2 for block in blocks)
    # Patent-inspired local statistical entropy: square-length energy rewards
    # long continuous reused blocks and is normalized by the shorter sequence.
    max_energy = max(1, min(len(a_units), len(b_units)))
    energy_score = min(1.0, matched_energy / max_energy)
    coverage_score = min(1.0, matched_chars / max_energy)
    content_overlap = energy_score * coverage_score

    mapping = [block.b_start for block in blocks]
    inversions = count_inversions(mapping)
    max_inversions = max(1, len(mapping) * (len(mapping) - 1) // 2)
    topology_dissipation = inversions / max_inversions if len(mapping) > 1 else 0.0

    edit_distance = Levenshtein.distance(a_norm, b_norm)
    edit_similarity = 1 - edit_distance / max(len(a_norm), len(b_norm), 1)
    lexical_similarity = tfidf_similarity(a_norm, b_norm)

    # Patent-inspired damping: content energy is the carrier, topology is the
    # structure factor, and edit/lexical similarity corrects character-level noise.
    structure_boost = 0.16 * topology_dissipation if content_overlap >= 0.35 else 0.0
    final_score = (
        0.46 * content_overlap
        + 0.24 * lexical_similarity
        + 0.20 * edit_similarity
        + structure_boost
    )
    final_score = max(0.0, min(1.0, final_score))
    risk, risk_note = risk_level(final_score, topology_dissipation, content_overlap)

    report = build_report(
        content_overlap,
        topology_dissipation,
        edit_similarity,
        lexical_similarity,
        final_score,
        risk,
        risk_note,
        blocks,
    )

    return {
        "content_overlap": content_overlap,
        "topology_dissipation": topology_dissipation,
        "edit_similarity": edit_similarity,
        "tfidf_similarity": lexical_similarity,
        "final_score": final_score,
        "risk": risk,
        "risk_note": risk_note,
        "blocks": blocks,
        "mapping": mapping,
        "report": report,
    }


def build_report(
    content_overlap: float,
    topology_dissipation: float,
    edit_similarity: float,
    lexical_similarity: float,
    final_score: float,
    risk: str,
    risk_note: str,
    blocks: list[MatchBlock],
) -> str:
    lines = [
        "高校学术文本原创性审查报告",
        "",
        f"综合相似度：{final_score:.1%}",
        f"风险等级：{risk}",
        f"内容重合度：{content_overlap:.1%}",
        f"结构重组指数：{topology_dissipation:.1%}",
        f"编辑相似度：{edit_similarity:.1%}",
        f"词项相似度：{lexical_similarity:.1%}",
        f"相似文本块数量：{len(blocks)}",
        "",
        f"结论：{risk_note}",
        "",
        "技术说明：系统依托统计熵与拓扑耗散思想，提取极大公共子串作为内容重合载体，",
        "并通过文本块在两篇文本中的位置映射关系计算结构重组程度，用于识别段落换序、",
        "拼接式改写和 AI 降重后仍然存在的实质相似风险。",
    ]
    return "\n".join(lines)


def highlight_blocks(text: str, blocks: list[MatchBlock], side: str) -> str:
    norm = normalize_text(text)
    units = split_units(norm)
    if not units or not blocks:
        return f"<div class='text-view'>{escape(text or '无高亮片段')}</div>"
    intervals = []
    for block in blocks:
        start = block.a_start if side == "a" else block.b_start
        intervals.append((start, start + block.length))
    intervals.sort()
    merged = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)

    html_parts = []
    cursor = 0
    for start, end in merged:
        html_parts.append(escape("".join(units[cursor:start])))
        html_parts.append(f"<mark>{escape(''.join(units[start:end]))}</mark>")
        cursor = end
    html_parts.append(escape("".join(units[cursor:])))
    return "<div class='text-view'>" + "".join(html_parts) + "</div>"
