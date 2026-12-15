"""Простые признаки для сравнения двух учебных программ."""

from __future__ import annotations

import ast
import io
import tokenize
from dataclasses import dataclass


SKIP = {
    tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE,
    tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER,
    tokenize.ENCODING,
}


@dataclass(frozen=True)
class TokenPart:
    value: tuple[str, str]
    line: int


def get_tokens(code: str) -> list[TokenPart]:
    """Разбирает Python-код как текст. Сам код не запускается."""
    ast.parse(code)
    result = []
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type not in SKIP:
            result.append(TokenPart((tokenize.tok_name[token.type], token.string), token.start[0]))
    return result


def template_lines(code: str, template: str) -> set[int]:
    template = template.rstrip("\n")
    if not template.strip():
        return set()
    wanted = template.splitlines()
    lines = code.splitlines()
    found = set()
    for start in range(len(lines) - len(wanted) + 1):
        if lines[start:start + len(wanted)] == wanted:
            found.update(range(start + 1, start + len(wanted) + 1))
    return found


def get_ngrams(code: str, n: int = 3, template: str = "") -> dict[tuple, tuple[int, int]]:
    if n < 1:
        raise ValueError("n должен быть больше нуля")
    tokens = get_tokens(code)
    excluded = template_lines(code, template)
    result = {}
    for start in range(len(tokens) - n + 1):
        part = tokens[start:start + n]
        if any(token.line in excluded for token in part):
            continue
        key = tuple(token.value for token in part)
        result.setdefault(key, (part[0].line, part[-1].line))
    return result


def get_ngram_counts(code: str, n: int = 3, template: str = "") -> dict[tuple, int]:
    """Считает повторения n-грамм для простого TF-IDF."""
    if n < 1:
        raise ValueError("n должен быть больше нуля")
    tokens = get_tokens(code)
    excluded = template_lines(code, template)
    counts = {}
    for start in range(len(tokens) - n + 1):
        part = tokens[start:start + n]
        if any(token.line in excluded for token in part):
            continue
        key = tuple(token.value for token in part)
        counts[key] = counts.get(key, 0) + 1
    return counts


def safe_ngrams(code: str, n: int = 3, template: str = "") -> tuple[dict, str | None]:
    """Возвращает признаки или понятную причину, почему их нельзя получить."""
    try:
        features = get_ngrams(code, n=n, template=template)
    except (SyntaxError, tokenize.TokenError, IndentationError) as error:
        return {}, "syntax_error: %s" % error
    if not features:
        return {}, "insufficient_data"
    return features, None


def safe_ngram_counts(code: str, n: int = 3, template: str = "") -> tuple[dict, str | None]:
    try:
        counts = get_ngram_counts(code, n=n, template=template)
    except (SyntaxError, tokenize.TokenError, IndentationError) as error:
        return {}, "syntax_error: %s" % error
    if not counts:
        return {}, "insufficient_data"
    return counts, None


def jaccard(left: set, right: set) -> float | None:
    union = left | right
    if not union:
        return None
    return len(left & right) / len(union)


def evidence(left_code: str, right_code: str, template: str = "", limit: int = 5, n: int = 3) -> list[dict]:
    left, left_error = safe_ngrams(left_code, n=n, template=template)
    right, right_error = safe_ngrams(right_code, n=n, template=template)
    if left_error or right_error:
        return []
    result = []
    for key in sorted(left.keys() & right.keys())[:limit]:
        result.append({"feature": key, "left_lines": left[key], "right_lines": right[key]})
    return result
