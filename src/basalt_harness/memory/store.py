"""长期记忆核心数据结构、解耦协议、Markdown 存储与关键词检索实现。"""

import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, TypeAlias

MemoryScope: TypeAlias = Literal["user", "workspace"]
MemoryKind: TypeAlias = Literal["preference", "rule", "fact", "experience"]

VALID_MEMORY_SCOPES: frozenset[str] = frozenset({"user", "workspace"})
VALID_MEMORY_KINDS: frozenset[str] = frozenset({"preference", "rule", "fact", "experience"})

_MEMORY_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_ASCII_WORD_RE = re.compile(r"[a-z0-9_-]+")
_ASCII_ALNUM_RE = re.compile(r"[a-z0-9]")
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")

# 明显凭据与密钥检测规则（防止敏感信息写入长期记忆文件）
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-+=]{20,}", re.IGNORECASE),
    re.compile(
        r"\b(?:OPENAI_API_KEY|API_KEY|SECRET_KEY|ACCESS_TOKEN|PRIVATE_KEY)\s*=\s*['\"]?[^\s'\"]{6,}",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """单条长期记忆记录（支持双作用域、分类、标签与置顶标记）。"""

    id: str
    title: str
    kind: MemoryKind
    scope: MemoryScope
    content: str
    summary: str = ""
    tags: tuple[str, ...] = ()
    pinned: bool = False
    created_at: str = ""
    updated_at: str = ""
    path: Path | None = None


@dataclass(frozen=True, slots=True)
class MemorySearchResult:
    """记忆检索命中条目及相关性分数。"""

    record: MemoryRecord
    score: float


class MemoryStore(Protocol):
    """长期记忆存储协议：隔离持久化后端（Markdown 文件 / 数据库 / 远程服务）。"""

    def list_records(
        self,
        *,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryRecord, ...]:
        """列出满足可选作用域与类型过滤条件的记忆记录。"""
        ...

    def get(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> MemoryRecord | None:
        """按 ID 读取单条记忆；未指定 scope 时默认优先返回 workspace 作用域。"""
        ...

    def save(self, record: MemoryRecord) -> MemoryRecord:
        """新增或覆盖保存一条记忆记录，返回落盘后的完整记录。"""
        ...

    def delete(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> bool:
        """按 ID 删除记忆记录；成功删除返回 True，不存在返回 False。"""
        ...


class MemoryRetriever(Protocol):
    """记忆检索协议：为后续引入 Vector Store 或混合检索预留可插拔接口。"""

    def index(self, record: MemoryRecord) -> None:
        """将新增或更新的记忆同步写入检索索引。"""
        ...

    def remove(self, memory_id: str, *, scope: MemoryScope) -> None:
        """从检索索引中移除指定记忆。"""
        ...

    def search(
        self,
        query: str,
        records: Sequence[MemoryRecord],
        *,
        limit: int = 5,
    ) -> tuple[MemorySearchResult, ...]:
        """在候选记录集中检索与查询最相关的记忆。"""
        ...


def validate_memory_id(memory_id: str) -> str:
    """校验记忆 ID 是否合法（仅允许小写字母、数字、下划线与连字符，禁止路径穿越）。"""
    cleaned = memory_id.strip()
    if not _MEMORY_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid memory_id '{memory_id}': must match ^[a-z0-9][a-z0-9_-]{{0,63}}$."
        )
    return cleaned


def slugify_memory_id(title: str) -> str:
    """根据标题生成稳定且合法的记忆 ID（兼容纯中文及中英混合标题）。"""
    stripped = title.strip()
    if not stripped:
        raise ValueError("title must be non-empty")

    short_hash = hashlib.sha256(stripped.encode("utf-8")).hexdigest()[:8]
    lowered = stripped.lower()
    words = [w.strip("_-") for w in _ASCII_WORD_RE.findall(lowered)]
    words = [w for w in words if w]
    ascii_slug = "-".join(words)

    non_ws_chars = [ch for ch in lowered if not ch.isspace()]
    ascii_count = len(_ASCII_ALNUM_RE.findall(lowered))
    ascii_ratio = ascii_count / len(non_ws_chars) if non_ws_chars else 0.0

    if len(ascii_slug) >= 4 and ascii_ratio >= 0.4:
        return ascii_slug[:48].rstrip("-_")
    if ascii_slug:
        prefix = ascii_slug[:32].rstrip("-_")
        if prefix:
            return f"{prefix}-{short_hash}"
    return f"mem-{short_hash}"


def contains_secret(text: str) -> bool:
    """检测文本中是否包含明显的 API Key、令牌或私钥内容。"""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def derive_summary(content: str, *, max_chars: int = 140) -> str:
    """从正文中提取首条非空行作为单行摘要，超长时按上限截断。"""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    for raw_line in content.splitlines():
        cleaned = raw_line.strip().lstrip("#").strip()
        if cleaned:
            collapsed = " ".join(cleaned.split())
            if len(collapsed) <= max_chars:
                return collapsed
            if max_chars == 1:
                return "…"
            return f"{collapsed[: max_chars - 1]}…"
    return ""


def _utc_now_iso() -> str:
    """返回秒级精度的 ISO-8601 UTC 时间戳字符串。"""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _narrow_kind(raw: str) -> MemoryKind:
    """将文本窄化为合法 MemoryKind；未知值回退为 fact。"""
    cleaned = raw.strip().lower()
    if cleaned == "preference":
        return "preference"
    if cleaned == "rule":
        return "rule"
    if cleaned == "experience":
        return "experience"
    return "fact"


def _validate_scope(scope: str) -> MemoryScope:
    """校验并返回合法 MemoryScope。"""
    if scope == "user":
        return "user"
    if scope == "workspace":
        return "workspace"
    raise ValueError(f"Invalid memory scope '{scope}': expected 'user' or 'workspace'.")


def _validate_kind(kind: str) -> MemoryKind:
    """校验并返回合法 MemoryKind。"""
    if kind == "preference":
        return "preference"
    if kind == "rule":
        return "rule"
    if kind == "fact":
        return "fact"
    if kind == "experience":
        return "experience"
    raise ValueError(
        f"Invalid memory kind '{kind}': expected one of preference, rule, fact, experience."
    )


def _unquote_scalar(raw: str) -> str:
    """剥离 frontmatter 标量值的外层引号并还原 JSON 转义。"""
    value = raw.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        try:
            loaded = json.loads(value)
        except json.JSONDecodeError:
            return value[1:-1]
        return str(loaded)
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        return value[1:-1]
    return value


def _parse_tags(raw: str) -> tuple[str, ...]:
    """解析 frontmatter 中的 tags 字段（支持 JSON/方括号列表与逗号分隔）。"""
    cleaned = raw.strip()
    if not cleaned:
        return ()

    items: list[str]
    if cleaned.startswith("[") and cleaned.endswith("]"):
        try:
            loaded = json.loads(cleaned)
        except json.JSONDecodeError:
            inner = cleaned[1:-1].strip()
            items = [_unquote_scalar(part) for part in inner.split(",")] if inner else []
        else:
            items = [str(item) for item in loaded] if isinstance(loaded, list) else []
    else:
        items = [_unquote_scalar(part) for part in cleaned.split(",")]

    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        tag = item.strip()
        if not tag:
            continue
        lowered = tag.lower()
        if lowered not in seen:
            seen.add(lowered)
            normalized.append(tag)
    return tuple(normalized)


def _parse_bool(raw: str) -> bool:
    """将 frontmatter 布尔字符串宽松解析为 bool。"""
    return raw.strip().lower() in {"true", "yes", "1"}


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """解析可选的 `---` frontmatter 元数据块，返回 `(元数据字典, 正文)`。"""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, normalized

    end_index: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_index = idx
            break
    if end_index is None:
        return {}, normalized

    meta: dict[str, str] = {}
    for raw_line in lines[1:end_index]:
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        cleaned_key = key.strip().lower()
        if cleaned_key:
            meta[cleaned_key] = value.strip()

    body = "\n".join(lines[end_index + 1 :]).lstrip("\n")
    return meta, body


def _quote_frontmatter_value(value: str) -> str:
    """将单行文本安全序列化为 frontmatter 值。"""
    single_line = " ".join(value.splitlines()).strip()
    if any(ch in single_line for ch in (":", "#", '"', "'")) or single_line != value:
        return json.dumps(single_line, ensure_ascii=False)
    return single_line


def _serialize_record(record: MemoryRecord) -> str:
    """将 MemoryRecord 序列化为带 YAML 风格 frontmatter 的 Markdown 文本。"""
    tags_repr = json.dumps(list(record.tags), ensure_ascii=False)
    lines = [
        "---",
        f"id: {record.id}",
        f"title: {_quote_frontmatter_value(record.title)}",
        f"kind: {record.kind}",
        f"scope: {record.scope}",
        f"summary: {_quote_frontmatter_value(record.summary)}",
        f"tags: {tags_repr}",
        f"pinned: {'true' if record.pinned else 'false'}",
        f"created_at: {record.created_at}",
        f"updated_at: {record.updated_at}",
        "---",
        "",
        record.content.rstrip("\n"),
        "",
    ]
    return "\n".join(lines)


def _read_record_from_file(file_path: Path, *, default_scope: MemoryScope) -> MemoryRecord:
    """从单个 Markdown 文件容错读取记忆记录（兼容无 frontmatter 的手写笔记）。"""
    raw_text = file_path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(raw_text)
    content = body.strip()

    raw_id = _unquote_scalar(meta.get("id", "")) or file_path.stem
    record_id = raw_id.strip() or file_path.stem
    raw_title = _unquote_scalar(meta.get("title", ""))
    title = raw_title.strip() or derive_summary(content, max_chars=80) or file_path.stem

    kind = _narrow_kind(_unquote_scalar(meta.get("kind", "")))
    raw_scope = _unquote_scalar(meta.get("scope", "")).strip().lower()
    scope: MemoryScope = (
        "user"
        if raw_scope == "user"
        else ("workspace" if raw_scope == "workspace" else default_scope)
    )
    summary = _unquote_scalar(meta.get("summary", "")).strip() or derive_summary(content)
    tags = _parse_tags(meta.get("tags", ""))
    pinned = _parse_bool(_unquote_scalar(meta.get("pinned", "")))
    created_at = _unquote_scalar(meta.get("created_at", "")).strip()
    updated_at = _unquote_scalar(meta.get("updated_at", "")).strip()

    return MemoryRecord(
        id=record_id,
        title=title,
        kind=kind,
        scope=scope,
        content=content,
        summary=summary,
        tags=tags,
        pinned=pinned,
        created_at=created_at,
        updated_at=updated_at,
        path=file_path.expanduser().resolve(),
    )


class MarkdownMemoryStore:
    """以 Markdown 文件（YAML frontmatter + 正文）为真相源的双作用域记忆存储。"""

    def __init__(
        self,
        *,
        user_dir: Path | None = None,
        workspace_dir: Path | None = None,
        reject_secrets: bool = True,
    ) -> None:
        self._dirs: dict[MemoryScope, Path | None] = {
            "user": Path(user_dir).expanduser().resolve() if user_dir is not None else None,
            "workspace": (
                Path(workspace_dir).expanduser().resolve() if workspace_dir is not None else None
            ),
        }
        self._reject_secrets = reject_secrets
        # 按文件绝对路径缓存 ((st_mtime_ns, st_size), MemoryRecord)，避免重复读盘与解析
        self._file_cache: dict[Path, tuple[tuple[int, int], MemoryRecord]] = {}

    @property
    def user_dir(self) -> Path | None:
        """返回全局 user 记忆目录路径（未配置时为 None）。"""
        return self._dirs["user"]

    @property
    def workspace_dir(self) -> Path | None:
        """返回项目 workspace 记忆目录路径（未配置时为 None）。"""
        return self._dirs["workspace"]

    def clear_cache(self) -> None:
        """清空已缓存的记忆记录，下次读取时重新从磁盘加载。"""
        self._file_cache.clear()

    def _scope_dir(self, scope: MemoryScope) -> Path | None:
        return self._dirs[scope]

    def _evict_scope_missing(self, directory: Path, live_paths: set[Path]) -> None:
        """清理指定作用域目录下已从磁盘移除的残留缓存项。"""
        for cached_path in list(self._file_cache):
            if cached_path.parent == directory and cached_path not in live_paths:
                self._file_cache.pop(cached_path, None)

    def _load_cached_record(
        self,
        file_path: Path,
        *,
        default_scope: MemoryScope,
        stat_result: os.stat_result | None = None,
    ) -> MemoryRecord | None:
        """按 `(st_mtime_ns, st_size)` 命中内存缓存读取记忆，失效或未命中时回源读盘。"""
        resolved = file_path.expanduser().resolve()
        if stat_result is None:
            try:
                st = resolved.stat()
            except OSError:
                self._file_cache.pop(resolved, None)
                return None
        else:
            st = stat_result

        stamp = (st.st_mtime_ns, st.st_size)
        cached = self._file_cache.get(resolved)
        if cached is not None and cached[0] == stamp:
            return cached[1]

        try:
            record = _read_record_from_file(resolved, default_scope=default_scope)
        except (OSError, UnicodeDecodeError):
            self._file_cache.pop(resolved, None)
            return None

        self._file_cache[resolved] = (stamp, record)
        return record

    def _scopes_to_query(self, scope: MemoryScope | None) -> tuple[MemoryScope, ...]:
        if scope is not None:
            return (_validate_scope(scope),)
        return ("workspace", "user")

    def list_records(
        self,
        *,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryRecord, ...]:
        """读取并排序记忆记录（pinned > workspace > 更新时间倒序 > ID 升序）。"""
        target_kind = _validate_kind(kind) if kind is not None else None
        records: list[MemoryRecord] = []

        for current_scope in self._scopes_to_query(scope):
            directory = self._scope_dir(current_scope)
            if directory is None:
                continue
            if not directory.is_dir():
                self._evict_scope_missing(directory, set())
                continue

            live_paths: set[Path] = set()
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        name = entry.name
                        if (
                            name.startswith(".")
                            or not name.lower().endswith(".md")
                            or name.lower() == "readme.md"
                        ):
                            continue
                        try:
                            if not entry.is_file():
                                continue
                            stat_result = entry.stat()
                        except OSError:
                            continue
                        resolved = Path(entry.path).resolve()
                        record = self._load_cached_record(
                            resolved,
                            default_scope=current_scope,
                            stat_result=stat_result,
                        )
                        if record is None:
                            continue
                        live_paths.add(resolved)
                        if target_kind is not None and record.kind != target_kind:
                            continue
                        records.append(record)
            except OSError:
                self._evict_scope_missing(directory, set())
                continue

            self._evict_scope_missing(directory, live_paths)

        # 利用 Python 稳定排序按多级优先级排列：id 升序 -> updated_at 倒序 -> workspace 优先 -> pinned 优先
        records.sort(key=lambda r: r.id)
        records.sort(key=lambda r: r.updated_at, reverse=True)
        records.sort(key=lambda r: 0 if r.scope == "workspace" else 1)
        records.sort(key=lambda r: not r.pinned)
        return tuple(records)

    def get(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> MemoryRecord | None:
        """按 ID 定位并读取单条记忆；未指定 scope 时 workspace 优先于 user。"""
        validated_id = validate_memory_id(memory_id)
        for current_scope in self._scopes_to_query(scope):
            directory = self._scope_dir(current_scope)
            if directory is None:
                continue
            file_path = directory / f"{validated_id}.md"
            if file_path.is_file():
                record = self._load_cached_record(file_path, default_scope=current_scope)
                if record is not None:
                    return record
            else:
                self._file_cache.pop(file_path.resolve(), None)
        return None

    def save(self, record: MemoryRecord) -> MemoryRecord:
        """校验并落盘单条记忆；同作用域更新时保留原 created_at 并刷新 updated_at。"""
        validated_id = validate_memory_id(record.id)
        validated_scope = _validate_scope(record.scope)
        validated_kind = _validate_kind(record.kind)

        title = " ".join(record.title.splitlines()).strip()
        if not title:
            raise ValueError("Memory title must be non-empty.")
        content = record.content.strip()
        if not content:
            raise ValueError("Memory content must be non-empty.")
        summary = " ".join(record.summary.splitlines()).strip() or derive_summary(content)

        if self._reject_secrets and (
            contains_secret(title) or contains_secret(summary) or contains_secret(content)
        ):
            raise ValueError("Refusing to save memory containing potential secrets or API keys.")

        directory = self._scope_dir(validated_scope)
        if directory is None:
            raise ValueError(f"Memory directory for scope '{validated_scope}' is not configured.")

        normalized_tags: list[str] = []
        seen_tags: set[str] = set()
        for raw_tag in record.tags:
            tag = raw_tag.strip()
            if tag and tag.lower() not in seen_tags:
                seen_tags.add(tag.lower())
                normalized_tags.append(tag)

        directory.mkdir(parents=True, exist_ok=True)
        file_path = directory / f"{validated_id}.md"
        resolved_path = file_path.resolve()
        now = _utc_now_iso()
        created_at = record.created_at.strip() or now
        if resolved_path.is_file():
            existing = self._load_cached_record(resolved_path, default_scope=validated_scope)
            if existing is not None and existing.created_at:
                created_at = existing.created_at

        saved = replace(
            record,
            id=validated_id,
            title=title,
            kind=validated_kind,
            scope=validated_scope,
            summary=summary,
            content=content,
            tags=tuple(normalized_tags),
            created_at=created_at,
            updated_at=now,
            path=resolved_path,
        )
        file_path.write_text(_serialize_record(saved), encoding="utf-8")
        try:
            st = resolved_path.stat()
        except OSError:
            self._file_cache.pop(resolved_path, None)
        else:
            self._file_cache[resolved_path] = ((st.st_mtime_ns, st.st_size), saved)
        return saved

    def delete(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> bool:
        """删除指定记忆；未指定 scope 且双作用域同时存在同名文件时拒绝猜测并抛错。"""
        validated_id = validate_memory_id(memory_id)
        matches: list[tuple[MemoryScope, Path]] = []
        for current_scope in self._scopes_to_query(scope):
            directory = self._scope_dir(current_scope)
            if directory is None:
                continue
            file_path = directory / f"{validated_id}.md"
            if file_path.is_file():
                matches.append((current_scope, file_path))

        if not matches:
            return False
        if scope is None and len(matches) > 1:
            scopes_text = ", ".join(item[0] for item in matches)
            raise ValueError(
                f"Memory '{validated_id}' exists in multiple scopes ({scopes_text}); "
                "please specify scope explicitly."
            )

        target_path = matches[0][1]
        target_path.unlink()
        self._file_cache.pop(target_path.resolve(), None)
        return True


def _tokenize_query(text: str) -> tuple[str, ...]:
    """切分中英文混合查询：保留英文词元以及中文 CJK 串和 2-gram（单字保留）。"""
    lowered = text.lower()
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(token: str) -> None:
        if token and token not in seen:
            seen.add(token)
            tokens.append(token)

    for word in _ASCII_WORD_RE.findall(lowered):
        _add(word)
    for run in _CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            _add(run)
        else:
            for idx in range(len(run) - 1):
                _add(run[idx : idx + 2])
            if len(run) >= 3:
                _add(run)
    return tuple(tokens)


class KeywordMemoryRetriever:
    """零依赖的关键词加权记忆检索器（支持中英文混合查询与 2-gram 模糊命中）。"""

    def index(self, record: MemoryRecord) -> None:
        """关键词检索器无持久化索引，保留协议方法供未来替换为 Vector Store。"""

    def remove(self, memory_id: str, *, scope: MemoryScope) -> None:
        """关键词检索器无持久化索引，保留协议方法供未来替换为 Vector Store。"""

    def search(
        self,
        query: str,
        records: Sequence[MemoryRecord],
        *,
        limit: int = 5,
    ) -> tuple[MemorySearchResult, ...]:
        """按字段权重计算相关性分数并返回 Top-K 命中结果。"""
        if limit <= 0:
            raise ValueError("limit must be positive")
        cleaned_query = query.strip().lower()
        if not cleaned_query:
            return ()

        tokens = _tokenize_query(cleaned_query)
        if not tokens:
            return ()

        results: list[MemorySearchResult] = []
        for record in records:
            id_text = record.id.lower()
            title_text = record.title.lower()
            tags_text = " ".join(record.tags).lower()
            summary_text = record.summary.lower()
            content_text = record.content.lower()

            raw_score = 0.0
            for token in tokens:
                if token in id_text:
                    raw_score += 4.0
                if token in title_text:
                    raw_score += 3.0
                if token in tags_text:
                    raw_score += 3.0
                if token in summary_text:
                    raw_score += 2.0
                if token in content_text:
                    raw_score += 1.0

            # 完整查询短语命中时额外加分，区分精确匹配与零散命中
            if cleaned_query in id_text:
                raw_score += 4.0
            if cleaned_query in title_text:
                raw_score += 3.0
            if cleaned_query in tags_text:
                raw_score += 2.5
            if cleaned_query in summary_text:
                raw_score += 2.0
            if cleaned_query in content_text:
                raw_score += 1.5

            if raw_score <= 0.0:
                continue

            # 用极小权重在同分时倾向 workspace 与 pinned 记录
            tie_bonus = (0.02 if record.scope == "workspace" else 0.0) + (
                0.01 if record.pinned else 0.0
            )
            results.append(MemorySearchResult(record=record, score=round(raw_score + tie_bonus, 4)))

        results.sort(key=lambda item: item.record.id)
        results.sort(key=lambda item: item.record.updated_at, reverse=True)
        results.sort(key=lambda item: item.score, reverse=True)
        return tuple(results[:limit])
