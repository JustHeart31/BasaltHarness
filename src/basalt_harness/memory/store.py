"""长期记忆核心数据结构、三层渐进协议、Markdown/_index.json 存储与检索实现。"""

import base64
import contextlib
import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, TypeAlias

MemoryScope: TypeAlias = Literal["user", "workspace"]
MemoryKind: TypeAlias = Literal["preference", "rule", "fact", "experience"]
MemoryMatchLayer: TypeAlias = Literal["l1", "l2"]

VALID_MEMORY_SCOPES: frozenset[str] = frozenset({"user", "workspace"})
VALID_MEMORY_KINDS: frozenset[str] = frozenset({"preference", "rule", "fact", "experience"})

_INDEX_FILENAME = "_index.json"
_INDEX_VERSION = 1

_MEMORY_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_EXTENSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ASCII_WORD_RE = re.compile(r"[a-z0-9_-]+")
_ASCII_ALNUM_RE = re.compile(r"[a-z0-9]")
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")

# 从 L2 正文自动抽取 L1 硬线索的规则（先完整配对反引号，再在过滤阶段限制长度，避免跨段错配）
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_NUMERIC_ONLY_RE = re.compile(r"^[+-]?\d+(?:[.,:_]\d+)*%?$")
_PLAIN_ALPHA_PHRASE_RE = re.compile(r"^[A-Za-z]+(?:\s+[A-Za-z]+)*$")
_KEYWORD_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "from",
        "by",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "if",
        "else",
        "then",
        "when",
        "not",
        "no",
        "into",
        "inside",
        "outside",
        "before",
        "after",
        "under",
        "over",
        "between",
        "all",
        "any",
        "can",
        "will",
        "should",
        "must",
        "only",
        "also",
        "more",
        "less",
        "such",
        "than",
        "so",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
    }
)
_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_/-])"
    r"([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\."
    r"(?:py|md|json|toml|sh|yaml|yml|txt|ts|js|sql|patch|log))"
    r"(?![A-Za-z0-9_/-])",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^#{1,4}\s+(.+?)\s*#*$", re.MULTILINE)
_CAMEL_IDENT_RE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+|[a-z]+(?:[A-Z][a-z0-9]+)+)\b"
)
_SNAKE_IDENT_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b")

# 明显凭据与密钥检测规则（防止敏感信息写入长期记忆文件或扩展附件）
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # OpenAI / Anthropic / DeepSeek 等 sk- 密钥
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    # GitHub 经典与细粒度 PAT
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}"),
    # GitLab PAT
    re.compile(r"\bglpat-[A-Za-z0-9_-]{16,}"),
    # Slack Token
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
    # Google API Key
    re.compile(r"\bAIzaSy[A-Za-z0-9_-]{20,}"),
    # AWS 永久与临时（STS）Access Key ID
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    # PEM 与 PGP 私钥块头
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"),
    # HTTP Bearer / Authorization Basic 凭据头
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-+=]{20,}", re.IGNORECASE),
    re.compile(
        r"\bAuthorization\s*[:=]\s*['\"]?Basic\s+[A-Za-z0-9+/]{8,}={0,2}(?=$|[\s\"'`),;])",
        re.IGNORECASE,
    ),
    # 含内嵌账号密码的数据库 / 消息队列连接串
    re.compile(
        r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|mssql|cockroachdb)"
        r"://[^/\s:@\"']*:[^/\s@\"']+@[^\s\"']+",
        re.IGNORECASE,
    ),
)

_BASIC_AUTH_STANDALONE_RE = re.compile(
    r"\bBasic\s+(?P<token>[A-Za-z0-9+/]{8,}={0,2})(?=$|[\s\"'`),;])"
)
_SECRET_KEY_NAME = (
    r"[A-Za-z0-9_]*(?:API_KEY|SECRET_KEY|ACCESS_TOKEN|REFRESH_TOKEN|AUTH_TOKEN|"
    r"API_TOKEN|PRIVATE_KEY|CLIENT_SECRET|PASSWORD|PASSWD)"
)
_SECRET_ASSIGNMENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # 环境变量与等号赋值（支持任意前缀，如 DEEPSEEK_API_KEY=... / ANTHROPIC_API_KEY=...）
    re.compile(
        rf"(?<![A-Za-z0-9_])['\"]?{_SECRET_KEY_NAME}['\"]?\s*=\s*"
        r"(?:(?P<q>['\"])(?P<qval>[^\n\r'\"`]{6,})(?P=q)|(?P<uval>[^\s'\"`,;}\]]{6,}))",
        re.IGNORECASE,
    ),
    # JSON 键值赋值（"api_key": "..."）
    re.compile(
        rf"(?P<kq>['\"]){_SECRET_KEY_NAME}(?P=kq)\s*:\s*"
        r"(?P<vq>['\"])(?P<qval>[^\n\r'\"`]{6,})(?P=vq)",
        re.IGNORECASE,
    ),
    # YAML 键值赋值（行首或流式对象内，避免误伤 Python 类型注解或普通叙述文本）
    re.compile(
        rf"(?:^|[\n\r{{,]\s*){_SECRET_KEY_NAME}\s*:\s*"
        r"(?:(?P<q>['\"])(?P<qval>[^\n\r'\"`]{6,})(?P=q)|"
        r"(?P<uval>[^\s'\"`,;}\]#]{6,})(?=\s*(?:#|$|[,}\r\n])))",
        re.IGNORECASE,
    ),
)
_NON_SECRET_PLACEHOLDER_WORDS: frozenset[str] = frozenset(
    {
        "none",
        "null",
        "true",
        "false",
        "string",
        "boolean",
        "number",
        "integer",
        "object",
        "bytes",
        "optional",
        "required",
        "default",
        "empty",
        "unset",
        "redacted",
        "masked",
        "hidden",
    }
)
_CODE_ATTR_REF_RE = re.compile(
    r"^(?:os|sys|self|cls|env|environ|config|settings|args|kwargs)\.[A-Za-z0-9_.]+$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class MemoryMeta:
    """L1 轻量记忆元数据（常驻目录与检索索引，不携带正文与 L3 附件内容）。"""

    id: str
    title: str
    kind: MemoryKind
    scope: MemoryScope
    summary: str = ""
    tags: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    pinned: bool = False
    created_at: str = ""
    updated_at: str = ""
    extensions: tuple[str, ...] = ()
    path: Path | None = None


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """单条完整记忆记录（L1 元数据 + L2 核心正文，附带 L3 扩展清单）。"""

    id: str
    title: str
    kind: MemoryKind
    scope: MemoryScope
    content: str
    summary: str = ""
    tags: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    pinned: bool = False
    created_at: str = ""
    updated_at: str = ""
    extensions: tuple[str, ...] = ()
    path: Path | None = None

    def to_meta(self) -> MemoryMeta:
        """投影为仅含 L1 字段的 MemoryMeta。"""
        return MemoryMeta(
            id=self.id,
            title=self.title,
            kind=self.kind,
            scope=self.scope,
            summary=self.summary,
            tags=self.tags,
            keywords=self.keywords,
            pinned=self.pinned,
            created_at=self.created_at,
            updated_at=self.updated_at,
            extensions=self.extensions,
            path=self.path,
        )


@dataclass(frozen=True, slots=True)
class MemorySearchResult:
    """记忆检索命中条目、相关性分数与命中层级。"""

    meta: MemoryMeta
    score: float
    matched_layer: MemoryMatchLayer = "l1"


class MemoryStore(Protocol):
    """长期记忆存储协议：支持 L1 元数据索引、L2 核心正文与 L3 扩展附件。"""

    def list_metas(
        self,
        *,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryMeta, ...]:
        """列出满足可选过滤条件的 L1 元数据（尽量不读取正文）。"""
        ...

    def list_records(
        self,
        *,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryRecord, ...]:
        """列出满足可选作用域与类型过滤条件的完整 L1+L2 记录。"""
        ...

    def get(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> MemoryRecord | None:
        """按 ID 读取单条完整记忆；未指定 scope 时默认优先返回 workspace 作用域。"""
        ...

    def save(
        self,
        record: MemoryRecord,
        *,
        extensions: Mapping[str, str] | None = None,
    ) -> MemoryRecord:
        """新增或覆盖保存一条记忆记录（及可选 L3 扩展文件），返回落盘后的完整记录。"""
        ...

    def delete(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> bool:
        """按 ID 删除记忆记录及其 L3 扩展目录；成功删除返回 True，不存在返回 False。"""
        ...

    def list_extensions(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> tuple[str, ...]:
        """列出指定记忆下已存储的 L3 扩展文件名。"""
        ...

    def read_extension(
        self,
        memory_id: str,
        extension_name: str,
        *,
        scope: MemoryScope | None = None,
    ) -> str | None:
        """按需读取指定记忆的单个 L3 扩展文件内容。"""
        ...

    def save_extension(
        self,
        memory_id: str,
        extension_name: str,
        content: str,
        *,
        scope: MemoryScope | None = None,
    ) -> Path:
        """向指定记忆写入或覆盖单个 L3 扩展文件。"""
        ...

    def delete_extension(
        self,
        memory_id: str,
        extension_name: str,
        *,
        scope: MemoryScope | None = None,
    ) -> bool:
        """删除指定记忆下的单个 L3 扩展文件。"""
        ...


class MemoryRetriever(Protocol):
    """记忆检索协议：面向 L1 `MemoryMeta`，为后续引入 Vector Store 预留可插拔接口。"""

    def index(self, meta: MemoryMeta) -> None:
        """将新增或更新的 L1 元数据同步写入检索索引。"""
        ...

    def remove(self, memory_id: str, *, scope: MemoryScope) -> None:
        """从检索索引中移除指定记忆。"""
        ...

    def search(
        self,
        query: str,
        items: Sequence[MemoryMeta],
        *,
        limit: int = 5,
    ) -> tuple[MemorySearchResult, ...]:
        """在 L1 候选元数据集中检索与查询最相关的记忆。"""
        ...


def validate_memory_id(memory_id: str) -> str:
    """校验记忆 ID 是否合法（仅允许小写字母、数字、下划线与连字符，禁止路径穿越）。"""
    cleaned = memory_id.strip()
    if not _MEMORY_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid memory_id '{memory_id}': must match ^[a-z0-9][a-z0-9_-]{{0,63}}$."
        )
    return cleaned


def validate_extension_name(name: str) -> str:
    """校验 L3 扩展文件名是否合法（仅允许单层安全文件名，禁止路径穿越与隐藏文件）。"""
    cleaned = name.strip()
    if not _EXTENSION_NAME_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(
            f"Invalid extension name '{name}': must be a single safe filename "
            "matching ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ without '..'."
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


def _is_basic_auth_token(token: str) -> bool:
    """判断独立 `Basic <token>` 是否像 Base64 Basic 凭据（避免误伤普通英文短语）。"""
    # 含 Base64 符号/填充或数字且长度足够时视为凭据
    if len(token) >= 12 and (
        token.endswith("=") or any(ch.isdigit() or ch in "+/" for ch in token)
    ):
        return True
    # 若可严格解码为含冒号的可见 ASCII 文本（典型 user:pass），必为 Basic 凭据
    if len(token) % 4 != 0:
        return False
    try:
        decoded = base64.b64decode(token, validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return False
    return ":" in decoded and all(32 <= ord(ch) <= 126 for ch in decoded)


def _is_non_secret_placeholder(value: str, *, quoted: bool) -> bool:
    """过滤明显占位符、环境变量引用或代码/类型注解表达式，降低误报。"""
    cleaned = value.strip()
    if not cleaned:
        return True
    if cleaned[0] in {"$", "<", "{"}:
        return True
    if cleaned.lower() in _NON_SECRET_PLACEHOLDER_WORDS:
        return True
    return not quoted and (
        "(" in cleaned or "[" in cleaned or bool(_CODE_ATTR_REF_RE.match(cleaned))
    )


def contains_secret(text: str) -> bool:
    """检测文本中是否包含明显的 API Key、令牌、凭据赋值、连接串或私钥内容。"""
    if not text:
        return False
    if any(pattern.search(text) for pattern in _SECRET_PATTERNS):
        return True
    for basic_match in _BASIC_AUTH_STANDALONE_RE.finditer(text):
        if _is_basic_auth_token(basic_match.group("token")):
            return True
    for assign_pattern in _SECRET_ASSIGNMENT_PATTERNS:
        for match in assign_pattern.finditer(text):
            qval = match.groupdict().get("qval")
            if qval is not None:
                if not _is_non_secret_placeholder(qval, quoted=True):
                    return True
                continue
            uval = match.groupdict().get("uval")
            if uval is not None and not _is_non_secret_placeholder(uval, quoted=False):
                return True
    return False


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


def _merge_keywords(*groups: Sequence[str], max_keywords: int = 24) -> tuple[str, ...]:
    """合并多组关键词并按大小写不敏感去重保序。"""
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for raw in group:
            cleaned = " ".join(raw.splitlines()).strip()
            if not cleaned or contains_secret(cleaned):
                continue
            lowered = cleaned.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            merged.append(cleaned)
            if len(merged) >= max_keywords:
                return tuple(merged)
    return tuple(merged)


def _is_noise_keyword(token: str) -> bool:
    """过滤纯数字常量与完全由常见英文停用词构成的噪声短语。"""
    if _NUMERIC_ONLY_RE.match(token):
        return True
    if _PLAIN_ALPHA_PHRASE_RE.match(token):
        words = token.lower().split()
        if all(word in _KEYWORD_STOPWORDS for word in words):
            return True
    return False


def extract_keywords(content: str, *, max_keywords: int = 20) -> tuple[str, ...]:
    """从 L2 正文自动抽取高价值硬线索（反引号代码、文件路径、标题与标识符）。"""
    if max_keywords <= 0:
        raise ValueError("max_keywords must be positive")
    if not content.strip():
        return ()

    candidates: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        if len(candidates) >= max_keywords:
            return
        cleaned = " ".join(raw.splitlines()).strip()
        if not cleaned or contains_secret(cleaned) or _is_noise_keyword(cleaned):
            return
        lowered = cleaned.lower()
        if lowered in seen:
            return
        seen.add(lowered)
        candidates.append(cleaned)

    # 1. 反引号里的命令或符号名
    for match in _INLINE_CODE_RE.finditer(content):
        token = match.group(1).strip()
        if 2 <= len(token) <= 48:
            _add(token)

    # 2. 文件路径或文件名
    for match in _FILE_PATH_RE.finditer(content):
        _add(match.group(1))

    # 3. Markdown 小标题
    for match in _HEADING_RE.finditer(content):
        heading = match.group(1).strip()
        if heading:
            _add(heading[:40].strip())

    # 4. 驼峰或下划线标识符
    for match in _CAMEL_IDENT_RE.finditer(content):
        ident = match.group(0)
        if 4 <= len(ident) <= 48:
            _add(ident)
    for match in _SNAKE_IDENT_RE.finditer(content):
        ident = match.group(0)
        if 4 <= len(ident) <= 48:
            _add(ident)

    return tuple(candidates)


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
    """解析 frontmatter 中的 tags/keywords 列表字段（支持 JSON/方括号列表与逗号分隔）。"""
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
    """从单个 Markdown 文件容错读取记忆记录（强制以物理目录作用域与合法文件名 stem 为准）。"""
    raw_text = file_path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(raw_text)
    content = body.strip()

    # 强制以文件名 stem 作为规范 ID、以所在目录作为规范 scope，避免手写 frontmatter 伪造或失配
    record_id = validate_memory_id(file_path.stem)
    raw_title = _unquote_scalar(meta.get("title", ""))
    title = raw_title.strip() or derive_summary(content, max_chars=80) or record_id

    kind = _narrow_kind(_unquote_scalar(meta.get("kind", "")))
    scope: MemoryScope = default_scope
    summary = _unquote_scalar(meta.get("summary", "")).strip() or derive_summary(content)
    tags = _parse_tags(meta.get("tags", ""))
    keywords = _parse_tags(meta.get("keywords", ""))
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
        keywords=keywords,
        pinned=pinned,
        created_at=created_at,
        updated_at=updated_at,
        path=file_path.expanduser().resolve(),
    )


def _is_within_directory(path: Path, root: Path) -> bool:
    """校验路径解析后是否仍位于指定根目录内，防止符号链接越界读写。"""
    try:
        resolved_root = root.resolve()
        resolved_path = path.resolve()
    except OSError:
        return False
    return resolved_path.is_relative_to(resolved_root)


def _scan_extensions_dir(ext_dir: Path, *, root_dir: Path | None = None) -> tuple[str, ...]:
    """扫描单条记忆对应的 L3 扩展目录，仅返回根目录内有序的非隐藏普通文件名列表。"""
    base_root = root_dir if root_dir is not None else ext_dir.parent
    if ext_dir.is_symlink() or not ext_dir.is_dir() or not _is_within_directory(ext_dir, base_root):
        return ()
    names: list[str] = []
    try:
        with os.scandir(ext_dir) as entries:
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                entry_path = Path(entry.path)
                if not _is_within_directory(entry_path, base_root) or not _is_within_directory(
                    entry_path, ext_dir
                ):
                    continue
                try:
                    if entry.is_file():
                        names.append(entry.name)
                except OSError:
                    continue
    except OSError:
        return ()
    names.sort()
    return tuple(names)


def _sort_metas(items: list[MemoryMeta]) -> tuple[MemoryMeta, ...]:
    """按 pinned > workspace > updated_at 倒序 > id 升序稳定排序 L1 元数据。"""
    items.sort(key=lambda r: r.id)
    items.sort(key=lambda r: r.updated_at, reverse=True)
    items.sort(key=lambda r: 0 if r.scope == "workspace" else 1)
    items.sort(key=lambda r: not r.pinned)
    return tuple(items)


def _sort_records(items: list[MemoryRecord]) -> tuple[MemoryRecord, ...]:
    """按 pinned > workspace > updated_at 倒序 > id 升序稳定排序完整记录。"""
    items.sort(key=lambda r: r.id)
    items.sort(key=lambda r: r.updated_at, reverse=True)
    items.sort(key=lambda r: 0 if r.scope == "workspace" else 1)
    items.sort(key=lambda r: not r.pinned)
    return tuple(items)


def _meta_to_index_entry(meta: MemoryMeta, stamp: tuple[int, int]) -> dict[str, object]:
    """将 MemoryMeta 与文件指纹序列化为 `_index.json` 条目字典。"""
    return {
        "id": meta.id,
        "title": meta.title,
        "kind": meta.kind,
        "scope": meta.scope,
        "summary": meta.summary,
        "tags": list(meta.tags),
        "keywords": list(meta.keywords),
        "pinned": meta.pinned,
        "created_at": meta.created_at,
        "updated_at": meta.updated_at,
        "extensions": list(meta.extensions),
        "mtime_ns": stamp[0],
        "size": stamp[1],
    }


def _index_entry_to_meta(
    raw: object,
    *,
    default_scope: MemoryScope,
    file_path: Path,
) -> tuple[tuple[int, int], MemoryMeta] | None:
    """容错解析单条 `_index.json` 条目为 `(stamp, MemoryMeta)`。"""
    if not isinstance(raw, dict):
        return None
    rec_id = raw.get("id")
    title = raw.get("title")
    mtime_ns = raw.get("mtime_ns")
    size = raw.get("size")
    if (
        not isinstance(rec_id, str)
        or not rec_id.strip()
        or not isinstance(title, str)
        or not isinstance(mtime_ns, int)
        or isinstance(mtime_ns, bool)
        or not isinstance(size, int)
        or isinstance(size, bool)
    ):
        return None

    raw_tags = raw.get("tags", [])
    tags = tuple(str(t) for t in raw_tags) if isinstance(raw_tags, list) else ()
    raw_keywords = raw.get("keywords", [])
    keywords = tuple(str(k) for k in raw_keywords) if isinstance(raw_keywords, list) else ()
    raw_exts = raw.get("extensions", [])
    extensions = tuple(sorted(str(e) for e in raw_exts)) if isinstance(raw_exts, list) else ()
    try:
        canonical_id = validate_memory_id(file_path.stem)
    except ValueError:
        return None
    if rec_id.strip() != canonical_id:
        return None
    raw_scope = str(raw.get("scope") or "").strip().lower()
    if raw_scope != default_scope:
        return None
    meta = MemoryMeta(
        id=canonical_id,
        title=title,
        kind=_narrow_kind(str(raw.get("kind") or "")),
        scope=default_scope,
        summary=str(raw.get("summary") or ""),
        tags=tags,
        keywords=keywords,
        pinned=bool(raw.get("pinned", False)),
        created_at=str(raw.get("created_at") or ""),
        updated_at=str(raw.get("updated_at") or ""),
        extensions=extensions,
        path=file_path.resolve(),
    )
    return ((mtime_ns, size), meta)


class MarkdownMemoryStore:
    """以 Markdown（L2）、`_index.json`（L1）与同名子目录（L3）组成的三层记忆存储。"""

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
        # L2 文件级缓存：绝对路径 -> ((st_mtime_ns, st_size), MemoryRecord)
        self._file_cache: dict[Path, tuple[tuple[int, int], MemoryRecord]] = {}
        # L1 索引缓存：作用域 -> {文件 stem: ((st_mtime_ns, st_size), MemoryMeta)}
        self._index_cache: dict[MemoryScope, dict[str, tuple[tuple[int, int], MemoryMeta]]] = {}

    @property
    def user_dir(self) -> Path | None:
        """返回全局 user 记忆目录路径（未配置时为 None）。"""
        return self._dirs["user"]

    @property
    def workspace_dir(self) -> Path | None:
        """返回项目 workspace 记忆目录路径（未配置时为 None）。"""
        return self._dirs["workspace"]

    def clear_cache(self) -> None:
        """清空 L1 索引与 L2 文件的内存缓存（不删除磁盘 `_index.json`）。"""
        self._file_cache.clear()
        self._index_cache.clear()

    def _scope_dir(self, scope: MemoryScope) -> Path | None:
        return self._dirs[scope]

    def _evict_scope_missing(self, directory: Path, live_paths: set[Path]) -> None:
        """清理指定作用域目录下已从磁盘移除的 L2 文件缓存项。"""
        for cached_path in list(self._file_cache):
            if cached_path.parent == directory and cached_path not in live_paths:
                self._file_cache.pop(cached_path, None)

    def _ensure_index_loaded(
        self,
        scope: MemoryScope,
        directory: Path,
    ) -> dict[str, tuple[tuple[int, int], MemoryMeta]]:
        """惰性加载指定作用域的 `_index.json` 至内存索引表。"""
        cached = self._index_cache.get(scope)
        if cached is not None:
            return cached

        loaded: dict[str, tuple[tuple[int, int], MemoryMeta]] = {}
        index_path = directory / _INDEX_FILENAME
        if (
            index_path.is_file()
            and not index_path.is_symlink()
            and _is_within_directory(index_path, directory)
        ):
            try:
                raw_data = json.loads(index_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                raw_data = None
            if (
                isinstance(raw_data, dict)
                and raw_data.get("version") == _INDEX_VERSION
                and isinstance(raw_data.get("entries"), list)
            ):
                for entry in raw_data["entries"]:
                    if not isinstance(entry, dict):
                        continue
                    stem = entry.get("file_stem") or entry.get("id")
                    if not isinstance(stem, str) or not stem.strip():
                        continue
                    try:
                        stem_clean = validate_memory_id(stem)
                    except ValueError:
                        continue
                    parsed = _index_entry_to_meta(
                        entry,
                        default_scope=scope,
                        file_path=directory / f"{stem_clean}.md",
                    )
                    if parsed is not None:
                        loaded[stem_clean] = parsed

        self._index_cache[scope] = loaded
        return loaded

    def _write_index_file(
        self,
        directory: Path,
        index_map: dict[str, tuple[tuple[int, int], MemoryMeta]],
    ) -> None:
        """将内存 L1 索引表落盘为 `_index.json`。"""
        if not directory.is_dir():
            return
        entries: list[dict[str, object]] = []
        for stem in sorted(index_map):
            stamp, meta = index_map[stem]
            entry = _meta_to_index_entry(meta, stamp)
            if stem != meta.id:
                entry["file_stem"] = stem
            entries.append(entry)
        payload = {"version": _INDEX_VERSION, "entries": entries}
        index_path = directory / _INDEX_FILENAME
        if index_path.is_symlink() or not _is_within_directory(index_path, directory):
            return
        with contextlib.suppress(OSError):
            index_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    def _load_cached_record(
        self,
        file_path: Path,
        *,
        default_scope: MemoryScope,
        stat_result: os.stat_result | None = None,
    ) -> MemoryRecord | None:
        """按 `(st_mtime_ns, st_size)` 命中 L2 缓存读取记录，失效或未命中时回源读盘。"""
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
        except (OSError, UnicodeDecodeError, ValueError):
            self._file_cache.pop(resolved, None)
            return None

        self._file_cache[resolved] = (stamp, record)
        return record

    def _scopes_to_query(self, scope: MemoryScope | None) -> tuple[MemoryScope, ...]:
        if scope is not None:
            return (_validate_scope(scope),)
        return ("workspace", "user")

    def _resolve_memory_location(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> tuple[MemoryScope, Path] | None:
        """按优先级查找存在 `<memory_id>.md` 的作用域及其目录路径。"""
        validated_id = validate_memory_id(memory_id)
        for current_scope in self._scopes_to_query(scope):
            directory = self._scope_dir(current_scope)
            if directory is None:
                continue
            file_path = directory / f"{validated_id}.md"
            if file_path.is_file() and _is_within_directory(file_path, directory):
                return (current_scope, directory)
        return None

    def list_metas(
        self,
        *,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryMeta, ...]:
        """读取并同步 L1 `_index.json`，未变更的 `.md` 文件零正文读盘。"""
        target_kind = _validate_kind(kind) if kind is not None else None
        metas: list[MemoryMeta] = []

        for current_scope in self._scopes_to_query(scope):
            directory = self._scope_dir(current_scope)
            if directory is None:
                continue
            if not directory.is_dir():
                self._index_cache.pop(current_scope, None)
                self._evict_scope_missing(directory, set())
                continue

            index_map = self._ensure_index_loaded(current_scope, directory)
            dirty = False
            live_paths: set[Path] = set()
            live_stems: set[str] = set()

            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        name = entry.name
                        if (
                            name.startswith(".")
                            or not name.endswith(".md")
                            or name.lower() == "readme.md"
                        ):
                            continue
                        try:
                            stem = validate_memory_id(Path(name).stem)
                        except ValueError:
                            continue
                        entry_path = Path(entry.path)
                        if not _is_within_directory(entry_path, directory):
                            continue
                        try:
                            if not entry.is_file():
                                continue
                            stat_result = entry.stat()
                        except OSError:
                            continue

                        resolved = entry_path.resolve()
                        stamp = (stat_result.st_mtime_ns, stat_result.st_size)
                        ext_names = _scan_extensions_dir(directory / stem, root_dir=directory)

                        cached = index_map.get(stem)
                        if (
                            cached is not None
                            and cached[0] == stamp
                            and cached[1].extensions == ext_names
                            and cached[1].id == stem
                            and cached[1].scope == current_scope
                        ):
                            meta = cached[1]
                        else:
                            record = self._load_cached_record(
                                resolved,
                                default_scope=current_scope,
                                stat_result=stat_result,
                            )
                            if record is None:
                                continue
                            merged_keywords = _merge_keywords(
                                record.keywords, extract_keywords(record.content)
                            )
                            enriched = replace(
                                record,
                                keywords=merged_keywords,
                                extensions=ext_names,
                            )
                            self._file_cache[resolved] = (stamp, enriched)
                            meta = enriched.to_meta()
                            index_map[stem] = (stamp, meta)
                            dirty = True

                        live_paths.add(resolved)
                        live_stems.add(stem)
                        if target_kind is None or meta.kind == target_kind:
                            metas.append(meta)
            except OSError:
                self._index_cache.pop(current_scope, None)
                self._evict_scope_missing(directory, set())
                continue

            for cached_stem in list(index_map):
                if cached_stem not in live_stems:
                    index_map.pop(cached_stem, None)
                    dirty = True
            self._evict_scope_missing(directory, live_paths)

            if dirty:
                self._write_index_file(directory, index_map)

        return _sort_metas(metas)

    def list_records(
        self,
        *,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryRecord, ...]:
        """读取并排序完整 L1+L2 记忆记录（供 `deep=True` 兜底检索或批量导出）。"""
        records: list[MemoryRecord] = []
        for meta in self.list_metas(scope=scope, kind=kind):
            if meta.path is None:
                continue
            record = self._load_cached_record(meta.path, default_scope=meta.scope)
            if record is None:
                continue
            records.append(
                replace(
                    record,
                    keywords=meta.keywords,
                    extensions=meta.extensions,
                )
            )
        return _sort_records(records)

    def get(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> MemoryRecord | None:
        """按 ID 读取单条 L1+L2 记录（含自动关键词与 L3 扩展清单，不读取 L3 正文）。"""
        validated_id = validate_memory_id(memory_id)
        for current_scope in self._scopes_to_query(scope):
            directory = self._scope_dir(current_scope)
            if directory is None:
                continue
            file_path = directory / f"{validated_id}.md"
            if file_path.is_file() and _is_within_directory(file_path, directory):
                record = self._load_cached_record(file_path, default_scope=current_scope)
                if record is not None:
                    ext_names = _scan_extensions_dir(directory / validated_id, root_dir=directory)
                    merged_keywords = _merge_keywords(
                        record.keywords, extract_keywords(record.content)
                    )
                    return replace(record, keywords=merged_keywords, extensions=ext_names)
            else:
                with contextlib.suppress(OSError):
                    self._file_cache.pop(file_path.resolve(), None)
        return None

    def save(
        self,
        record: MemoryRecord,
        *,
        extensions: Mapping[str, str] | None = None,
    ) -> MemoryRecord:
        """校验并落盘单条记忆及可选 L3 扩展文件，同步更新 `_index.json`。"""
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
            contains_secret(title)
            or contains_secret(summary)
            or contains_secret(content)
            or any(contains_secret(tag) for tag in record.tags)
            or any(contains_secret(kw) for kw in record.keywords)
        ):
            raise ValueError("Refusing to save memory containing potential secrets or API keys.")

        validated_extensions: dict[str, str] = {}
        if extensions is not None:
            for raw_name, raw_body in extensions.items():
                ext_name = validate_extension_name(raw_name)
                if not isinstance(raw_body, str):
                    raise ValueError(f"Extension '{ext_name}' content must be a string.")
                if self._reject_secrets and contains_secret(raw_body):
                    raise ValueError(
                        f"Refusing to save extension '{ext_name}' containing potential secrets."
                    )
                validated_extensions[ext_name] = raw_body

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

        file_path = directory / f"{validated_id}.md"
        if file_path.is_symlink() or not _is_within_directory(file_path, directory):
            raise ValueError(
                f"Refusing to write memory '{validated_id}' via symlink or outside memory directory."
            )

        ext_dir = directory / validated_id
        if validated_extensions:
            if ext_dir.is_symlink() or not _is_within_directory(ext_dir, directory):
                raise ValueError(
                    f"Refusing to write extensions for '{validated_id}' via symlink or outside memory directory."
                )
            for ext_name in validated_extensions:
                ext_path = ext_dir / ext_name
                if (
                    ext_path.is_symlink()
                    or not _is_within_directory(ext_path, directory)
                    or not _is_within_directory(ext_path, ext_dir)
                ):
                    raise ValueError(
                        f"Refusing to write extension '{ext_name}' via symlink or outside memory directory."
                    )

        directory.mkdir(parents=True, exist_ok=True)
        resolved_path = file_path.resolve()
        now = _utc_now_iso()
        created_at = record.created_at.strip() or now
        if resolved_path.is_file():
            existing = self._load_cached_record(resolved_path, default_scope=validated_scope)
            if existing is not None and existing.created_at:
                created_at = existing.created_at

        if validated_extensions:
            ext_dir.mkdir(parents=True, exist_ok=True)
            for ext_name, ext_body in validated_extensions.items():
                (ext_dir / ext_name).write_text(ext_body, encoding="utf-8")

        ext_names = _scan_extensions_dir(ext_dir, root_dir=directory)
        merged_keywords = _merge_keywords(record.keywords, extract_keywords(content))

        saved = replace(
            record,
            id=validated_id,
            title=title,
            kind=validated_kind,
            scope=validated_scope,
            summary=summary,
            content=content,
            tags=tuple(normalized_tags),
            keywords=merged_keywords,
            created_at=created_at,
            updated_at=now,
            extensions=ext_names,
            path=resolved_path,
        )
        file_path.write_text(_serialize_record(saved), encoding="utf-8")

        try:
            st = resolved_path.stat()
        except OSError:
            self._file_cache.pop(resolved_path, None)
        else:
            stamp = (st.st_mtime_ns, st.st_size)
            self._file_cache[resolved_path] = (stamp, saved)
            index_map = self._ensure_index_loaded(validated_scope, directory)
            index_map[validated_id] = (stamp, saved.to_meta())
            self._write_index_file(directory, index_map)
        return saved

    def delete(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> bool:
        """删除指定记忆及其 L3 扩展目录，同步清理 `_index.json` 与缓存。"""
        validated_id = validate_memory_id(memory_id)
        matches: list[tuple[MemoryScope, Path]] = []
        for current_scope in self._scopes_to_query(scope):
            directory = self._scope_dir(current_scope)
            if directory is None:
                continue
            file_path = directory / f"{validated_id}.md"
            if file_path.is_symlink() and not _is_within_directory(file_path, directory):
                raise ValueError(
                    f"Refusing to delete memory '{validated_id}' pointing outside memory directory."
                )
            if file_path.is_file() and _is_within_directory(file_path, directory):
                matches.append((current_scope, file_path))

        if not matches:
            return False
        if scope is None and len(matches) > 1:
            scopes_text = ", ".join(item[0] for item in matches)
            raise ValueError(
                f"Memory '{validated_id}' exists in multiple scopes ({scopes_text}); "
                "please specify scope explicitly."
            )

        target_scope, target_path = matches[0]
        directory = target_path.parent
        resolved_target = target_path.resolve()
        target_path.unlink()
        ext_dir = directory / validated_id
        if ext_dir.is_symlink():
            ext_dir.unlink()
        elif ext_dir.is_dir() and _is_within_directory(ext_dir, directory):
            shutil.rmtree(ext_dir)

        self._file_cache.pop(resolved_target, None)
        index_map = self._ensure_index_loaded(target_scope, directory)
        if index_map.pop(validated_id, None) is not None or (directory / _INDEX_FILENAME).is_file():
            self._write_index_file(directory, index_map)
        return True

    def _refresh_index_extensions(
        self,
        scope: MemoryScope,
        directory: Path,
        memory_id: str,
    ) -> None:
        """L3 扩展目录变动后同步刷新 `_index.json` 与内存缓存中的扩展清单。"""
        raw_file_path = directory / f"{memory_id}.md"
        if not raw_file_path.is_file() or not _is_within_directory(raw_file_path, directory):
            return
        file_path = raw_file_path.resolve()
        try:
            st = file_path.stat()
        except OSError:
            return
        stamp = (st.st_mtime_ns, st.st_size)
        ext_names = _scan_extensions_dir(directory / memory_id, root_dir=directory)

        cached_file = self._file_cache.get(file_path)
        if cached_file is not None and cached_file[0] == stamp:
            updated_record = replace(cached_file[1], extensions=ext_names)
            self._file_cache[file_path] = (stamp, updated_record)
            meta = updated_record.to_meta()
        else:
            index_map = self._ensure_index_loaded(scope, directory)
            cached_idx = index_map.get(memory_id)
            if cached_idx is not None and cached_idx[0] == stamp:
                meta = replace(cached_idx[1], extensions=ext_names)
            else:
                loaded = self._load_cached_record(file_path, default_scope=scope, stat_result=st)
                if loaded is None:
                    return
                merged_keywords = _merge_keywords(loaded.keywords, extract_keywords(loaded.content))
                enriched = replace(loaded, keywords=merged_keywords, extensions=ext_names)
                self._file_cache[file_path] = (stamp, enriched)
                meta = enriched.to_meta()

        index_map = self._ensure_index_loaded(scope, directory)
        index_map[memory_id] = (stamp, meta)
        self._write_index_file(directory, index_map)

    def list_extensions(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> tuple[str, ...]:
        """列出指定记忆下已存储的 L3 扩展文件名。"""
        location = self._resolve_memory_location(memory_id, scope=scope)
        if location is None:
            return ()
        _, directory = location
        return _scan_extensions_dir(directory / validate_memory_id(memory_id), root_dir=directory)

    def read_extension(
        self,
        memory_id: str,
        extension_name: str,
        *,
        scope: MemoryScope | None = None,
    ) -> str | None:
        """按需读取指定记忆的单个 L3 扩展文件内容（禁止符号链接越界读取）。"""
        validated_id = validate_memory_id(memory_id)
        validated_ext = validate_extension_name(extension_name)
        location = self._resolve_memory_location(validated_id, scope=scope)
        if location is None:
            return None
        _, directory = location
        ext_dir = directory / validated_id
        if (
            ext_dir.is_symlink()
            or not ext_dir.is_dir()
            or not _is_within_directory(ext_dir, directory)
        ):
            return None
        ext_path = ext_dir / validated_ext
        if (
            not _is_within_directory(ext_path, directory)
            or not _is_within_directory(ext_path, ext_dir)
            or not ext_path.is_file()
        ):
            return None
        try:
            return ext_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None

    def save_extension(
        self,
        memory_id: str,
        extension_name: str,
        content: str,
        *,
        scope: MemoryScope | None = None,
    ) -> Path:
        """向已有记忆写入或覆盖单个 L3 扩展文件，并刷新 `_index.json`（禁止符号链接越界写入）。"""
        validated_id = validate_memory_id(memory_id)
        validated_ext = validate_extension_name(extension_name)
        if self._reject_secrets and contains_secret(content):
            raise ValueError(
                f"Refusing to save extension '{validated_ext}' containing potential secrets."
            )
        location = self._resolve_memory_location(validated_id, scope=scope)
        if location is None:
            raise ValueError(f"Memory '{validated_id}' not found.")
        found_scope, directory = location
        ext_dir = directory / validated_id
        if ext_dir.is_symlink() or not _is_within_directory(ext_dir, directory):
            raise ValueError(
                f"Refusing to write extension for '{validated_id}' via symlink or outside memory directory."
            )
        ext_path = ext_dir / validated_ext
        if (
            ext_path.is_symlink()
            or not _is_within_directory(ext_path, directory)
            or not _is_within_directory(ext_path, ext_dir)
        ):
            raise ValueError(
                f"Refusing to write extension '{validated_ext}' via symlink or outside memory directory."
            )
        ext_dir.mkdir(parents=True, exist_ok=True)
        ext_path.write_text(content, encoding="utf-8")
        self._refresh_index_extensions(found_scope, directory, validated_id)
        return ext_path.resolve()

    def delete_extension(
        self,
        memory_id: str,
        extension_name: str,
        *,
        scope: MemoryScope | None = None,
    ) -> bool:
        """删除指定记忆下的单个 L3 扩展文件；目录清空后自动移除空目录并刷新索引。"""
        validated_id = validate_memory_id(memory_id)
        validated_ext = validate_extension_name(extension_name)
        location = self._resolve_memory_location(validated_id, scope=scope)
        if location is None:
            return False
        found_scope, directory = location
        ext_dir = directory / validated_id
        if ext_dir.is_symlink() or not _is_within_directory(ext_dir, directory):
            raise ValueError(
                f"Refusing to delete extension for '{validated_id}' in symlinked or escaping directory."
            )
        if not ext_dir.is_dir():
            return False
        ext_path = ext_dir / validated_ext
        if ext_path.is_symlink() and not _is_within_directory(ext_path, ext_dir):
            raise ValueError(
                f"Refusing to delete extension '{validated_ext}' pointing outside extension directory."
            )
        if not _is_within_directory(ext_path, directory) or not ext_path.is_file():
            return False
        ext_path.unlink()
        if ext_dir.is_dir():
            with contextlib.suppress(OSError):
                ext_dir.rmdir()
        self._refresh_index_extensions(found_scope, directory, validated_id)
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


def _tie_bonus(meta: MemoryMeta) -> float:
    """用极小权重在同分时倾向 workspace 与 pinned 记忆。"""
    return (0.02 if meta.scope == "workspace" else 0.0) + (0.01 if meta.pinned else 0.0)


def _sort_search_results(
    results: list[MemorySearchResult],
    *,
    limit: int,
) -> tuple[MemorySearchResult, ...]:
    """按得分降序、更新时间倒序、ID 升序稳定排序并截取 Top-K。"""
    results.sort(key=lambda item: item.meta.id)
    results.sort(key=lambda item: item.meta.updated_at, reverse=True)
    results.sort(key=lambda item: item.score, reverse=True)
    return tuple(results[:limit])


class KeywordMemoryRetriever:
    """基于 L1 元数据（id/title/tags/keywords/summary/extensions）的零依赖检索器。"""

    def index(self, meta: MemoryMeta) -> None:
        """关键词检索器直接基于 `_index.json`，保留协议方法供未来替换为 Vector Store。"""

    def remove(self, memory_id: str, *, scope: MemoryScope) -> None:
        """关键词检索器直接基于 `_index.json`，保留协议方法供未来替换为 Vector Store。"""

    def search(
        self,
        query: str,
        items: Sequence[MemoryMeta],
        *,
        limit: int = 5,
    ) -> tuple[MemorySearchResult, ...]:
        """仅在 L1 元数据字段上计算相关性分数并返回 Top-K 命中结果。"""
        if limit <= 0:
            raise ValueError("limit must be positive")
        cleaned_query = query.strip().lower()
        if not cleaned_query:
            return ()

        tokens = _tokenize_query(cleaned_query)
        if not tokens:
            return ()

        results: list[MemorySearchResult] = []
        for meta in items:
            id_text = meta.id.lower()
            title_text = meta.title.lower()
            tags_text = " ".join(meta.tags).lower()
            keywords_text = " ".join(meta.keywords).lower()
            summary_text = meta.summary.lower()
            ext_text = " ".join(meta.extensions).lower()

            raw_score = 0.0
            for token in tokens:
                if token in id_text:
                    raw_score += 4.0
                if token in title_text:
                    raw_score += 3.0
                if token in tags_text:
                    raw_score += 3.0
                if token in keywords_text:
                    raw_score += 2.5
                if token in summary_text:
                    raw_score += 2.0
                if token in ext_text:
                    raw_score += 1.5

            if cleaned_query in id_text:
                raw_score += 4.0
            if cleaned_query in title_text:
                raw_score += 3.0
            if cleaned_query in tags_text:
                raw_score += 2.5
            if cleaned_query in keywords_text:
                raw_score += 2.0
            if cleaned_query in summary_text:
                raw_score += 2.0
            if cleaned_query in ext_text:
                raw_score += 1.5

            if raw_score <= 0.0:
                continue

            results.append(
                MemorySearchResult(
                    meta=meta,
                    score=round(raw_score + _tie_bonus(meta), 4),
                    matched_layer="l1",
                )
            )

        return _sort_search_results(results, limit=limit)


def search_records_deep(
    query: str,
    records: Sequence[MemoryRecord],
    *,
    limit: int = 5,
) -> tuple[MemorySearchResult, ...]:
    """L2 正文兜底检索：仅在 `deep=True` 时对完整 `content` 执行词元与子串匹配。"""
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
        content_text = record.content.lower()
        raw_score = 0.0
        for token in tokens:
            if token in content_text:
                raw_score += 1.0
        if cleaned_query in content_text:
            raw_score += 1.5
        if raw_score <= 0.0:
            continue
        meta = record.to_meta()
        results.append(
            MemorySearchResult(
                meta=meta,
                score=round(raw_score + _tie_bonus(meta), 4),
                matched_layer="l2",
            )
        )

    return _sort_search_results(results, limit=limit)
