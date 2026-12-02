from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time

from vi_text import normalize_text, split_sentences


PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_PERSON = r"(?:mình|tôi|em|tớ)"
_SUBJECT = rf"(?:{_PERSON}\s+)?"
_CLAUSE = re.compile(
    rf"\s*(?:[;:]|(?:,|\b(?:và|mà)\b)(?=\s+(?:{_PERSON}\b|giờ\b|hiện\b|"
    rf"(?:đang )?làm\b|(?:đang )?sống\b|(?:đã )?chuyển\b|"
    rf"nghề\b|nơi ở\b|tên\b|không đổi\b|còn các\b))"
    rf"|,?\s*\b(?:nhưng|chứ|thực ra)\b)\s*",
    re.IGNORECASE,
)
_DECLARATIONS = {
    "name": rf"(?:{_PERSON} tên(?: là)?|tên {_PERSON}(?: là)?|tên của {_PERSON} là)",
    "location": (
        rf"(?:nơi ở(?: hiện tại)?(?: của {_PERSON})? là|"
        rf"{_SUBJECT}(?:(?:vẫn|hiện|hiện tại|đang) )*(?:(?:sống|sinh sống) ở|ở)|"
        rf"{_SUBJECT}(?:đã )?(?:chuyển|dọn)(?:(?: đến| về)|(?: sang)? sống ở))"
    ),
    "profession": (
        rf"(?:nghề(?: nghiệp)?(?: hiện tại)?(?: của {_PERSON})? (?:thì )?(?:vẫn )?là|"
        rf"{_SUBJECT}(?:(?:vẫn|hiện|hiện tại|đang) )*làm(?: nghề)?|"
        rf"{_SUBJECT}chuyển sang(?! sống\b)(?: làm)?)"
    ),
    "interests": rf"{_PERSON} (?:vẫn )?(?:thích|(?:đang )?quan tâm(?: nhiều)? đến)",
    "favorite_drink": rf"đồ uống yêu thích(?: của {_PERSON})? là",
    "favorite_food": rf"món ăn yêu thích(?: của {_PERSON})? là",
    "pet": rf"{_PERSON} (?:đang )?nuôi(?: một)?(?: bé| con| chú)?",
}
_DECLARATION_PATTERNS = {
    key: re.compile(rf"^(?:{prefix})\s+(.+)$", re.IGNORECASE)
    for key, prefix in _DECLARATIONS.items()
}
_STYLE_REQUEST = re.compile(
    r"^(?:khi giải thích\b.*?\bhãy trả lời|hãy trả lời|"
    r"(?:mình|tôi|em|tớ) (?:vẫn )?(?:muốn|thích) (?:bạn trả lời|câu trả lời|kiểu trả lời|style trả lời|cách giải thích)|"
    r"(?:style|phong cách) trả lời\b)"
)
_STYLE_TRAITS = (
    (r"\b(?:ngắn(?: gọn)?|gọn|súc tích)\b", "ngắn gọn"),
    (r"\b(?:ví dụ thực tế|ví dụ thực chiến|ví dụ minh họa)\b", "có ví dụ thực tế"),
    (r"\btrade-off\b", "nêu trade-off"),
    (r"\b(?:có cấu trúc|rõ ý)\b", "có cấu trúc"),
)
_QUESTION = re.compile(
    r"\?|\b(?:là gì|tên gì|ở đâu|nghề gì|con gì|như thế nào|phải không|đúng không)\b"
)
_TENTATIVE = re.compile(rf"^(?:({_PERSON})\s+)?(?:có lẽ|hình như|có thể)\s+", re.IGNORECASE)
_FACT_TIMESTAMP = re.compile(r"<!-- memory-updated: ([a-z_]+) (-?\d+(?:\.\d+)?) -->")
_RECALL_FIELDS = {
    "name": r"\btên\b|\blà ai\b",
    "location": r"\bnơi (?:ở|sống)\b|\bnơi\b.*\bsống\b|\bở đâu\b|\b(?:còn|đang|vẫn) ở\b|\bsống ở\b",
    "profession": r"\bnghề\b|\bcông việc\b|\blàm gì\b",
    "response_style": r"\b(?:style|cách|phong cách|kiểu) trả lời\b|\btrả lời mình thích\b",
    "interests": r"\bmối quan tâm\b|\bsở thích\b|\bthích gì\b",
    "favorite_drink": r"\bđồ uống\b|\buống gì\b",
    "favorite_food": r"\bmón ăn\b|\băn gì\b",
    "pet": r"\bthú cưng\b|\bnuôi con gì\b|\b(?:mình|tôi|em|tớ) nuôi\b",
}


def estimate_tokens(text: str) -> int:
    """Approximate tokens by four Unicode characters, rounded up."""
    return (len(normalize_text(text)) + 3) // 4


@dataclass
class UserProfileStore:
    """Store UTF-8 Markdown profiles under isolated user directories."""

    root_dir: Path
    ttl_seconds: float | None = None
    clock: Callable[[], float] = time

    def __post_init__(self) -> None:
        if self.ttl_seconds is not None and (not isfinite(self.ttl_seconds) or self.ttl_seconds <= 0):
            raise ValueError("LAB_PROFILE_TTL_SECONDS must be a finite positive number")

    def path_for(self, user_id: str) -> Path:
        if not user_id.strip() or user_id in {".", ".."} or re.search(r"[/\\:\x00-\x1f]", user_id):
            raise ValueError("Invalid user ID")
        # Escape UTF-8 bytes losslessly. This also distinguishes case variants
        # on case-insensitive filesystems and avoids platform-reserved names.
        directory = "user-" + user_id.encode("utf-8").hex()
        path = self.root_dir / directory / "User.md"
        if not path.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError("Profile path leaves the profile directory")
        return path

    def read_text(self, user_id: str) -> str:
        try:
            with self.path_for(user_id).open(encoding="utf-8", newline="") as handle:
                return handle.read()
        except FileNotFoundError:
            return ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary_path = Path(handle.name)
        try:
            temporary_path.write_text(content, encoding="utf-8", newline="\n")
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        try:
            return self.path_for(user_id).stat().st_size
        except FileNotFoundError:
            return 0

    def update_facts(self, user_id: str, facts: dict[str, str]) -> None:
        if not facts:
            return
        current = self.read_text(user_id)
        lines = current.splitlines() or ["# User"]
        prefixes = tuple(_fact_line(key, "") for key in facts)
        kept = [
            line for line in lines
            if not line.startswith(prefixes) and _timestamp_key(line) not in facts
        ]
        kept.extend(_fact_line(key, value) for key, value in facts.items())
        if self.ttl_seconds is not None:
            now = self.clock()
            kept.extend(_timestamp_line(key, now) for key in facts)
        updated = "\n".join(kept) + "\n"
        if updated != current:
            self.write_text(user_id, updated)

    def expire_facts(self, user_id: str) -> set[str]:
        if self.ttl_seconds is None:
            return set()
        current = self.read_text(user_id)
        facts = read_fact_lines(current)
        if not facts:
            return set()

        lines = current.splitlines()
        timestamps = {}
        for line in lines:
            match = _FACT_TIMESTAMP.fullmatch(line)
            if match:
                timestamps[match[1]] = float(match[2])

        # Profiles written before decay was enabled inherit their file age.
        modified_at = self.path_for(user_id).stat().st_mtime
        now = self.clock()
        expired = {key for key in facts if now - timestamps.get(key, modified_at) >= self.ttl_seconds}
        missing = facts.keys() - timestamps.keys() - expired
        if expired or missing:
            prefixes = tuple(_fact_line(key, "") for key in expired)
            kept = [
                line for line in lines
                if not line.startswith(prefixes) and _timestamp_key(line) not in expired
            ]
            kept.extend(_timestamp_line(key, modified_at) for key in sorted(missing))
            self.write_text(user_id, "\n".join(kept) + "\n")
        return expired

    def profile_context(self, user_id: str) -> str:
        text = self.read_text(user_id)
        if "<!-- memory-updated:" not in text:
            return text
        return "\n".join(line for line in text.splitlines() if _timestamp_key(line) is None)


def _timestamp_line(key: str, timestamp: float) -> str:
    return f"<!-- memory-updated: {key} {timestamp:.6f} -->"


def _timestamp_key(line: str) -> str | None:
    match = _FACT_TIMESTAMP.fullmatch(line)
    return match[1] if match else None


def _style_preferences(sentence: str) -> str:
    sentence = sentence.casefold()
    if not _STYLE_REQUEST.search(sentence):
        return ""
    traits = [label for pattern, label in _STYLE_TRAITS if re.search(pattern, sentence)]
    bullets = re.search(r"\b\d+ bullet(?:s)?\b", sentence)
    if bullets:
        traits.append(bullets.group())
    elif re.search(r"\bbullet(?:s)?\b", sentence):
        traits.append("dùng bullet")
    return ", ".join(traits)


def _value_for(field_name: str, value: str) -> str:
    if field_name == "profession" and re.match(r"^(?:việc|bài|thế nào)\b", value, re.IGNORECASE):
        return ""
    if field_name == "location" and re.search(r"\b(?:đi họp|công tác|du lịch|vài hôm)\b", value, re.IGNORECASE):
        return ""
    if field_name == "interests":
        if re.match(r"^(?:kiểu|cách|thế này|câu trả lời|(?:style|phong cách) trả lời)\b", value, re.IGNORECASE):
            return ""
        value = re.split(r"[,]?\s+và\s+cách\s+(?:giải thích|trình bày|trả lời)\b", value, maxsplit=1, flags=re.IGNORECASE)[0]
    value = re.split(
        r"\s+(?:chứ|dù|trong giai đoạn|để|cho (?:một|công ty|nhóm|team|startup)|"
        r"mỗi ngày|từ (?:tuần|tháng|năm)|như cũ|nữa)\b",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" \t.,;:!?")
    if len(value) > 100 or re.match(r"^(?:đó|đây|đâu|gì|ở|việc|này|kia)\b", value, re.IGNORECASE):
        return ""
    return value


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract explicit, stable assertions about the speaker."""
    return profile_updates_at_confidence(message, 1.0)


def profile_updates_at_confidence(message: str, minimum: float) -> dict[str, str]:
    """Keep the latest eligible candidate for each field."""
    return {
        key: value
        for key, value, confidence in _profile_candidates(message)
        if confidence >= minimum
    }


def _profile_candidates(message: str) -> Iterator[tuple[str, str, float]]:
    for sentence in split_sentences(message):
        lower = sentence.casefold()
        if _QUESTION.search(lower) or re.match(r"^(?:tạm thời|nếu|hôm nay|chiều nay|tuần này)\b", lower):
            continue
        if re.search(r"\b(?:chỉ là câu đùa|mình đùa|tôi đùa|hay là|giả sử|đi công tác)\b", lower):
            continue
        style = _style_preferences(sentence)
        if style:
            yield "response_style", style, 1.0

        # An explicit move or current role takes precedence over a negated or
        # reported older role in another clause of the same sentence.
        for clause in _CLAUSE.split(sentence):
            clause = re.sub(
                rf"^(?:(?:giờ|bây giờ|hiện tại|dài hạn|{_PERSON} nói|"
                rf"từ (?:hôm nay|tuần này|tháng này)|bạn nhớ là)\s+)+",
                "",
                clause,
                flags=re.IGNORECASE,
            )
            tentative = _TENTATIVE.match(clause)
            if tentative:
                subject = tentative[1]
                clause = clause[tentative.end():]
                if subject:
                    clause = f"{subject} {clause}"
            for field_name, pattern in _DECLARATION_PATTERNS.items():
                match = pattern.match(clause)
                if match:
                    value = _value_for(field_name, match[1])
                    if value:
                        yield field_name, value, 0.4 if tentative else 1.0


def _fact_line(key: str, value: str) -> str:
    return f"- **{PROFILE_FIELDS[key]}**: {value}"


def read_fact_lines(text: str) -> dict[str, str]:
    prefixes = {_fact_line(key, ""): key for key in PROFILE_FIELDS}
    facts = {}
    for line in text.splitlines():
        for prefix, key in prefixes.items():
            if line.startswith(prefix):
                facts[key] = line[len(prefix):]
                break
    return facts


def facts_from_messages(messages: list[dict[str, str]]) -> dict[str, str]:
    facts = {}
    for message in messages:
        if message["role"] == "user":
            facts.update(extract_profile_updates(message["content"]))
    return facts


def answer_from_facts(message: str, facts: dict[str, str]) -> str:
    text = normalize_text(message).casefold()
    asks_for_recall = _QUESTION.search(text) or re.search(
        r"\b(?:nhắc lại|nhắc ngắn gọn|tóm tắt (?:ngắn )?về|mô tả)\b", text
    )
    if not asks_for_recall:
        return "Mình đã nhận thông tin."

    requested = [field_name for field_name, pattern in _RECALL_FIELDS.items() if re.search(pattern, text)]
    if not requested:
        if not re.search(r"\b(?:bạn nhớ gì|nhắc lại.*về mình|mô tả.*là ai)\b", text):
            return "Mình chưa có thông tin để trả lời."
        requested = list(PROFILE_FIELDS)

    answers = [f"{PROFILE_FIELDS[key]}: {facts[key]}." for key in requested if facts.get(key)]
    return " ".join(answers) if answers else "Mình chưa có thông tin để trả lời."


def scoped_thread_id(user_id: str, thread_id: str) -> str:
    return json.dumps([user_id, thread_id], ensure_ascii=False)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Carry forward stable facts and a bounded set of short topic excerpts."""
    facts: dict[str, str] = {}
    topics: list[str] = []
    for message in messages:
        content = message["content"]
        if message["role"] == "summary":
            facts.update(read_fact_lines(content))
            topics.extend(line[2:] for line in content.splitlines() if line.startswith("> "))
        elif message["role"] == "user":
            updates = extract_profile_updates(content)
            facts.update(updates)
            excerpt = normalize_text(content)
            if excerpt and not updates and not _QUESTION.search(excerpt.casefold()):
                topic = excerpt[:72].rstrip()
                if len(excerpt) > 72:
                    topic = topic.rsplit(" ", 1)[0] + "…"
                topics.append(topic)
    lines = [_fact_line(key, value) for key, value in facts.items()]
    if max_items > 0:
        lines.extend(f"> {topic}" for topic in list(dict.fromkeys(topics))[-max_items:])
    return "\n".join(lines) or ("Đã nén lịch sử." if messages else "")


@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = thread["messages"]
        messages.append({"role": role, "content": content})
        cut = len(messages) - max(0, self.keep_messages)
        total = estimate_tokens(thread["summary"]) + sum(estimate_tokens(item["content"]) for item in messages)
        if cut > 0 and total > self.threshold_tokens:
            previous = [{"role": "summary", "content": thread["summary"]}] if thread["summary"] else []
            thread["summary"] = summarize_messages([*previous, *messages[:cut]])
            thread["messages"] = messages[cut:]
            thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {**thread, "messages": [item.copy() for item in thread["messages"]]}

    def forget_context(self, thread_id: str) -> None:
        thread = self.state.get(thread_id)
        if thread is not None:
            thread.update(messages=[], summary="")

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return thread["compactions"] if thread else 0
