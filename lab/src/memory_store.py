from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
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


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)



MULTI_VALUE_FIELDS = {"response_style", "interests"}
MULTI_VALUE_LIMIT = 3
MULTI_VALUE_SEP = " | "


@dataclass(frozen=True)
class DecayPolicy:
    """Bonus B2 — memory decay có kiểm soát, xác định (không phụ thuộc giờ hệ thống).

    Thời gian = đồng hồ logic: số lượt user đã nhắn (`tick` mỗi lượt). Mỗi fact lưu
    `t` (lượt cập nhật gần nhất) và `n` (số lần được nhắc lại/xác nhận).

        strength = min(n, max_mentions) * 0.5 ** (age / half_life[field])

    Fact có strength < min_strength bị quên (xoá khỏi `User.md`). half_life <= 0 nghĩa là
    field không bao giờ decay (vd tên). Nhắc lại càng nhiều lần => sống càng lâu.
    """

    half_life_turns: tuple[tuple[str, float], ...] = (
        ("name", 0),
        ("location", 200),
        ("profession", 200),
        ("favorite_drink", 150),
        ("favorite_food", 150),
        ("pet", 150),
        ("response_style", 80),
        ("interests", 60),
    )
    default_half_life: float = 120
    min_strength: float = 0.25
    max_mentions: int = 3

    def half_life(self, key: str) -> float:
        return dict(self.half_life_turns).get(key, self.default_half_life)

    def strength(self, key: str, age: int, mentions: int) -> float:
        half_life = self.half_life(key)
        weight = float(min(max(mentions, 1), self.max_mentions))
        if half_life <= 0:
            return weight
        return weight * 0.5 ** (max(age, 0) / half_life)


DEFAULT_DECAY_POLICY = DecayPolicy()
_META_MARK = "<!-- memory-meta "
_META_LINE_RE = re.compile(r"^<!-- memory-meta (\{.*\}) -->$")


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` profiles.

    Định dạng file: tiêu đề, các dòng `- key: value` (người đọc được) và một dòng comment
    `<!-- memory-meta {...} -->` chứa metadata JSON (clock, lượt cập nhật, số lần nhắc,
    confidence) phục vụ bonus confidence/decay. `decay=None` => không bao giờ quên.
    """

    root_dir: Path
    decay: DecayPolicy | None = None

    def path_for(self, user_id: str) -> Path:
        """Map one user_id to one `User.md` under root_dir.

        - ID chứa `..`, `/`, `\\`, `:` hoặc ký tự điều khiển bị từ chối (ValueError).
        - Tên thư mục = slug dễ đọc + 10 ký tự hash SHA-1 của ID gốc, nên hai ID khác nhau
          (kể cả `an nguyen` vs `an_nguyen`, hay `User1` vs `user1` trên NTFS không phân
          biệt hoa thường) không bao giờ dùng chung file.
        """

        raw = user_id if isinstance(user_id, str) else ""
        if not raw.strip() or ".." in raw or any(ch in raw for ch in "/\\:") or any(ord(ch) < 32 for ch in raw):
            raise ValueError(f"Unsafe user_id: {user_id!r}")
        slug = re.sub(r"[^a-z0-9_-]+", "_", raw.strip().casefold()).strip("_")[:40] or "user"
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
        path = self.root_dir / f"{slug}-{digest}" / "User.md"
        if not path.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError(f"Path escapes root_dir for user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse key-value facts stored in `User.md` (dòng dạng `- key: value`)."""

        facts: dict[str, str] = {}
        for line in self.read_text(user_id).splitlines():
            match = re.match(r"^-\s+([a-z_]+):\s*(.+)$", line.strip())
            if match:
                facts[match.group(1)] = match.group(2).strip()
        return facts

    def read_meta(self, user_id: str) -> dict:
        """Metadata JSON của hồ sơ: {"clock": int, "facts": {key: {"t", "n", "c"}}}."""

        for line in self.read_text(user_id).splitlines():
            match = _META_LINE_RE.match(line.strip())
            if match:
                try:
                    meta = json.loads(match.group(1))
                except json.JSONDecodeError:
                    break
                meta.setdefault("clock", 0)
                meta.setdefault("facts", {})
                return meta
        return {"clock": 0, "facts": {}}

    def _render(self, user_id: str, facts: dict[str, str], meta: dict) -> Path:
        meta["facts"] = {k: v for k, v in meta.get("facts", {}).items() if k in facts}
        lines = [f"# User Profile: {user_id}", ""]
        for key, value in facts.items():
            lines.append(f"- {key}: {value}")
        lines.append("")
        lines.append(_META_MARK + json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + " -->")
        return self.write_text(user_id, "\n".join(lines) + "\n")

    def fact_strength(self, user_id: str, key: str, meta: dict | None = None) -> float:
        """Sức mạnh hiện tại của một fact theo DecayPolicy (inf nếu tắt decay/không có meta)."""

        meta = meta if meta is not None else self.read_meta(user_id)
        entry = meta.get("facts", {}).get(key)
        if self.decay is None or entry is None:
            return float("inf")
        age = int(meta.get("clock", 0)) - int(entry.get("t", 0))
        return self.decay.strength(key, age, int(entry.get("n", 1)))

    def _prune(self, user_id: str, facts: dict[str, str], meta: dict) -> dict[str, str]:
        if self.decay is None:
            return facts
        floor = self.decay.min_strength
        return {k: v for k, v in facts.items() if self.fact_strength(user_id, k, meta) >= floor}

    def tick(self, user_id: str, turns: int = 1) -> None:
        """Tăng đồng hồ logic của user và quên fact đã decay. Không đụng hồ sơ tự do (không có meta)."""

        if _META_MARK not in self.read_text(user_id):
            return
        meta = self.read_meta(user_id)
        meta["clock"] = int(meta.get("clock", 0)) + turns
        self._render(user_id, self._prune(user_id, self.read_facts(user_id), meta), meta)

    def active_facts(self, user_id: str) -> dict[str, str]:
        """Fact còn hiệu lực (chưa decay) — dùng để trả lời và đưa vào prompt."""

        return self._prune(user_id, self.read_facts(user_id), self.read_meta(user_id))

    def prompt_text(self, user_id: str) -> str:
        """Phần hồ sơ thực sự nạp vào prompt: fact còn hiệu lực, không kèm metadata."""

        text = self.read_text(user_id)
        if _META_MARK not in text:
            return text
        lines = [f"# User Profile: {user_id}", ""]
        lines += [f"- {k}: {v}" for k, v in self.active_facts(user_id).items()]
        return "\n".join(lines) + "\n"

    def upsert_facts(
        self, user_id: str, updates: dict[str, str], confidences: dict[str, float] | None = None
    ) -> Path:
        """Merge extracted facts into `User.md` and persist to disk.

        Field đơn trị (tên, nơi ở, nghề...): giá trị mới ghi đè giá trị cũ => correction
        (đếm lại `n = 1`); nhắc lại đúng giá trị cũ => `n += 1` (củng cố, chống decay).
        Field đa trị (style, interests): cộng dồn, bỏ trùng, giữ MULTI_VALUE_LIMIT mục mới nhất.
        """

        facts = self.read_facts(user_id)
        meta = self.read_meta(user_id)
        clock = int(meta.get("clock", 0))
        for key, value in updates.items():
            value = value.strip()
            if not value:
                continue
            entry = dict(meta["facts"].get(key, {}))
            old = facts.get(key)
            if key in MULTI_VALUE_FIELDS and old:
                items = [v for v in old.split(MULTI_VALUE_SEP) if v and v.casefold() != value.casefold()]
                items.append(value)
                facts[key] = MULTI_VALUE_SEP.join(items[-MULTI_VALUE_LIMIT:])
                entry["n"] = int(entry.get("n", 0)) + 1
            else:
                same = old is not None and old.casefold() == value.casefold()
                facts[key] = value
                entry["n"] = int(entry.get("n", 0)) + 1 if same else 1
            entry["t"] = clock
            entry["c"] = round(float((confidences or {}).get(key, 1.0)), 2)
            meta["facts"][key] = entry
        return self._render(user_id, self._prune(user_id, facts, meta), meta)




_INTERROGATIVE_RE = re.compile(
    r"(?<!\w)(?:gì|nào|ở đâu|đi đâu|bao nhiêu|là ai|thế nào|tại sao|vì sao)(?!\w)"
    r"|(?<!\w)(?:không|chưa|nhỉ|hả|chứ)\s*[.!]?\s*$"
)

_REQUEST_RE = re.compile(
    r"^(?:nhắc lại|nhắc giúp|tóm tắt|cho mình biết|cho tôi biết|kể lại|liệt kê|bạn có|bạn biết|bạn thử"
    r"|bạn còn nhớ|hãy nhắc|nếu|lát nữa|sau đó|sang thread)(?!\w)"
    r"|(?<!\w)(?:nhắc lại giúp|nhắc giúp mình|nhắc giúp tôi)(?!\w)"
)

_META_RE = re.compile(r"(?<!\w)(?:hỏi|hỏi lại|sẽ hỏi)(?!\w)")

_REMEMBER_PREFIX_RE = re.compile(
    r"^(?:bạn\s+)?(?:hãy\s+)?(?:nhớ|ghi nhớ|lưu)(?:\s+giúp)?(?:\s+(?:mình|tôi))?\s+(?:là|rằng)\s+",
    re.IGNORECASE,
)
_LEADING_FILLER_RE = re.compile(r"^(?:à|ừ|ok|okay|vâng|dạ|thật ra|thực ra)[,\s:]+", re.IGNORECASE)


def is_question_or_request(sentence: str) -> bool:
    """True nếu câu là câu hỏi, yêu cầu agent nhắc lại, hoặc meta-talk về việc hỏi."""

    text = normalize_text(sentence)
    if not text:
        return False
    if text.rstrip().endswith("?"):
        return True
    low = _LEADING_FILLER_RE.sub("", text.casefold())
    return bool(_INTERROGATIVE_RE.search(low) or _REQUEST_RE.search(low) or _META_RE.search(low))




_LOCATION_NOISE_RE = re.compile(
    r"(?<!\w)(?:không còn ở|không sống ở|không ở|không phải nơi ở|không còn sống|đi họp|bay ra họp|họp"
    r"|công tác|du lịch|ghé qua|đi chơi|lúc đầu|trước đó|trước đây|đã từng|từng ở|ví dụ cũ|đùa)(?!\w)"
)
_PROFESSION_NOISE_RE = re.compile(
    r"(?<!\w)(?:câu đùa|đùa|nói đùa|không phải nghề|không còn làm|không làm|không còn là|không phải là"
    r"|trước đây|hồi trước|lúc đầu|đã từng|từng làm|nghề cũ|thông tin cũ|đừng nói)(?!\w)"
)
_GENERIC_NEGATION_RE = re.compile(r"(?<!\w)(?:không|chẳng|chả|đừng)(?!\w)")


_HEDGE_RE = re.compile(
    r"(?<!\w)(?:hình như|có lẽ|chắc là|có khi|có thể sẽ|biết đâu|dự định|định chuyển|sắp|đang cân nhắc"
    r"|đang nghĩ đến|nghĩ là|không chắc|chưa chắc|tạm thời|chưa quyết)(?!\w)"
)
_EMPHASIS_RE = re.compile(r"(?<!\w)(?:đính chính|chắc chắn|thực ra|thật ra|nhớ là|nhớ giúp)(?!\w)")
HEDGE_PENALTY = 0.35
EMPHASIS_BONUS = 0.1


def sentence_confidence_shift(sentence: str) -> float:
    """Điều chỉnh confidence theo cả câu: -0.35 nếu phỏng đoán, +0.1 nếu nhấn mạnh."""

    low = normalize_text(sentence).casefold()
    shift = 0.0
    if _HEDGE_RE.search(low):
        shift -= HEDGE_PENALTY
    if _EMPHASIS_RE.search(low):
        shift += EMPHASIS_BONUS
    return shift


_LOCATION_CUE_RE = re.compile(
    r"(?<!\w)(?:đang sống ở|sống ở|sống tại|đang ở|hiện ở|vẫn ở|giờ ở|(?:mình|tôi) ở"
    r"|làm việc ở|làm việc tại|chuyển (?:sang|về|ra|vào|đến|tới)(?: sống)?(?: ở)?"
    r"|nơi ở(?: hiện tại)?(?: của (?:mình|tôi))?(?: là| ở)?|từ [^,;]{1,30}? sang)\s+",
    re.IGNORECASE,
)

_LOCATION_FALLBACK_RE = re.compile(r"(?<!\w)(?:sống ở|sống tại)\s+((?:[A-ZÀ-ỸĐ][\w.]*)(?:\s+[A-ZÀ-ỸĐ][\w.]*){0,3})")

_NAME_RE = re.compile(
    r"(?:(?<!\w)tên(?:\s+của)?\s+(?:mình|tôi|em)\s+là|(?<!\w)(?:mình|tôi|em)\s+tên(?:\s+là)?)\s+([^,.;!?]+)",
    re.IGNORECASE,
)
_PROFESSION_EXPLICIT_RE = re.compile(
    r"(?<!\w)(?:nghề(?:\s+nghiệp)?|công việc)(?:\s+(?:hiện tại|hiện|mới|chính))?(?:\s+của\s+(?:mình|tôi))?"
    r"(?:\s+(?:thì|hiện tại|hiện|vẫn|bây giờ|giờ))*\s+là\s+([^,.;!?]+)",
    re.IGNORECASE,
)
_PROFESSION_IMPLICIT_RE = re.compile(
    r"(?<!\w)(?:(?:mình|tôi|em)\s+(?:đang\s+|vẫn\s+|hiện\s+|giờ\s+)?(?:làm(?:\s+nghề)?|là)"
    r"|(?:đang|hiện|vẫn|giờ)\s+làm(?:\s+nghề)?"
    r"|chuyển\s+(?:sang|qua)(?:\s+làm)?(?:\s+nghề)?)\s+([^,.;!?]+)",
    re.IGNORECASE,
)

_ROLE_WORDS_RE = re.compile(
    r"(?<!\w)(?:engineer|developer|dev|manager|scientist|analyst|designer|architect|lead|intern|consultant"
    r"|researcher|tester|admin|administrator|officer|specialist|founder|ceo|cto|pm|qa|devops|mlops|sre"
    r"|kỹ sư|lập trình viên|giáo viên|giảng viên|bác sĩ|y tá|dược sĩ|sinh viên|kế toán|nhân viên|chuyên viên"
    r"|kiểm thử|thiết kế|luật sư|nghiên cứu|quản lý|giám đốc|trưởng nhóm|freelancer|nhà báo|phóng viên"
    r"|kiến trúc sư|thợ|đầu bếp|tài xế|marketing|sale|sales|kinh doanh)(?!\w)",
    re.IGNORECASE,
)
_STYLE_RE = re.compile(
    r"(?:(?<!\w)(?:muốn|thích)\s+(?:bạn\s+)?(?:câu\s+)?trả lời(?:\s+(?:theo|bằng))?"
    r"|(?<!\w)hãy\s+(?:trả lời|giữ câu trả lời)"
    r"|(?<!\w)(?:style|phong cách)(?:\s+trả lời)?(?:\s+(?:cũng|vẫn|nên|là|giữ nguyên|của\s+(?:mình|tôi)))*\s*:?)"
    r"\s+(.+)",
    re.IGNORECASE,
)
_INTEREST_RE = re.compile(
    r"(?:(?<!\w)(?:quan tâm|hứng thú)(?:\s+(?:nhiều|nhất|chủ yếu))?(?:\s+(?:đến|tới|về|với))?"
    r"|(?<!\w)(?:mình|tôi)\s+(?:vẫn\s+|rất\s+|còn\s+|cũng\s+)*thích(?!\s+(?:uống|ăn|cách|kiểu|câu|các câu))"
    r"|(?<!\w)đang\s+học(?:\s+thêm)?(?:\s+về)?)\s+(.+)",
    re.IGNORECASE,
)
_DRINK_RE = re.compile(
    r"(?:(?<!\w)đồ uống yêu thích(?:\s+của\s+(?:mình|tôi))?(?:\s+(?:vẫn|hiện))?\s+là"
    r"|(?<!\w)(?:mình|tôi)\s+(?:vẫn\s+|hay\s+|thường\s+)?(?:thích\s+)?uống)\s+([^,.;!?]+)",
    re.IGNORECASE,
)
_FOOD_RE = re.compile(
    r"(?:(?<!\w)món(?:\s+ăn)? yêu thích(?:\s+của\s+(?:mình|tôi))?(?:\s+(?:vẫn|hiện))?\s+là"
    r"|(?<!\w)(?:mình|tôi)\s+thích ăn(?:\s+nhất)?)\s+([^,.;!?]+)",
    re.IGNORECASE,
)
_PET_RE = re.compile(
    r"(?:(?<!\w)thú cưng(?:\s+của\s+(?:mình|tôi))?\s+là|(?<!\w)(?:mình|tôi)\s+(?:đang\s+)?nuôi(?:\s+(?:một|1))?)\s+([^,.;!?]+)",
    re.IGNORECASE,
)


_VALUE_TAIL_RE = re.compile(
    r"\s+(?:cho|ở|tại|với|vì|để|khi|như cũ|mỗi|nhưng|từ|trong|dù|nữa|nhé|rồi|thôi)(?!\w).*$", re.IGNORECASE
)
_BAD_VALUE_START = {"gì", "nào", "và", "trả", "câu", "mình", "tôi", "của", "như", "thế", "mới", "cũ", "hiện", "này", "đó", "việc", "thêm", "lại"}


def _clean_value(raw: str, cut_tail: bool = True) -> str:
    value = re.sub(r"^(?:là|ở|tại|:)\s+", "", raw.strip(), flags=re.IGNORECASE)
    if cut_tail:
        value = _VALUE_TAIL_RE.sub("", value)
    return value.strip(" .,:;!?\"'")


def _valid_value(value: str, max_words: int = 6) -> bool:
    words = value.split()
    return bool(words) and len(words) <= max_words and words[0].casefold() not in _BAD_VALUE_START


def _extract_location(clause: str) -> tuple[str, float] | None:
    """Trả (địa danh, confidence gốc). Cue mạnh 0.9; "mình ở" 0.8; fallback 0.75; "làm việc ở" 0.6."""

    low = clause.casefold()
    if _LOCATION_NOISE_RE.search(low):
        return None
    known = find_known_locations(clause)
    cues = {m.end(): m.group(0).casefold() for m in _LOCATION_CUE_RE.finditer(normalize_text(clause))}
    picked = [(name, cues[start]) for name, start in known if start in cues]
    if picked:
        name, cue = picked[-1]
        if "làm việc" in cue:
            return name, 0.6
        if re.fullmatch(r"(?:mình|tôi) ở\s+", cue):
            return name, 0.8
        return name, 0.9
    fallback = _LOCATION_FALLBACK_RE.search(clause)
    if fallback:
        candidate = _clean_value(fallback.group(1))
        if _valid_value(candidate, max_words=4):
            return candidate, 0.75
    return None


def _extract_profession(clause: str) -> tuple[str, float] | None:
    """Trả (nghề, confidence gốc). Tường minh "nghề ... là" 0.9; "chuyển sang" 0.85; ngầm định 0.8."""

    if _PROFESSION_NOISE_RE.search(clause.casefold()):
        return None
    explicit = _PROFESSION_EXPLICIT_RE.search(clause)
    if explicit:
        value = _clean_value(explicit.group(1))
        if _valid_value(value):
            return value, 0.9
    for match in _PROFESSION_IMPLICIT_RE.finditer(clause):
        value = _clean_value(match.group(1))
        if _valid_value(value) and _ROLE_WORDS_RE.search(value):
            return value, 0.85 if match.group(0).casefold().startswith("chuyển") else 0.8
    return None


def _extract_name(clause: str) -> str | None:
    match = _NAME_RE.search(clause)
    if not match:
        return None
    value = re.split(r"\s+(?:và|nhưng|còn)\s+", _clean_value(match.group(1), cut_tail=False))[0].strip()

    if value and value[0].isupper() and _valid_value(value, max_words=5):
        return value
    return None


def _last_match(pattern: re.Pattern[str], text: str, cut_tail: bool = True, max_words: int = 6) -> str | None:

    found: str | None = None
    pos = 0
    while (match := pattern.search(text, pos)) is not None:
        value = _clean_value(match.group(1), cut_tail=cut_tail)
        if _valid_value(value, max_words=max_words):
            found = value
        pos = match.start() + 1
    return found


def extract_profile_candidates(message: str, min_confidence: float = 0.0) -> dict[str, tuple[str, float]]:
    """Extract stable profile facts with a confidence score in [0, 1].

    Quy trình:
    1. Tách câu; bỏ câu hỏi / yêu cầu / meta-talk (`is_question_or_request`).
    2. Bỏ tiền tố "bạn nhớ là ..." để lấy phần khẳng định.
    3. Field đơn trị (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng) xét theo từng mệnh đề
       (tách bởi `, ; nhưng chứ dù mặc dù còn`) để mệnh đề phủ định/nhiễu không lẫn vào.
    4. Style/interests xét cả câu (giá trị thường chứa dấu phẩy), lấy match cuối cùng.
    5. Confidence = độ mạnh của cue + `sentence_confidence_shift` (phỏng đoán/nhấn mạnh).
       Chỉ candidate có confidence >= min_confidence mới được giữ (bonus B1).
    Câu sau ghi đè câu trước => correction trong cùng message cũng đúng thứ tự thời gian.
    """

    found: dict[str, tuple[str, float]] = {}

    def offer(key: str, value: str | None, base: float, shift: float) -> None:
        if not value:
            return
        conf = round(min(1.0, max(0.0, base + shift)), 2)
        if conf >= min_confidence:
            found[key] = (value, conf)

    for raw_sentence in split_sentences(message):
        if is_question_or_request(raw_sentence):
            continue
        shift = sentence_confidence_shift(raw_sentence)
        sentence = _REMEMBER_PREFIX_RE.sub("", _LEADING_FILLER_RE.sub("", raw_sentence)).strip()
        if not sentence:
            continue

        clauses = [
            c.strip()
            for c in re.split(r"[,;:]+|(?<!\w)(?:nhưng|chứ|mặc dù|dù|còn)(?!\w)", sentence, flags=re.IGNORECASE)
            if c.strip()
        ]
        for clause in clauses:
            offer("name", _extract_name(clause), 0.95, shift)
            if loc := _extract_location(clause):
                offer("location", loc[0], loc[1], shift)
            if prof := _extract_profession(clause):
                offer("profession", prof[0], prof[1], shift)
            if not _GENERIC_NEGATION_RE.search(clause.casefold()):
                strong = 0.9 if "thích" in clause.casefold() else 0.8
                offer("favorite_drink", _last_match(_DRINK_RE, clause), strong, shift)
                offer("favorite_food", _last_match(_FOOD_RE, clause), strong, shift)
                offer("pet", _last_match(_PET_RE, clause, cut_tail=False), 0.9, shift)

        offer("response_style", _last_match(_STYLE_RE, sentence, cut_tail=False, max_words=25), 0.85, shift)
        if not re.search(r"(?<!\w)(?:không|chẳng|chả)\s+thích(?!\w)", sentence.casefold()):
            interest = _last_match(_INTEREST_RE, sentence, cut_tail=False, max_words=20)
            if interest:
                base = 0.85 if re.search(r"quan tâm|hứng thú", sentence.casefold()) else 0.75
                offer("interests", re.split(r"\s+(?:vì|để|khi)\s+", interest)[0], base, shift)
    return found


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Extract stable profile facts from user assertions, ignoring questions and noise.

    Trả dict field -> value (hợp đồng của đề). `min_confidence` mặc định 0 = giữ mọi fact
    trích được; AdvancedAgent truyền `config.confidence_threshold` (bonus B1).
    """

    return {k: v for k, (v, _) in extract_profile_candidates(message, min_confidence).items()}


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving stable facts."""

    if not messages:
        return ""
    facts: dict[str, str] = {}
    snippets: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        if role == "user":
            facts.update(extract_profile_updates(content))
        short = content if len(content) <= 90 else content[:87].rstrip() + "..."
        snippets.append(f"{role}: {short}")

    parts: list[str] = []
    if facts:
        fact_str = "; ".join(f"{k}={v}" for k, v in facts.items())
        parts.append(f"Facts: {fact_str}")
    if snippets and max_items > 0:
        parts.append("History: " + " | ".join(snippets[-max_items:]))
    return "\n".join(parts)


def _merge_summaries(existing: str, new_messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Merge existing summary with newly compacted messages without losing prior facts."""

    facts: dict[str, str] = {}
    history_items: list[str] = []

    for line in (existing or "").splitlines():
        if line.startswith("Facts: "):
            for pair in line[len("Facts: "):].split("; "):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    facts[k.strip()] = v.strip()
        elif line.startswith("History: "):
            history_items.extend(item.strip() for item in line[len("History: "):].split(" | ") if item.strip())

    fresh = summarize_messages(new_messages, max_items=max_items)
    for line in fresh.splitlines():
        if line.startswith("Facts: "):
            for pair in line[len("Facts: "):].split("; "):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    facts[k.strip()] = v.strip()
        elif line.startswith("History: "):
            history_items.extend(item.strip() for item in line[len("History: "):].split(" | ") if item.strip())

    parts: list[str] = []
    if facts:
        parts.append("Facts: " + "; ".join(f"{k}={v}" for k, v in facts.items()))
    if history_items and max_items > 0:
        parts.append("History: " + " | ".join(history_items[-max_items:]))
    return "\n".join(parts)


@dataclass
class CompactMemoryManager:
    """Compact memory manager keeping recent messages and summarizing older ones."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary = str(thread["summary"])
        total_tokens = estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)
        if total_tokens > self.threshold_tokens and len(messages) > max(0, self.keep_messages):
            if self.keep_messages > 0:
                older = messages[:-self.keep_messages]
                recent = messages[-self.keep_messages:]
            else:
                older = list(messages)
                recent = []
            if older:
                thread["summary"] = _merge_summaries(summary, older)
                thread["messages"] = recent
                thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if thread is None:
            return 0
        return int(thread["compactions"])




FIELD_QUERY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "name": ("tên", "là ai"),
    "location": ("ở đâu", "nơi ở", "sống ở", "đang sống", "đang ở", "còn ở", "hiện ở", "thành phố", "chỗ nào", "địa điểm"),
    "profession": ("nghề", "nghề nghiệp", "làm gì", "công việc"),
    "response_style": ("style", "phong cách", "kiểu trả lời", "cách trả lời", "style trả lời", "xưng hô"),
    "interests": ("quan tâm", "sở thích", "chủ đề", "hứng thú"),
    "favorite_drink": ("uống", "đồ uống"),
    "favorite_food": ("ăn", "món"),
    "pet": ("thú cưng", "nuôi", "con gì", "chó", "mèo"),
}
_SUMMARY_REQUEST_RE = re.compile(r"(?<!\w)(?:nhớ gì|biết gì|hồ sơ|thông tin|tóm tắt|giới thiệu)(?!\w)")


def requested_fields(query: str) -> list[str]:
    """Return profile fields a query asks about (word-boundary keyword match)."""

    low = normalize_text(query).casefold()
    fields = [
        key
        for key, words in FIELD_QUERY_KEYWORDS.items()
        if any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low) for w in words)
    ]
    if not fields and _SUMMARY_REQUEST_RE.search(low):
        return list(FIELD_QUERY_KEYWORDS)
    return fields


def parse_summary_facts(summary: str) -> dict[str, str]:
    """Read the `Facts: k=v; k=v` line produced by `summarize_messages`."""

    facts: dict[str, str] = {}
    for line in (summary or "").splitlines():
        if line.startswith("Facts: "):
            for pair in line[len("Facts: "):].split("; "):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    facts[k.strip()] = v.strip()
    return facts


def format_facts(facts: dict[str, str], fields: list[str]) -> str:
    """Render requested facts as `Label: value; ...` (bỏ field chưa biết)."""

    parts = [
        f"{PROFILE_FIELDS.get(key, key)}: {facts[key].replace(MULTI_VALUE_SEP, '; ')}"
        for key in fields
        if facts.get(key)
    ]
    return " | ".join(parts)
