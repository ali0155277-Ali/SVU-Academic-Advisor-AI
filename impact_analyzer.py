from collections import deque
from dataclasses import dataclass
from difflib import get_close_matches
import re
from typing import Any, Dict, List, Optional, Set, Tuple

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

ROMAN_MAP = {
    "i": "1",
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "v": "5",
    "vi": "6",
}

EMPTY_MARKERS = {
    "",
    "none",
    "null",
    "nil",
    "na",
    "n a",
    "لا يوجد",
    "بدون",
    "بدون متطلب",
    "لا",
}

ARABIC_ORDINALS = [
    ("الحادي عشر", "11"),
    ("الحاديه عشره", "11"),
    ("حادي عشر", "11"),
    ("الثاني عشر", "12"),
    ("الثانيه عشره", "12"),
    ("ثاني عشر", "12"),
    ("الاولي", "1"),
    ("الاول", "1"),
    ("اولي", "1"),
    ("اول", "1"),
    ("الثانيه", "2"),
    ("الثاني", "2"),
    ("التانيه", "2"),
    ("التاني", "2"),
    ("ثانيه", "2"),
    ("ثاني", "2"),
    ("تاني", "2"),
    ("الثالثه", "3"),
    ("الثالث", "3"),
    ("التالته", "3"),
    ("التالت", "3"),
    ("ثالثه", "3"),
    ("ثالث", "3"),
    ("تالت", "3"),
    ("الرابعه", "4"),
    ("الرابع", "4"),
    ("رابعه", "4"),
    ("رابع", "4"),
    ("الخامسه", "5"),
    ("الخامس", "5"),
    ("خامسه", "5"),
    ("خامس", "5"),
    ("السادسه", "6"),
    ("السادس", "6"),
    ("سادسه", "6"),
    ("سادس", "6"),
    ("السابعه", "7"),
    ("السابع", "7"),
    ("سابعه", "7"),
    ("سابع", "7"),
    ("الثامنه", "8"),
    ("الثامن", "8"),
    ("ثامنه", "8"),
    ("ثامن", "8"),
    ("التاسعه", "9"),
    ("التاسع", "9"),
    ("تاسعه", "9"),
    ("تاسع", "9"),
    ("العاشره", "10"),
    ("العاشر", "10"),
    ("عاشره", "10"),
    ("عاشر", "10"),
]

PREREQ_FIELDS = ("prerequisites", "prereqs", "prerequisite", "requires", "pre_req", "pre_requisites")
CONTAINER_KEYS = ("courses", "items", "modules")
PERIOD_WRAPPER_KEYS = ("semester", "term", "level", "year", "academic_year", "grade")


def normalize_text(value: Any) -> str:
    text = str(value or "").translate(ARABIC_DIGITS).lower().strip()
    text = re.sub(r"[\u064b-\u065f\u0670]", "", text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(r"[-_/\\()\[\]:.,]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(ROMAN_MAP.get(token, token) for token in text.split())


def canonical_code(value: Any) -> str:
    norm = normalize_text(value)
    return re.sub(r"[^a-z0-9\u0621-\u064a]+", "", norm)


def _replace_ordinals(text: str) -> str:
    result = text
    for phrase, num in ARABIC_ORDINALS:
        result = re.sub(rf"\b{phrase}\b", num, result)
    return result


def _parse_period_label(raw: Any) -> Tuple[str, Optional[int], Optional[int]]:
    raw_str = str(raw or "").translate(ARABIC_DIGITS).strip()
    compound = re.match(r"^(\d)\s*[-./:]\s*(\d)$", raw_str)
    if compound:
        return ("explicit", int(compound.group(1)), int(compound.group(2)))
    norm = _replace_ordinals(normalize_text(raw_str))
    if not norm:
        return ("none", None, None)
    if re.fullmatch(r"\d{1,2}", norm):
        return ("bare", int(norm), None)
    if "صيف" in norm or "summer" in norm:
        year_m = re.search(r"\b(?:ال)?(?:سنه|مستوي|فرقه|year|level|lvl|yr|y|l)\s*(\d{1,2})\b", norm)
        return ("explicit", int(year_m.group(1)), 3) if year_m else ("summer", None, 3)
    year_m = re.search(r"\b(?:ال)?(?:سنه|مستوي|فرقه|year|level|lvl|yr|y|l)\s*(\d{1,2})\b", norm)
    term_m = re.search(r"\b(?:ال)?(?:فصل(?:\s+الدراسي)?|ترم|semester|sem|term|s|t)\s*(\d{1,2})\b", norm)
    if year_m and term_m:
        return ("explicit", int(year_m.group(1)), int(term_m.group(2)))
    if year_m:
        return ("year_only", int(year_m.group(1)), None)
    if term_m:
        return ("term_only", None, int(term_m.group(1)))
    return ("none", None, None)


def _flat_semester_to_year_term(sem_num: int) -> Tuple[int, int]:
    return ((sem_num - 1) // 2 + 1, (sem_num - 1) % 2 + 1)


def _extract_raw_refs(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = re.split(r"[,;+|&]|\band\b|\bor\b|\s+و\s+", raw)
        cleaned = []
        for part in parts:
            val = part.strip()
            if val and normalize_text(val) not in EMPTY_MARKERS:
                cleaned.append(val)
        return cleaned
    if isinstance(raw, dict):
        for key in ("code", "course_code", "id"):
            val = raw.get(key)
            if isinstance(val, str) and val.strip() and normalize_text(val) not in EMPTY_MARKERS:
                return [val.strip()]
        result: List[str] = []
        for key in ("all", "any", "courses", "items", "codes", "and", "or"):
            if key in raw:
                result.extend(_extract_raw_refs(raw.get(key)))
        return result
    if isinstance(raw, (list, tuple, set)):
        result = []
        for item in raw:
            result.extend(_extract_raw_refs(item))
        return result
    return []


def _to_number(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value or "").translate(ARABIC_DIGITS)
    match = re.search(r"\d+(?:\.\d+)?", text)
    return float(match.group()) if match else 0.0


def _numbers_conflict(q_nums: List[str], lbl_nums: List[str]) -> bool:
    if not q_nums or not lbl_nums:
        return False
    if all(len(n) == 1 for n in lbl_nums) and all(len(n) == 1 for n in q_nums):
        return q_nums != lbl_nums
    return False


def _location_sort_key(loc: Tuple[Optional[int], Optional[int]]) -> Tuple[int, int]:
    y, t = loc
    return (y if y is not None else 99, t if t is not None else 99)


def _format_period(year_num: Optional[int], term_num: Optional[int], category: str = "") -> str:
    year_labels = {
        1: "السنة الأولى",
        2: "السنة الثانية",
        3: "السنة الثالثة",
        4: "السنة الرابعة",
        5: "السنة الخامسة",
        6: "السنة السادسة",
        7: "السنة السابعة",
    }
    term_labels = {
        1: "الترم الأول",
        2: "الترم الثاني",
        3: "الفصل الصيفي",
    }
    if year_num is None and term_num is None:
        if category:
            return f"غير محدد موضعها بالخطة ({category})"
        return "غير محدد موضعها بالخطة"
    if year_num is not None and term_num is None:
        return year_labels.get(year_num, f"السنة {year_num}")
    if year_num is None and term_num is not None:
        return term_labels.get(term_num, f"الترم {term_num}")
    y_text = year_labels.get(year_num, f"السنة {year_num}")
    t_text = term_labels.get(term_num, f"الترم {term_num}")
    return f"{y_text} - {t_text}"


def _has_nested_period_keys(mapping: Dict[str, Any]) -> bool:
    for key in mapping:
        kind, _, _ = _parse_period_label(key)
        if kind != "none":
            return True
    return False


class PlanLocationParser:
    def __init__(self, code_lookup: Dict[str, str]):
        self.code_lookup = code_lookup
        self.global_max_bare = 0
        self.global_max_term_only = 0

    def _scan_globals(self, node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                kind, v1, v2 = _parse_period_label(key)
                is_nested_period = isinstance(value, dict) and _has_nested_period_keys(value)
                if kind == "bare" and v1 is not None and not is_nested_period:
                    if v1 > self.global_max_bare:
                        self.global_max_bare = v1
                if kind == "term_only" and v2 is not None:
                    if v2 > self.global_max_term_only:
                        self.global_max_term_only = v2
                self._scan_globals(value)
        elif isinstance(node, list):
            for item in node:
                self._scan_globals(item)

    def parse(self, plan: Any, courses: Dict[str, Dict[str, Any]], program: Optional[str] = None) -> Dict[str, Tuple[Optional[int], Optional[int]]]:
        self.global_max_bare = 0
        self.global_max_term_only = 0
        self._scan_globals(plan)
        locations: Dict[str, Tuple[Optional[int], Optional[int]]] = {}
        target = plan
        if program and isinstance(plan, dict):
            prog_u = str(program).strip().upper()
            if any(str(k).strip().upper() == prog_u for k in plan):
                shared = {"common", "general", "core", "shared", "all", "عام", "مشترك"}
                target = {k: v for k, v in plan.items() if str(k).strip().upper() == prog_u or str(k).strip().lower() in shared}
        self._walk(target, None, None, locations)
        for code, info in courses.items():
            if code in locations:
                continue
            y_kind, y_val, _ = _parse_period_label(info.get("year") or info.get("level") or info.get("academic_year"))
            t_kind, _, t_val = _parse_period_label(info.get("semester") or info.get("term"))
            y_final = y_val if y_kind in ("year_only", "bare", "explicit") else None
            t_final = t_val if t_kind in ("term_only", "summer", "explicit") else None
            if y_final is None and t_kind == "bare" and t_val is not None:
                y_final, t_final = _flat_semester_to_year_term(t_val) if t_val > 2 else (None, t_val)
            if y_final is not None or t_final is not None:
                locations[code] = (y_final, t_final)
        return locations

    def _record(
        self,
        raw_code: str,
        year_num: Optional[int],
        term_num: Optional[int],
        locations: Dict[str, Tuple[Optional[int], Optional[int]]],
    ) -> None:
        canon = canonical_code(raw_code)
        code = self.code_lookup.get(canon)
        if not code or (year_num is None and term_num is None):
            return
        new_loc = (year_num, term_num)
        if code not in locations or _location_sort_key(new_loc) < _location_sort_key(locations[code]):
            locations[code] = new_loc

    def _walk(
        self,
        node: Any,
        ctx_year: Optional[int],
        ctx_term: Optional[int],
        locations: Dict[str, Tuple[Optional[int], Optional[int]]],
    ) -> None:
        if isinstance(node, str):
            self._record(node, ctx_year, ctx_term, locations)
            return
        if isinstance(node, list):
            sem_numbers = []
            for item in node:
                if isinstance(item, dict):
                    s_kind, s_v1, s_v2 = _parse_period_label(item.get("semester") or item.get("term"))
                    l_kind, _, _ = _parse_period_label(item.get("year") or item.get("level") or item.get("academic_year"))
                    if l_kind == "none" and s_kind in ("bare", "term_only"):
                        val = s_v1 if s_kind == "bare" else s_v2
                        if val is not None:
                            sem_numbers.append(val)
            flat_sem_mode = ctx_year is None and bool(sem_numbers) and max(sem_numbers) > 2
            for item in node:
                if isinstance(item, dict) and any(k in item for k in CONTAINER_KEYS + PERIOD_WRAPPER_KEYS):
                    l_kind, l_v1, _ = _parse_period_label(item.get("year") or item.get("level") or item.get("academic_year"))
                    s_kind, s_v1, s_v2 = _parse_period_label(item.get("semester") or item.get("term"))
                    next_y, next_t = ctx_year, ctx_term
                    if l_kind in ("year_only", "bare", "explicit") and l_v1 is not None:
                        next_y = l_v1
                    if s_kind in ("term_only", "summer", "explicit") and s_v2 is not None:
                        if (s_v2 > 3 or flat_sem_mode) and next_y is None:
                            next_y, next_t = _flat_semester_to_year_term(s_v2)
                        else:
                            next_t = s_v2
                    elif s_kind == "bare" and s_v1 is not None:
                        if (flat_sem_mode or s_v1 > 3) and next_y is None:
                            next_y, next_t = _flat_semester_to_year_term(s_v1)
                        else:
                            next_t = s_v1
                    sub = next((item.get(key) for key in CONTAINER_KEYS if key in item), None)
                    if sub is not None:
                        self._walk(sub, next_y, next_t, locations)
                    else:
                        code = item.get("code") or item.get("course_code")
                        if isinstance(code, str):
                            self._record(code, next_y, next_t, locations)
                else:
                    self._walk(item, ctx_year, ctx_term, locations)
            return
        if isinstance(node, dict):
            code = node.get("code") or node.get("course_code")
            if isinstance(code, str) and not any(k in node for k in CONTAINER_KEYS):
                self._record(code, ctx_year, ctx_term, locations)
                return
            parsed_keys = {k: _parse_period_label(k) for k in node}
            flat_bare_semesters = ctx_year is None and self.global_max_bare >= 7
            flat_term_semesters = ctx_year is None and self.global_max_term_only > 2
            for key, value in node.items():
                kind, v1, v2 = parsed_keys[key]
                next_y, next_t = ctx_year, ctx_term
                if kind == "explicit":
                    next_y, next_t = v1, v2
                elif kind == "summer":
                    next_t = 3
                elif kind == "year_only":
                    next_y, next_t = v1, None
                elif kind == "term_only" and v2 is not None:
                    if v2 > 3 or flat_term_semesters:
                        next_y, next_t = _flat_semester_to_year_term(v2)
                    else:
                        next_y = ctx_year if ctx_year is not None else 1
                        next_t = v2
                elif kind == "bare" and v1 is not None:
                    is_nested_period = isinstance(value, dict) and _has_nested_period_keys(value)
                    if is_nested_period:
                        next_y, next_t = v1, None
                    elif flat_bare_semesters:
                        next_y, next_t = _flat_semester_to_year_term(v1)
                    elif ctx_year is not None:
                        next_y, next_t = ctx_year, v1
                    else:
                        next_y, next_t = v1, None
                self._walk(value, next_y, next_t, locations)


@dataclass(frozen=True)
class BlockedCourse:
    code: str
    name_ar: str
    name_en: str
    credits: float
    category: str
    year_num: Optional[int]
    term_num: Optional[int]
    depth: int
    blocked_by: str
    chain: Tuple[str, ...]


class CourseCatalogAdapter:
    def __init__(self, bylaw: Any):
        self.bylaw = bylaw
        self.courses: Dict[str, Dict[str, Any]] = self._safe_courses()
        self.code_lookup: Dict[str, str] = {canonical_code(c): c for c in self.courses if canonical_code(c)}
        self.name_lookup: Dict[str, List[str]] = self._build_name_lookup()
        self.plan_locations: Dict[str, Tuple[Optional[int], Optional[int]]] = PlanLocationParser(self.code_lookup).parse(
            getattr(self.bylaw, "plan", None),
            self.courses,
        )
        self.reverse_edges: Dict[str, Set[str]] = self._build_reverse_edges()
        self.prereq_links_count: int = sum(len(v) for v in self.reverse_edges.values())
        self.min_hours_courses_count: int = sum(
            1 for info in self.courses.values() if _to_number(info.get("min_passed_hours")) > 0
        )
        self._loc_cache: Dict[Optional[str], Dict[str, Tuple[Optional[int], Optional[int]]]] = {None: self.plan_locations}
        self.available_programs: List[str] = self._detect_programs()

    def _safe_courses(self) -> Dict[str, Dict[str, Any]]:
        raw = getattr(self.bylaw, "courses", None)
        cleaned: Dict[str, Dict[str, Any]] = {}
        if isinstance(raw, dict):
            for code, info in raw.items():
                key = str(code).strip()
                if not key:
                    continue
                cleaned[key] = info if isinstance(info, dict) else {"name_ar": str(info), "name_en": str(info)}
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    key = str(item.get("code") or item.get("course_code") or "").strip()
                    if key:
                        cleaned[key] = item
        return cleaned

    def _labels_for(self, code: str) -> List[str]:
        info = self.courses.get(code, {})
        raw_labels: List[Any] = [
            code,
            info.get("name_ar"),
            info.get("title_ar"),
            info.get("arabic_name"),
            info.get("name_en"),
            info.get("title_en"),
            info.get("english_name"),
            info.get("name"),
            info.get("title"),
            info.get("short_name"),
        ]
        for extra_field in ("aliases", "keywords", "alt_names"):
            extra = info.get(extra_field)
            if isinstance(extra, list):
                raw_labels.extend(extra)
            elif isinstance(extra, str):
                raw_labels.append(extra)
        labels: List[str] = []
        seen: Set[str] = set()
        for item in raw_labels:
            norm = normalize_text(item)
            if norm and norm not in seen:
                seen.add(norm)
                labels.append(norm)
        return labels

    def _build_name_lookup(self) -> Dict[str, List[str]]:
        lookup: Dict[str, List[str]] = {}
        for code in self.courses:
            for lbl in self._labels_for(code):
                lookup.setdefault(lbl, []).append(code)
        return lookup

    def _resolve_ref_code(self, ref: str) -> Optional[str]:
        canon = canonical_code(ref)
        if canon in self.code_lookup:
            return self.code_lookup[canon]
        matches = self.name_lookup.get(normalize_text(ref))
        if matches and len(matches) == 1:
            return matches[0]
        return None

    def _build_reverse_edges(self) -> Dict[str, Set[str]]:
        edges: Dict[str, Set[str]] = {code: set() for code in self.courses}
        for course_code, info in self.courses.items():
            for field in PREREQ_FIELDS:
                for ref in _extract_raw_refs(info.get(field)):
                    prereq_code = self._resolve_ref_code(ref)
                    if prereq_code and prereq_code != course_code:
                        edges.setdefault(prereq_code, set()).add(course_code)
        return edges

    def _detect_programs(self) -> List[str]:
        progs: Set[str] = set()
        raw_p = getattr(self.bylaw, "programs", None)
        if isinstance(raw_p, dict):
            progs.update(str(k).strip().upper() for k in raw_p if str(k).strip())
        for info in self.courses.values():
            cp = info.get("programs")
            if isinstance(cp, dict):
                progs.update(str(k).strip().upper() for k in cp if str(k).strip())
        return sorted(progs)

    def normalize_program(self, program: Optional[str]) -> Optional[str]:
        if not program:
            return None
        p_u = str(program).strip().upper()
        if p_u in self.available_programs:
            return p_u
        raw_p = getattr(self.bylaw, "programs", None)
        p_norm = normalize_text(program)
        if isinstance(raw_p, dict) and p_norm:
            for k, v in raw_p.items():
                names = [v.get("name_ar"), v.get("name_en"), v.get("name")] if isinstance(v, dict) else [v]
                if normalize_text(k) == p_norm or any(normalize_text(n) == p_norm for n in names if n):
                    return str(k).strip().upper()
        return None

    def program_role(self, code: str, program: Optional[str]) -> str:
        if not program:
            return ""
        cp = (self.courses.get(code) or {}).get("programs")
        if isinstance(cp, dict):
            for k, v in cp.items():
                if str(k).strip().upper() == program:
                    rv = str(v or "").strip().upper()
                    return "إجباري" if rv == "R" else ("اختياري" if rv == "E" else rv)
        return ""

    def in_program(self, code: str, program: Optional[str]) -> bool:
        if not program:
            return True
        cp = (self.courses.get(code) or {}).get("programs")
        if isinstance(cp, dict) and cp:
            keys = {str(k).strip().upper() for k in cp}
            return program in keys or bool(keys & {"GENERAL", "COMMON", "ALL"})
        if isinstance(cp, (list, tuple, set)) and cp:
            keys = {str(x).strip().upper() for x in cp}
            return program in keys or bool(keys & {"GENERAL", "COMMON", "ALL"})
        return True

    def locations_for(self, program: Optional[str]) -> Dict[str, Tuple[Optional[int], Optional[int]]]:
        if program not in self._loc_cache:
            self._loc_cache[program] = PlanLocationParser(self.code_lookup).parse(getattr(self.bylaw, "plan", None), self.courses, program=program)
        return self._loc_cache[program]

    def direct_dependents(self, code: str) -> List[str]:
        found: Set[str] = set(self.reverse_edges.get(code, set()))
        if self.prereq_links_count == 0:
            unlocks_fn = getattr(self.bylaw, "unlocks", None)
            if callable(unlocks_fn):
                try:
                    for ref in _extract_raw_refs(unlocks_fn(code)):
                        dep = self._resolve_ref_code(ref)
                        if dep and dep != code:
                            found.add(dep)
                except Exception:
                    pass
        return sorted(found)

    def metadata(self, code: str) -> Tuple[str, str, float, str]:
        info = self.courses.get(code, {})
        name_ar = str(info.get("name_ar") or info.get("title_ar") or info.get("arabic_name") or info.get("name") or code).strip()
        name_en = str(info.get("name_en") or info.get("title_en") or info.get("english_name") or info.get("title") or "").strip()
        credits = _to_number(info.get("credits") or info.get("credit_hours") or info.get("hours"))
        category = str(info.get("category") or "").strip()
        return name_ar, name_en, credits, category

    def resolve_course(self, query: str) -> Tuple[str, Optional[str], List[str]]:
        raw = str(query or "").strip()
        if not raw:
            return ("not_found", None, [])
        resolver = getattr(self.bylaw, "resolve", None)
        if callable(resolver):
            try:
                resolved = resolver(raw)
                if isinstance(resolved, str):
                    hit = self._resolve_ref_code(resolved)
                    if hit:
                        return ("ok", hit, [])
                elif isinstance(resolved, dict):
                    hit = self._resolve_ref_code(str(resolved.get("code") or ""))
                    if hit:
                        return ("ok", hit, [])
            except Exception:
                pass
        canon_q = canonical_code(raw)
        if canon_q in self.code_lookup:
            return ("ok", self.code_lookup[canon_q], [])
        norm_q = normalize_text(raw)
        exact_name_hits = self.name_lookup.get(norm_q)
        if exact_name_hits:
            if len(exact_name_hits) == 1:
                return ("ok", exact_name_hits[0], [])
            return ("ambiguous", None, exact_name_hits[:5])
        q_nums = re.findall(r"\d+", norm_q)
        q_tokens = set(norm_q.split())
        q_alpha = " ".join(t for t in norm_q.split() if not t.isdigit())
        scored: List[Tuple[int, str]] = []
        for code in self.courses:
            best_score = 0
            for lbl in self._labels_for(code):
                lbl_nums = re.findall(r"\d+", lbl)
                if _numbers_conflict(q_nums, lbl_nums):
                    continue
                if norm_q == lbl:
                    best_score = max(best_score, 100)
                elif norm_q in lbl and len(norm_q) >= 3:
                    best_score = max(best_score, 85)
                elif q_alpha and len(q_alpha) >= 3 and q_alpha in lbl and q_nums and q_nums == lbl_nums:
                    best_score = max(best_score, 82)
                elif q_tokens:
                    overlap = len(q_tokens & set(lbl.split()))
                    if overlap > 0:
                        best_score = max(best_score, int((overlap / len(q_tokens)) * 75))
            if best_score >= 60:
                scored.append((best_score, code))
        if scored:
            scored.sort(key=lambda item: (-item[0], item[1]))
            top_score = scored[0][0]
            top_matches = [code for score, code in scored if score == top_score]
            if len(top_matches) == 1:
                return ("ok", top_matches[0], [])
            return ("ambiguous", None, [code for _, code in scored[:5]])
        close = get_close_matches(norm_q, list(self.name_lookup.keys()), n=5, cutoff=0.55)
        suggestions: List[str] = []
        for label in close:
            for code in self.name_lookup.get(label, []):
                if code not in suggestions:
                    suggestions.append(code)
        return ("not_found", None, suggestions[:5])


class FailedCourseImpactAnalyzer:
    def __init__(self, bylaw: Any, faculty_name: str = ""):
        self.adapter = CourseCatalogAdapter(bylaw)
        self.faculty_name = faculty_name
        self.rules = getattr(bylaw, "rules", {})

    def _is_full_year_system(self) -> bool:
        if not isinstance(self.rules, dict):
            return False
        text = normalize_text(self.rules)
        return any(k in text for k in ("نظام العام الكامل", "full year", "لا ينقل الطالب", "عام كامل"))

    def _extract_level_thresholds(self) -> List[Dict[str, int]]:
        if not isinstance(self.rules, dict):
            return []
        raw_levels = self.rules.get("levels")
        if not isinstance(raw_levels, list):
            return []
        thresholds: List[Dict[str, int]] = []
        for entry in raw_levels:
            if not isinstance(entry, dict):
                continue
            lvl = int(_to_number(entry.get("level")))
            min_p = int(_to_number(entry.get("min_passed")))
            if lvl > 0 and min_p > 0:
                thresholds.append({"level": lvl, "min_passed": min_p})
        thresholds.sort(key=lambda x: (x["level"], x["min_passed"]))
        return thresholds

    def _brief(self, code: str, program: Optional[str] = None) -> Dict[str, Any]:
        name_ar, name_en, credits, category = self.adapter.metadata(code)
        year_num, term_num = self.adapter.locations_for(program).get(code, (None, None))
        return {
            "code": code,
            "name_ar": name_ar,
            "name_en": name_en,
            "credits": credits,
            "category": category,
            "period": _format_period(year_num, term_num, category),
        }

    def analyze(self, course_query: str, program: Optional[str] = None) -> Dict[str, Any]:
        prog = self.adapter.normalize_program(program)
        locs = self.adapter.locations_for(prog)
        status, root_code, candidates = self.adapter.resolve_course(course_query)
        if status != "ok" or not root_code:
            return {
                "status": status,
                "faculty": self.faculty_name,
                "program": prog,
                "available_programs": self.adapter.available_programs,
                "query": course_query,
                "suggestions": [self._brief(c, prog) for c in candidates],
                "total_courses": len(self.adapter.courses),
                "prereq_links_count": self.adapter.prereq_links_count,
                "level_thresholds": self._extract_level_thresholds(),
            }
        visited: Set[str] = {root_code}
        queue: deque[Tuple[str, int, Tuple[str, ...]]] = deque([(root_code, 0, (root_code,))])
        blocked: List[BlockedCourse] = []
        while queue:
            current, depth, chain = queue.popleft()
            for nxt in self.adapter.direct_dependents(current):
                if nxt in visited:
                    continue
                if prog and not self.adapter.in_program(nxt, prog):
                    continue
                visited.add(nxt)
                next_chain = chain + (nxt,)
                year_num, term_num = locs.get(nxt, (None, None))
                name_ar, name_en, credits, category = self.adapter.metadata(nxt)
                blocked.append(
                    BlockedCourse(
                        code=nxt,
                        name_ar=name_ar,
                        name_en=name_en,
                        credits=credits,
                        category=category,
                        year_num=year_num,
                        term_num=term_num,
                        depth=depth + 1,
                        blocked_by=current,
                        chain=next_chain,
                    )
                )
                queue.append((nxt, depth + 1, next_chain))
        blocked.sort(key=lambda c: (*_location_sort_key((c.year_num, c.term_num)), c.depth, c.code))
        roadmap: Dict[str, List[Dict[str, Any]]] = {}
        for item in blocked:
            period_key = _format_period(item.year_num, item.term_num, item.category)
            roadmap.setdefault(period_key, []).append(
                {
                    "code": item.code,
                    "name_ar": item.name_ar,
                    "name_en": item.name_en,
                    "credits": item.credits,
                    "category": item.category,
                    "impact_type": "مباشر" if item.depth == 1 else "غير مباشر (تسلسلي)",
                    "course_type": self.adapter.program_role(item.code, prog),
                    "blocked_by": item.blocked_by,
                    "chain": list(item.chain),
                    "chain_text": " -> ".join(item.chain),
                }
            )
        has_prereq_data = self.adapter.prereq_links_count > 0
        return {
            "status": "ok",
            "faculty": self.faculty_name,
            "program": prog,
            "available_programs": self.adapter.available_programs,
            "root_in_program": self.adapter.in_program(root_code, prog),
            "failed_course": self._brief(root_code, prog),
            "full_year_system": self._is_full_year_system(),
            "prerequisites_data_available": has_prereq_data,
            "data_warning": "" if has_prereq_data else "no_prereq_links_in_bylaw",
            "prereq_links_count": self.adapter.prereq_links_count,
            "min_hours_courses_count": self.adapter.min_hours_courses_count,
            "level_thresholds": self._extract_level_thresholds(),
            "total_blocked": len(blocked) if has_prereq_data else None,
            "direct_count": sum(1 for c in blocked if c.depth == 1) if has_prereq_data else None,
            "indirect_count": sum(1 for c in blocked if c.depth > 1) if has_prereq_data else None,
            "roadmap": roadmap,
        }

    def format_roadmap(self, result: Dict[str, Any]) -> str:
        status = result.get("status")
        if status == "ambiguous":
            lines = [f"الاسم «{result.get('query', '')}» يطابق أكثر من مادة في لائحة {self.faculty_name}، حدد المقصودة:"]
            for s in result.get("suggestions") or []:
                lines.append(f"- {s['name_ar']} ({s['code']}) - {s['period']}")
            return "\n".join(lines)
        if status != "ok":
            lines = [f"لم أجد المادة «{result.get('query', '')}» في لائحة {self.faculty_name}."]
            suggs = result.get("suggestions") or []
            if suggs:
                lines.append("أقرب مواد مطابقة في اللائحة:")
                for s in suggs:
                    lines.append(f"- {s['name_ar']} ({s['code']}) - {s['period']}")
            return "\n".join(lines)
        fc = result["failed_course"]
        has_prereq_data = result.get("prerequisites_data_available", result.get("prereq_links_count", 0) > 0)
        lines = [
            f"تأثير الرسوب في: {fc['name_ar']} ({fc['code']}) - {fc['period']}",
            f"الكلية: {result['faculty']}",
        ]
        if result.get("program"):
            lines.append(f"التخصص/البرنامج: {result['program']}")
            if not result.get("root_in_program", True):
                lines.append(f"تنبيه تخصص: المادة ({fc['code']}) غير مدرجة ضمن تخصص {result['program']} في بيانات اللائحة.")
        if has_prereq_data:
            lines.append(
                f"إجمالي المواد المقفولة حتى التخرج: {result['total_blocked']} (مباشر: {result['direct_count']} | تسلسلي: {result['indirect_count']})"
            )
        else:
            lines.append("حالة روابط المتطلبات السابقة: غير متوفرة في ملف اللائحة الرقمي الحالي (لا يمكن حصر المواد المقفولة آلياً).")
        if result.get("full_year_system"):
            lines.append("تنبيه لائحة: الكلية تتبع نظام العام الكامل، والرسوب قد يمنع الترحيل للفرقة الأعلى حسب قواعد اللائحة.")
        roadmap = result.get("roadmap") or {}
        if not roadmap:
            if not has_prereq_data:
                lines.append(
                    "تحذير مهم: يُمنع الجزم بعدم وجود مقررات مقفولة أو بأن المقررات اللاحقة بلا متطلب سابق؛ "
                    "يجب توجيه الطالب لمراجعة اللائحة الرسمية أو شؤون الطلاب بالكلية للتأكد من المواد المقفولة."
                )
            else:
                lines.append("بناءً على بيانات اللائحة الحالية، هذه المادة لا تغلق أي مقررات أخرى بعدها.")
        else:
            for period, items in roadmap.items():
                lines.append("")
                lines.append(period)
                for item in items:
                    role_tag = f" ({item['course_type']})" if item.get("course_type") else ""
                    lines.append(f"- {item['name_ar']} ({item['code']}){role_tag} [{item['impact_type']}] | المسار: {item['chain_text']}")
        if fc.get("credits", 0) > 0 and result.get("min_hours_courses_count", 0) > 0:
            lines.append("")
            lines.append(
                f"ملاحظة ساعات: وزن المادة {fc['credits']}، وتوجد {result['min_hours_courses_count']} مقررات في اللائحة تشترط حداً أدنى من الساعات المجتازة."
            )
        thresholds = result.get("level_thresholds") or []
        if thresholds:
            summary = " | ".join(f"المستوى {t['level']}: {t['min_passed']}" for t in thresholds)
            lines.append(f"تنبيه ترحيل مستويات (min_passed باللائحة): {summary}")
        return "\n".join(lines)

    def get_study_plan_table(
        self,
        year: Optional[int] = None,
        term: Optional[int] = None,
        program: Optional[str] = None,
    ) -> Dict[str, Any]:
        prog = self.adapter.normalize_program(program)
        raw_plan = getattr(self.adapter.bylaw, "plan", None)
        plan_progs = []
        if isinstance(raw_plan, dict):
            shared = {"common", "general", "core", "shared", "all", "عام", "مشترك"}
            plan_progs = [str(k).strip().upper() for k in raw_plan if str(k).strip().lower() not in shared]
        if not prog and plan_progs == ["GENERAL"]:
            prog = "GENERAL"

        locs = self.adapter.locations_for(prog)
        if not locs:
            return {
                "status": "no_plan",
                "faculty": self.faculty_name,
                "program": prog,
                "available_programs": plan_progs or self.adapter.available_programs,
                "table_markdown": f"لا توجد خطة دراسية مسجلة لـ {self.faculty_name}.",
            }

        grouped: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
        for code, (y_num, t_num) in locs.items():
            if y_num is None or t_num is None:
                continue
            if year is not None and y_num != int(year):
                continue
            if term is not None and t_num != int(term):
                continue
            name_ar, name_en, credits, _ = self.adapter.metadata(code)
            role = self.adapter.program_role(code, prog) or "عام"
            grouped.setdefault((y_num, t_num), []).append({
                "code": code,
                "name": name_ar or name_en or code,
                "credits": credits,
                "role": role,
            })

        if not grouped:
            avail_years = sorted({y for y, _ in locs.values() if y is not None})
            return {
                "status": "not_found",
                "faculty": self.faculty_name,
                "program": prog,
                "available_years": avail_years,
                "available_programs": plan_progs or self.adapter.available_programs,
                "table_markdown": f"لم يتم العثور على مواد مطابقة في {self.faculty_name}. السنوات المتاحة: {avail_years}.",
            }

        year_names = {1: "السنة الأولى", 2: "السنة الثانية", 3: "السنة الثالثة", 4: "السنة الرابعة", 5: "السنة الخامسة", 6: "السنة السادسة"}
        term_names = {1: "الترم الأول", 2: "الترم الثاني", 3: "الترم الصيفي"}
        lines = [f"### الخطة الدراسية — {self.faculty_name}" + (f" ({prog})" if prog else "")]
        if not prog and len(plan_progs) > 1:
            lines.append(f"> **ملحوظة:** الكلية بها تخصصات متعددة ({', '.join(plan_progs)}). تم عرض المواد المشتركة/المتاحة؛ حدد تخصصك لعرض خطتك بدقة.")

        total_courses, total_credits = 0, 0.0
        for (y_num, t_num) in sorted(grouped.keys()):
            items = sorted(grouped[(y_num, t_num)], key=lambda x: x["code"])
            y_lbl = year_names.get(y_num, f"السنة {y_num}")
            t_lbl = term_names.get(t_num, f"الترم {t_num}")
            lines.append(f"\n#### {y_lbl} - {t_lbl}")
            lines.append("| الكود | اسم المقرر | الساعات | النوع |")
            lines.append("| :--- | :--- | :---: | :---: |")
            t_cr = 0.0
            for it in items:
                cr = it["credits"]
                cr_num = _to_number(cr)
                t_cr += cr_num
                cr_str = f"{cr_num:g}" if cr_num > 0 else "-"
                lines.append(f"| `{it['code']}` | {it['name']} | {cr_str} | {it['role']} |")
            lines.append(f"**الإجمالي:** {len(items)} مقرر — {t_cr:g} ساعة معتمدة")
            total_courses += len(items)
            total_credits += t_cr

        return {
            "status": "ok",
            "faculty": self.faculty_name,
            "program": prog,
            "total_courses": total_courses,
            "total_credits": total_credits,
            "table_markdown": "\n".join(lines),
        }

