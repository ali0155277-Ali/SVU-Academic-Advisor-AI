"""القلب الثابت للمرشد الأكاديمي: البيانات، الـ Knowledge Graph، محرك القواعد، والبحث.
يدعم تعدد الكليات واللوائح مع العزل التام لكل كلية.
"""
import json
import math
import os
import re
from collections import Counter, defaultdict

import networkx as nx

PROGRAMS = ["CS", "IT", "IS", "AI"]
PROGRAM_AR = {"CS": "علوم الحاسب", "IT": "تكنولوجيا المعلومات", "IS": "نظم المعلومات", "AI": "الذكاء الاصطناعي"}

EN_KEYWORDS = {
    0: "vision mission faculty", 1: "objectives goals faculty", 2: "departments programs fields", 3: "degree bachelor awarded",
    4: "admission requirements", 5: "credit hours study system levels freshman sophomore junior senior specialization department",
    6: "teaching language", 7: "semester summer calendar graduation rounds weeks",
    8: "registration register minimum maximum credit hours load add drop", 9: "withdrawal withdraw course",
    10: "academic advisor advising", 11: "attendance absence deprivation final exam missed incomplete excuse",
    12: "interruption suspend enrollment", 13: "dismissal expelled years", 14: "exams marks distribution coursework practical oral final project training",
    15: "grades points GPA CGPA calculation honors passing overall grade", 16: "failing fail repeat retake course",
    17: "academic record warning incomplete IC IP", 18: "academic probation observation low GPA improve", 19: "absence warning percentage",
    20: "summer course fees regulations", 21: "auditing listener students", 22: "applicability bylaw", 23: "course code numbering",
    25: "graduation requirements 144 credit hours elective required project training human rights",
}

FOUNDATIONS = {
    "CS": ["CS141", "CS241", "CS211", "CS242", "CS291", "MA112"],
    "IT": ["CS121", "IT231", "EE101", "EE201", "PH201"],
    "IS": ["IS211", "IS212", "IS221", "CS141"],
    "AI": ["MA111", "MA113", "MA121", "MA222", "MA112", "MA231"],
}


def normalize(text):
    """توحيد العربي (همزات، تاء مربوطة، ياء، أرقام، تشكيل) وتصغير الإنجليزي."""
    text = (text or "").lower()
    text = re.sub(r"[ً-ْـ]", "", text)
    text = text.translate(str.maketrans("أإآىة٠١٢٣٤٥٦٧٨٩", "اااي" "ه0123456789"))
    text = re.sub(r"[^\w\s.+-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


STOP = set(
    "ما ماذا ايه هو هي في من علي عن الي هل مع او و ان لو انا انت ده دي اللي عايز عاوز ازاي كام "
    "the what which is are in of to and for a an i".split()
)


def tokens(text):
    out = []
    for w in normalize(text).split():
        w = w.strip(".-+")
        if len(w) > 3 and w[0] in "وبف" and w[1:3] == "ال":
            w = w[1:]
        if len(w) > 3 and w.startswith("ال"):
            w = w[2:]
        elif len(w) > 3 and w.startswith("لل"):
            w = w[2:]
        if len(w) > 1 and w not in STOP:
            out.append(w)
    return out


class Bylaw:
    def __init__(self, data_path="svu_fci_bylaw_2019.json", text_path="bylaw_ar.md", config_path=None):
        with open(data_path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = {}

        self.config = {}
        auto_cfg = config_path or os.path.join(os.path.dirname(os.path.abspath(data_path)), "prompt_config.json")
        if os.path.exists(auto_cfg):
            with open(auto_cfg, encoding="utf-8") as f:
                loaded_cfg = json.load(f)
                if isinstance(loaded_cfg, dict):
                    self.config = loaded_cfg

        raw_src = data.get("source")
        src = raw_src if isinstance(raw_src, dict) else {}
        folder_id = os.path.basename(os.path.dirname(os.path.abspath(data_path)))
        default_fid = folder_id if folder_id.startswith(("svnu_", "svu_")) else "svnu_fci"

        self.faculty_id = self.config.get("faculty_id") or src.get("faculty_id") or default_fid
        self.faculty_name_ar = self.config.get("name_ar") or src.get("name_ar") or (raw_src if isinstance(raw_src, str) else "كلية الحاسبات والذكاء الاصطناعي")
        self.faculty_name_en = self.config.get("name_en") or src.get("name_en") or self.faculty_id
        self.system_type = self.config.get("system_type") or src.get("system_type") or "credit_hours"

        self.rules = data.get("rules") if isinstance(data.get("rules"), dict) else {}
        self.plan = data.get("suggested_plan") if isinstance(data.get("suggested_plan"), dict) else {"common": {}}
        self.issues = data.get("open_issues") if isinstance(data.get("open_issues"), list) else []

        self.courses = {}
        raw_courses = data.get("courses") or []
        items_iter = raw_courses.values() if isinstance(raw_courses, dict) else raw_courses
        for idx, c in enumerate(items_iter):
            if not isinstance(c, dict):
                continue
            code = str(c.get("code") or f"CRS{idx}").strip().upper()
            c = dict(c)
            c["code"] = code

            raw_p = c.get("programs")
            if isinstance(raw_p, list):
                c["programs"] = {str(p): "R" for p in raw_p if p}
            elif isinstance(raw_p, str):
                c["programs"] = {raw_p: "R"} if raw_p else {}
            elif not isinstance(raw_p, dict):
                c["programs"] = {}

            raw_pre = c.get("prerequisites")
            if isinstance(raw_pre, str):
                c["prerequisites"] = [raw_pre.strip().upper()] if raw_pre.strip() and raw_pre.strip() != "لا يوجد" else []
            elif isinstance(raw_pre, list):
                c["prerequisites"] = [str(x).strip().upper() for x in raw_pre if x]
            else:
                c["prerequisites"] = []

            self.courses[code] = c

        cfg_progs = self.config.get("programs")
        if isinstance(cfg_progs, dict) and cfg_progs:
            self.programs = {str(k): str(v) for k, v in cfg_progs.items()}
        elif isinstance(cfg_progs, list) and cfg_progs:
            self.programs = {}
            for item in cfg_progs:
                if isinstance(item, dict) and item.get("code"):
                    self.programs[str(item["code"])] = str(item.get("name_ar") or item.get("name") or item["code"])
                elif isinstance(item, str):
                    self.programs[item] = item
        elif self.faculty_id == "svnu_fci":
            self.programs = dict(PROGRAM_AR)
        else:
            inferred = {p: p for c in self.courses.values() for p in (c.get("programs") or {})}
            self.programs = inferred or {"GENERAL": "البرنامج العام"}

        raw_found = self.config.get("foundations")
        if isinstance(raw_found, dict) and raw_found:
            self.foundations = raw_found
        elif self.faculty_id == "svnu_fci":
            self.foundations = dict(FOUNDATIONS)
        else:
            self.foundations = {}

        raw_kw = self.config.get("en_keywords")
        if isinstance(raw_kw, dict) and raw_kw:
            self.en_keywords = {int(k): str(v) for k, v in raw_kw.items() if str(k).isdigit()}
        elif self.faculty_id == "svnu_fci":
            self.en_keywords = dict(EN_KEYWORDS)
        else:
            self.en_keywords = {}

        self.bylaw_index = self.config.get("bylaw_index") if isinstance(self.config.get("bylaw_index"), dict) else {}
        self.articles = self._load_articles(text_path)
        self.graph = self._build_graph()
        self._names = self._name_index()

    @staticmethod
    def _load_articles(path):
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        out = []
        for block in re.split(r"(?m)^## ", raw)[1:]:
            if "\n" not in block:
                continue
            head, body = block.split("\n", 1)
            parts = head.split("|")
            if len(parts) >= 3:
                m_num = re.search(r"\d+", parts[0])
                m_pg = re.search(r"\d+", parts[-1])
                num = int(m_num.group(0)) if m_num else 0
                pg = int(m_pg.group(0)) if m_pg else 1
                title = " - ".join(parts[1:-1]).strip()
            else:
                num, title, pg = 0, head.strip(), 1
            out.append({"id": f"A{len(out)}", "article": num, "title": title, "page": pg, "text": body.strip()})
        return out

    def _build_graph(self):
        g = nx.MultiDiGraph()
        for p, pname in self.programs.items():
            g.add_node(p, kind="program", name=pname)
        for code, c in self.courses.items():
            g.add_node(code, kind="course", name=c.get("name_en") or c.get("name_ar") or code)
        for code, c in self.courses.items():
            for q in c.get("prerequisites") or []:
                if q in self.courses:
                    g.add_edge(code, q, key="REQUIRES")
            for p, t in (c.get("programs") or {}).items():
                if not g.has_node(p):
                    g.add_node(p, kind="program", name=self.programs.get(p, p))
                g.add_edge(code, p, key="REQUIRED_IN" if t == "R" else "ELECTIVE_IN")
        for a in self.articles:
            g.add_node(a["id"], kind="article", name=a["title"], number=a["article"])
        return g

    def prerequisites(self, code):
        if not self.graph.has_node(code):
            return []
        return [v for _, v, k in self.graph.out_edges(code, keys=True) if k == "REQUIRES"]

    def prerequisite_chain(self, code):
        seen, stack = [], list(self.prerequisites(code))
        while stack:
            x = stack.pop(0)
            if x not in seen:
                seen.append(x)
                stack += self.prerequisites(x)
        return seen

    def unlocks(self, code, program=None, transitive=True):
        if not self.graph.has_node(code):
            return []
        seen, stack = [], [code]
        while stack:
            x = stack.pop(0)
            for u, _, k in self.graph.in_edges(x, keys=True):
                if k == "REQUIRES" and u not in seen and (program is None or program in (self.courses[u].get("programs") or {})):
                    seen.append(u)
                    if transitive:
                        stack.append(u)
        return seen

    def _name_index(self):
        idx = {}
        for code, c in self.courses.items():
            for n in (c.get("name_en", ""), c.get("name_ar", "")):
                norm = normalize(n)
                if norm:
                    idx.setdefault(norm, []).append(code)
        return idx

    def resolve(self, query):
        q = normalize(query)
        compact = q.replace(" ", "").replace("-", "").upper()
        if compact in self.courses:
            return [compact]
        if q in self._names:
            return self._names[q]
        hits = [c for name, codes in self._names.items() if q and q in name for c in codes]
        if hits:
            return hits[:8]
        qt = set(tokens(q))
        scored = []
        for name, codes in self._names.items():
            nt = set(tokens(name))
            score = len(qt & nt) / max(len(qt | nt), 1)
            if score >= 0.5:
                scored += [(score, c) for c in codes]
        return [c for _, c in sorted(scored, reverse=True)[:8]]

    def warnings_for(self, code):
        return [i["detail"] for i in self.issues if isinstance(i, dict) and re.search(rf"\b{re.escape(code)}\b", str(i.get("detail", "")))]

    def course_info(self, query):
        codes = self.resolve(query)
        if not codes:
            return {"error": f"لا يوجد مقرر مطابق: {query}"}
        if len(codes) > 1:
            return {"ambiguous": [{"code": c, "name": self.courses[c].get("name_en") or self.courses[c].get("name_ar", c)} for c in codes]}
        c = self.courses[codes[0]]
        return {
            "code": c["code"],
            "name_en": c.get("name_en", c["code"]),
            "name_ar": c.get("name_ar", c["code"]),
            "credits": c.get("credits", 0),
            "programs": {p: ("إجباري" if t == "R" else "اختياري") for p, t in (c.get("programs") or {}).items()},
            "prerequisites": c.get("prerequisites") or [],
            "prerequisite_chain": self.prerequisite_chain(c["code"]),
            "min_passed_hours": c.get("min_passed_hours"),
            "unlocks": self.unlocks(c["code"]),
            "hours": c.get("hours_by_program") or {},
            "content": c.get("description") or "",
            "bylaw_conflicts": self.warnings_for(c["code"]),
        }


class Student:
    def __init__(self, program=None, attempts=None):
        self.program = program
        self.attempts = attempts or []


def _grade_rows(rules_dict):
    raw = rules_dict.get("grades")
    if isinstance(raw, list):
        return [g for g in raw if isinstance(g, dict) and "letter" in g]
    if isinstance(raw, dict):
        out = []
        for k, v in raw.items():
            if isinstance(v, dict):
                row = dict(v)
                row.setdefault("letter", k)
                out.append(row)
        return out
    return []


class Rules:
    def __init__(self, bylaw, repeat_policy="latest"):
        self.b = bylaw
        self.repeat_policy = repeat_policy
        self.points = {
            g["letter"]: float(g["points"])
            for g in _grade_rows(bylaw.rules)
            if g.get("points") is not None
        }

    def letter(self, grade):
        s = str(grade).strip().upper().replace("−", "-").replace("٪", "%")
        if s in self.points or s in ("W", "IC", "IP"):
            return s
        try:
            pct = float(s.rstrip("%"))
        except ValueError:
            raise ValueError(f"تقدير غير معروف: {grade}")
        if not 0 <= pct <= 100:
            raise ValueError(f"النسبة خارج المدى: {grade}")
        grades_list = sorted(
            _grade_rows(self.b.rules),
            key=lambda x: float(x.get("min_percent") if x.get("min_percent") is not None else x.get("min", 0)),
            reverse=True,
        )
        for g in grades_list:
            mn = float(g.get("min_percent") if g.get("min_percent") is not None else g.get("min", 0))
            if pct >= mn:
                return g["letter"]
        return "F"

    def overall(self, gpa):
        raw_og = self.b.rules.get("overall_grades")
        og_list = sorted(
            [x for x in (raw_og if isinstance(raw_og, list) else []) if isinstance(x, dict)],
            key=lambda x: float(x.get("min_cgpa", 0)),
            reverse=True,
        )
        for x in og_list:
            if gpa >= float(x.get("min_cgpa", 0)):
                return {"letter": x.get("letter", "-"), "label": x.get("label", "-")}
        return {"letter": "-", "label": "غير محدد"}

    def _history(self, attempts):
        failed, rows = set(), []
        if all(a.get("term") is not None for a in attempts):
            attempts = sorted(attempts, key=lambda a: a["term"])
        for a in attempts:
            code = str(a["code"]).replace(" ", "").upper()
            if code not in self.b.courses:
                raise ValueError(f"كود مقرر غير موجود في اللائحة: {a['code']}")
            letter = self.letter(a["grade"])
            if letter in ("W", "IC", "IP"):
                continue
            if code in failed and "D+" in self.points and self.points.get(letter, 0) > self.points["D+"]:
                letter = "D+"
            if letter == "F":
                failed.add(code)
            rows.append({
                "code": code,
                "letter": letter,
                "points": self.points.get(letter, 0.0),
                "credits": float(self.b.courses[code].get("credits") or 0),
                "term": a.get("term"),
            })
        return rows

    def _counted(self, rows):
        if self.repeat_policy == "all":
            return rows
        return list({r["code"]: r for r in rows}.values())

    @staticmethod
    def _gpa(rows):
        hours = sum(r["credits"] for r in rows)
        return (sum(r["points"] * r["credits"] for r in rows) / hours if hours else 0.0), hours

    def status(self, student):
        rows = self._history(student.attempts)
        counted = self._counted(rows)
        gpa, hours = self._gpa(counted)
        latest = {r["code"]: r for r in rows}
        passed = {c for c, r in latest.items() if r["letter"] != "F"}
        passed_hours = sum(float(self.b.courses[c].get("credits") or 0) for c in passed)

        raw_lv = self.b.rules.get("levels")
        levels = sorted(
            [lv for lv in (raw_lv if isinstance(raw_lv, list) else []) if isinstance(lv, dict) and "level" in lv],
            key=lambda x: float(x.get("min_passed", 0)),
        )
        matched_levels = [lv["level"] for lv in levels if passed_hours >= float(lv.get("min_passed", 0))]
        level = matched_levels[-1] if matched_levels else 1

        terms = sorted({r["term"] for r in rows if r["term"] is not None})
        term_gpas = {t: round(self._gpa([r for r in rows if r["term"] == t])[0], 2) for t in terms}
        cgpa = round(gpa, 2)
        min_cgpa = float((self.b.rules.get("graduation") or {}).get("min_cgpa") or 2.0)
        first_term_only = terms == [1]
        probation = bool(rows) and cgpa < min_cgpa and not first_term_only
        return {
            "cgpa": cgpa,
            "overall": self.overall(cgpa) if rows else None,
            "gpa_hours": hours,
            "passed_hours": passed_hours,
            "level": level,
            "term_gpas": term_gpas,
            "under_observation": probation,
            "passed": sorted(passed),
            "failed_not_cleared": sorted(c for c, r in latest.items() if r["letter"] == "F"),
            "assumption": "بعد الإعادة تحتسب آخر محاولة فقط (ما لم تنص اللائحة على خلاف ذلك)"
            if self.repeat_policy == "latest" and len(rows) != len(counted)
            else None,
        }

    def calculate_gpa(self, courses):
        rows, steps = [], []
        for c in courses:
            letter = self.letter(c["grade"])
            if letter in ("W", "IC", "IP"):
                continue
            credits = c.get("credits")
            if credits is None:
                found = self.b.resolve(c["code"])
                if len(found) != 1:
                    raise ValueError(f"حدد المقرر بدقة: {c['code']}")
                credits = float(self.b.courses[found[0]].get("credits") or 0)
            pts = self.points.get(letter, 0.0)
            rows.append({"credits": float(credits), "points": pts})
            steps.append(f"{c.get('code', 'مقرر')}: {letter} = {pts} × {credits}")
        gpa, hours = self._gpa(rows)
        return {
            "gpa": round(gpa, 2),
            "hours": hours,
            "points_total": round(sum(r["points"] * r["credits"] for r in rows), 2),
            "steps": steps,
        }

    def target_gpa(self, current_cgpa, current_hours, target, next_hours):
        if next_hours <= 0:
            raise ValueError("عدد الساعات القادمة يجب أن يكون أكبر من صفر")
        need = (target * (current_hours + next_hours) - current_cgpa * current_hours) / next_hours
        max_pts = max(self.points.values()) if self.points else 4.0
        out = {"required_average_points": round(max(need, 0), 2), "possible": need <= max_pts}
        if need <= max_pts:
            grades_sorted = sorted(
                [g for g in _grade_rows(self.b.rules) if g.get("letter") != "F" and g.get("points") is not None],
                key=lambda x: float(x.get("points", 0)),
            )
            matched = [g["letter"] for g in grades_sorted if float(g.get("points", 0)) >= max(need, 0) - 1e-9]
            out["minimum_letter"] = matched[0] if matched else (grades_sorted[-1]["letter"] if grades_sorted else "A")
        else:
            out["best_reachable"] = round((current_cgpa * current_hours + max_pts * next_hours) / (current_hours + next_hours), 2)
        out["note"] = "تقدير للمقررات الجديدة فقط ولا يشمل أثر إعادة المقررات"
        return out

    def needed_final(self, coursework, target_letter):
        if not 0 <= coursework <= 50:
            raise ValueError("أعمال الفصل من 50")
        letter = target_letter.strip().upper()
        row = next((g for g in _grade_rows(self.b.rules) if g.get("letter") == letter and letter != "F"), None)
        if row is None:
            raise ValueError("اختر تقديرا صحيحا غير راسب")
        mn = float(row.get("min_percent") if row.get("min_percent") is not None else row.get("min", 60))
        need = max(mn - coursework, 0)
        return {"needed_on_final_out_of_50": need, "possible": need <= 50}

    def absence(self, sessions_per_week, absent):
        if sessions_per_week <= 0 or absent < 0:
            raise ValueError("قيم غير صحيحة")
        weeks = int((self.b.rules.get("calendar") or {}).get("regular_semester_weeks") or 15)
        total = sessions_per_week * weeks
        a = self.b.rules.get("attendance") or {}
        depr = float(a.get("deprivation_above_absence") or (100 - float(a.get("min_percent") or 75)))
        warn = float(a.get("warning_at_absence") or max(depr - 5, 10))
        pct = round(100 * absent / total, 1)
        state = "حرمان محتمل" if pct > depr else ("إنذار" if pct >= warn else "آمن")
        return {
            "total_sessions": total,
            "absence_percent": pct,
            "state": state,
            "more_allowed_before_deprivation": max(math.floor(total * depr / 100) - absent, 0),
        }

    def registration_limit(self, student, summer=False, graduating=False):
        st = self.status(student)
        r = self.b.rules.get("registration") or {}
        reg_max = int(r.get("max") or 18)
        reg_min = int(r.get("min") or 12)
        sum_max = int(r.get("summer_max") or 9)
        obs_max = int(r.get("under_observation_max") or 12)
        if summer:
            limit = sum_max
        elif st["under_observation"]:
            limit = obs_max + (3 if graduating else 0)
        else:
            limit = reg_max
        return {
            "max_hours": limit,
            "min_hours": None if summer else reg_min,
            "under_observation": st["under_observation"],
            "cgpa": st["cgpa"],
        }

    def _elective_left(self, program, passed):
        g = self.b.rules.get("graduation") or {}
        if not isinstance(g.get("general"), dict) or not isinstance(g.get("specialization"), dict):
            return {}
        left = {
            "general": float(g["general"].get("elective") or 0),
            "specialization": float(g["specialization"].get("elective") or 0),
        }
        for code in passed:
            c = self.b.courses[code]
            if (c.get("programs") or {}).get(program) == "E":
                key = "general" if c.get("category") == "general" else "specialization"
                left[key] = max(left[key] - float(c.get("credits") or 0), 0)
        return left

    def eligibility(self, student, code):
        st = self.status(student)
        c = self.b.courses[code]
        reasons = []
        if code in st["passed"]:
            reasons.append("المقرر مجتاز بالفعل")
        program = student.program
        c_progs = c.get("programs") or {}
        if program and c_progs and program not in c_progs:
            reasons.append(f"المقرر ليس ضمن برنامج {program}")
        if not program and len(self.b.programs) > 1 and len(c_progs) < len(self.b.programs) and c.get("category") != "general":
            reasons.append("المقرر تخصصي ولم يحدد القسم")
        if self.b.faculty_id == "svnu_fci" and c.get("category") == "specialization" and st["level"] < 3:
            reasons.append("التخصص يبدأ من المستوى الثالث")
        missing = [q for q in (c.get("prerequisites") or []) if q not in st["passed"]]
        if missing:
            reasons.append("متطلبات ناقصة: " + ", ".join(missing))
        if c.get("min_passed_hours") and st["passed_hours"] < float(c["min_passed_hours"]):
            reasons.append(f"يحتاج اجتياز {c['min_passed_hours']} ساعة (المجتاز {st['passed_hours']})")
        return {"code": code, "eligible": not reasons, "reasons": reasons, "bylaw_conflicts": self.b.warnings_for(code)}

    def recommend(self, student, hours=None):
        st = self.status(student)
        program = student.program or (next(iter(self.b.programs)) if len(self.b.programs) == 1 else None)
        if self.b.faculty_id == "svnu_fci" and st["level"] >= 3 and not program:
            return {"error": "حدد القسم أولا"}
        limit = self.registration_limit(student)["max_hours"]
        hours = min(hours or limit, limit)
        order = dict(self.b.plan.get("common") or {})
        if isinstance(self.b.plan.get(program or ""), dict):
            order.update(self.b.plan[program or ""])
        term_of = {}
        for t, xs in order.items():
            if not isinstance(xs, list):
                continue
            try:
                t_num = int(re.sub(r"\D", "", str(t)) or "9")
            except Exception:
                t_num = 9
            for x in xs:
                term_of[str(x).rstrip("*")] = t_num

        default_prog = program or next(iter(self.b.programs), "GENERAL")
        left = self._elective_left(default_prog, st["passed"])
        pool = []
        for code, c in self.b.courses.items():
            if not self.eligibility(student, code)["eligible"]:
                continue
            c_progs = c.get("programs") or {}
            kind = c_progs.get(default_prog, "R")
            if not program and len(self.b.programs) > 1 and len(c_progs) < len(self.b.programs) and c.get("category") != "general":
                continue
            rank = (
                code not in st["failed_not_cleared"],
                kind != "R",
                term_of.get(code, 9),
                -len(self.b.unlocks(code, program)),
                code,
            )
            pool.append((rank, code, kind))

        chosen, total = [], 0.0
        for _, code, kind in sorted(pool):
            c = self.b.courses[code]
            load = 3.0 if (self.b.faculty_id == "svnu_fci" and c.get("category") == "project") else float(c.get("credits") or 2)
            key = "general" if c.get("category") == "general" else "specialization"
            if total + load > hours:
                continue
            if kind == "E" and left and left.get(key, 0) <= 0:
                continue
            if kind == "E" and left:
                left[key] = max(left.get(key, 0) - float(c.get("credits") or 0), 0)
            total += load
            chosen.append({
                "code": code,
                "name": c.get("name_ar") or c.get("name_en", code),
                "hours": load,
                "type": "إجباري" if kind == "R" else "اختياري",
                "retake": code in st["failed_not_cleared"],
                "unlocks_count": len(self.b.unlocks(code, program)),
            })
        return {"limit": limit, "total_hours": total, "courses": chosen}

    def graduation_audit(self, student):
        p = student.program or (next(iter(self.b.programs)) if len(self.b.programs) == 1 else None)
        if not p:
            return {"error": "حدد القسم أو البرنامج أولا"}
        st = self.status(student)
        passed = set(st["passed"])
        missing = sorted(c for c, v in self.b.courses.items() if (v.get("programs") or {}).get(p) == "R" and c not in passed)
        left = self._elective_left(p, passed)
        remaining = sum(float(self.b.courses[c].get("credits") or 0) for c in missing) + sum(left.values())
        g = self.b.rules.get("graduation") or {}
        min_cgpa = float(g.get("min_cgpa") or 2.0)
        reg_max = int((self.b.rules.get("registration") or {}).get("max") or 18)
        return {
            "program": p,
            "cgpa": st["cgpa"],
            "missing_required": missing,
            "elective_hours_left": left,
            "remaining_hours": remaining,
            "eligible_to_graduate": not missing and not any(left.values()) and st["cgpa"] >= min_cgpa,
            "min_regular_terms_left": math.ceil(remaining / max(reg_max, 1)),
            "details": g.get("details", ""),
        }

    def improvement_candidates(self, student):
        st = self.status(student)
        imp = self.b.rules.get("improvement_retakes") or {}
        threshold = float(imp.get("when_cgpa_below") or 2.0)
        if st["cgpa"] >= threshold:
            return {"eligible": False, "reason": f"الإعادة للتحسين متاحة فقط لمن معدله أقل من {threshold}"}
        latest = {r["code"]: r for r in self._history(student.attempts)}
        cands = sorted(
            (r for r in latest.values() if r["letter"] in ("D", "D-", "D+")),
            key=lambda r: (r["points"], -r["credits"]),
        )
        return {
            "eligible": True,
            "max_courses": int(imp.get("max_courses") or 4),
            "candidates": [{"code": r["code"], "grade": r["letter"], "credits": r["credits"]} for r in cands],
        }

    def simulate_gpa(self, student, expected):
        now = self.status(student)
        extra = []
        for g in expected:
            found = self.b.resolve(g["code"])
            if len(found) != 1:
                raise ValueError(f"حدد المقرر بدقة: {g['code']}")
            extra.append({"code": found[0], "grade": g["grade"], "term": 99})
        base = [dict(a, term=a["term"] if a.get("term") is not None else 0) for a in student.attempts]
        after = self.status(Student(student.program, base + extra))
        return {
            "current_cgpa": now["cgpa"],
            "expected_cgpa": after["cgpa"],
            "expected_overall": after["overall"],
            "expected_passed_hours": after["passed_hours"],
            "expected_level": after["level"],
            "note": "توقع فقط، ولم يحفظ في ملفك",
        }

    def department_fit(self, student):
        if not self.b.foundations:
            return {
                "programs": self.b.programs,
                "note": "مقارنة الأقسام التأسيسية غير مفعّلة لهذه الكلية، ويمكنك اختيار تخصصك مباشرة من القائمة.",
            }
        st = self.status(student)
        grades = {r["code"]: r["points"] for r in self._history(student.attempts)}
        out = []
        for p, f_courses in self.b.foundations.items():
            done = [c for c in f_courses if c in grades]
            avg = (
                self._gpa([{"points": grades[c], "credits": float(self.b.courses[c].get("credits") or 0)} for c in done])[0]
                if done
                else None
            )
            sample = [
                c.get("name_en") or c.get("name_ar", c["code"])
                for c in self.b.courses.values()
                if c.get("category") == "specialization" and c.get("programs") == {p: "R"}
            ][:6]
            out.append({
                "program": p,
                "name": self.b.programs.get(p, p),
                "average_points_in_foundations": None if avg is None else round(avg, 2),
                "based_on": done,
                "typical_courses": sample,
            })
        out.sort(key=lambda x: -(x["average_points_in_foundations"] or 0))
        return {"cgpa": st["cgpa"], "level": st["level"], "departments": out}

    def electives(self, student, interest, retriever):
        program = student.program or (next(iter(self.b.programs)) if len(self.b.programs) == 1 else None)
        if not program:
            return {"error": "حدد القسم أولا"}
        codes = {c for c, v in self.b.courses.items() if (v.get("programs") or {}).get(program) == "E"}
        order = [retriever.docs[i]["code"] for i in retriever.rank(interest) if retriever.docs[i]["code"] in codes]
        passed = set(self.status(student)["passed"]) if student.attempts else set()
        out = []
        for code in order:
            if code in passed:
                continue
            c = self.b.courses[code]
            item = {
                "code": code,
                "name": c.get("name_ar") or c.get("name_en", code),
                "hours": c.get("credits", 0),
                "prerequisites": c.get("prerequisites") or [],
                "bylaw_conflicts": self.b.warnings_for(code),
            }
            if student.attempts:
                e = self.eligibility(student, code)
                item["eligible_now"], item["why_not"] = e["eligible"], e["reasons"]
            out.append(item)
            if len(out) == 8:
                break
        return {"program": program, "interest": interest, "electives": out}

    def alerts(self, student):
        if not student.attempts:
            return []
        st, out = self.status(student), []
        min_cgpa = float((self.b.rules.get("graduation") or {}).get("min_cgpa") or 2.0)
        if st["under_observation"]:
            out.append(f"أنت تحت الملاحظة الأكاديمية: المعدل أقل من {min_cgpa}")
        elif st["cgpa"] < min_cgpa:
            out.append(f"معدلك أقل من {min_cgpa}")
        elif st["cgpa"] < min_cgpa + 0.3:
            out.append(f"معدلك قريب من حد الملاحظة الأكاديمية {min_cgpa}")
        if st["failed_not_cleared"]:
            out.append("مقررات رسوب تحتاج إعادة: " + ", ".join(st["failed_not_cleared"]))
        if student.program:
            blocked = [
                c
                for c, v in self.b.courses.items()
                if student.program in (v.get("programs") or {})
                and any(student.program not in (self.b.courses[q].get("programs") or {}) for q in (v.get("prerequisites") or []) if q in self.b.courses)
            ]
            if blocked:
                out.append("تعارض في اللائحة: مقررات متطلبها خارج برنامجك: " + ", ".join(blocked))
        return out

    def honors(self, student):
        st = self.status(student)
        h = self.b.rules.get("honors") or {}
        min_h = float(h.get("min_cgpa") or 3.0)
        had_f = any(r["letter"] == "F" for r in self._history(student.attempts))
        terms = len(st["term_gpas"])
        return {
            "on_track": st["cgpa"] >= min_h and not had_f and terms <= 8,
            "required_min_cgpa": min_h,
            "cgpa": st["cgpa"],
            "ever_failed": had_f,
            "terms_recorded": terms,
        }


class Retriever:
    def __init__(self, bylaw, embedder=None):
        self.b = bylaw
        self.docs = []
        for a in bylaw.articles:
            kw = self.b.en_keywords.get(a["article"], "")
            if isinstance(kw, list):
                kw = " ".join(str(x) for x in kw)
            self.docs.append({
                "ref": f"مادة {a['article']}" if a["article"] else "مقدمة اللائحة",
                "page": a["page"],
                "title": a["title"],
                "text": f"{a['title']}\n{a['text']}",
                "keywords": str(kw or ""),
                "code": None,
            })
        for code, c in bylaw.courses.items():
            progs = " ".join(f"{p} {self.b.programs.get(p, p)}" for p in (c.get("programs") or {}))
            _has_pre = any(isinstance(_v, dict) and _v.get("prerequisites") for _v in (bylaw.courses.values() if isinstance(bylaw.courses, dict) else bylaw.courses))
            _empty_pre = "لا يوجد" if _has_pre else "غير مسجلة رقمياً (راجع اللائحة الرسمية)"
            prereqs = " ".join(c.get("prerequisites") or []) or _empty_pre
            self.docs.append({
                "ref": f"مقرر - {code}",
                "page": None,
                "title": c.get("name_ar") or c.get("name_en", code),
                "code": code,
                "text": f"{code} {c.get('name_en', '')} {c.get('name_ar', '')} {progs} متطلبات: {prereqs}. {c.get('description', '')}",
            })
        self.tf = [Counter(tokens(d["title"]) * 3 + tokens(d["text"]) + tokens(d.get("keywords", "")) * 2) for d in self.docs]
        self.avg = (sum(sum(t.values()) for t in self.tf) / max(len(self.tf), 1)) or 1.0
        df = Counter(w for t in self.tf for w in t)
        self.idf = {w: math.log(1 + (len(self.tf) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.embedder, self.vectors = embedder, None
        self._q_vec_cache = {}
        if embedder is not None and self.docs:
            try:
                self.vectors = [self._unit(v) for v in embedder.embed_documents([d["text"] for d in self.docs])]
            except Exception as e:
                print(f"[{self.b.faculty_id}] تعذر إنشاء المتجهات، سيعمل البحث النصي + الجراف:", e)

    @staticmethod
    def _unit(v):
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def _bm25(self, query):
        q = tokens(query)
        scores = []
        for i, tf in enumerate(self.tf):
            size = sum(tf.values())
            s = sum(self.idf[w] * tf[w] * 2.5 / (tf[w] + 1.5 * (0.25 + 0.75 * size / self.avg)) for w in q if w in tf)
            if s > 0:
                scores.append((s, i))
        return [i for _, i in sorted(scores, reverse=True)]

    def _dense(self, query):
        if self.vectors is None:
            return []
        key = normalize(query)
        q = self._q_vec_cache.get(key)
        if q is None:
            try:
                q = self._unit(self.embedder.embed_query(query))
                if len(self._q_vec_cache) > 512:
                    self._q_vec_cache.clear()
                self._q_vec_cache[key] = q
            except Exception:
                return []
        return sorted(range(len(self.vectors)), key=lambda i: -sum(a * b for a, b in zip(q, self.vectors[i])))

    def rank(self, query, depth=200):
        fused = defaultdict(float)
        for ranking in (self._bm25(query), self._dense(query)):
            for rank, i in enumerate(ranking[:depth]):
                fused[i] += 1 / (60 + rank)
        return sorted(fused, key=lambda i: -fused[i])

    def search(self, query, k=6):
        fused = defaultdict(float)
        for ranking in (self._bm25(query), self._dense(query)):
            for rank, i in enumerate(ranking[:30]):
                fused[i] += 1 / (60 + rank)
        codes = [m.replace(" ", "").upper() for m in re.findall(r"\b[A-Za-z]{2,6}\s?\d{2,4}\b", query)]
        wanted = {c for code in codes if code in self.b.courses for c in [code] + self.b.prerequisites(code)}
        for i, d in enumerate(self.docs):
            if d["code"] in wanted:
                fused[i] += 1.0
        best = sorted(fused, key=lambda i: -fused[i])[:k]
        return [
            {
                "source": self.docs[i]["ref"],
                "page": self.docs[i]["page"],
                "title": self.docs[i]["title"],
                "text": self.docs[i]["text"],
            }
            for i in best
        ]


GRADE_RE = r"(?<![A-Za-z])(A\+|A-|A|B\+|B|C\+|C|D\+|D-|D|F|W|IC|IP)(?![A-Za-z+\-])"


def parse_transcript_text(text, bylaw):
    rows = []
    for line in text.splitlines():
        m = re.search(r"\b([A-Za-z]{2,6})\s?(\d{2,4})\b", line)
        if not m:
            continue
        code = (m.group(1) + m.group(2)).upper()
        if code not in bylaw.courses:
            continue
        rest = line[m.end():]
        name = bylaw.courses[code].get("name_en", "")
        if name:
            rest = re.sub(re.escape(name), " ", rest, flags=re.I)
        grades = re.findall(GRADE_RE, rest)
        if grades:
            rows.append({"code": code, "grade": grades[-1], "term": None})
    return rows
