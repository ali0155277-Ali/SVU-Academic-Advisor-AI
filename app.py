def _as_dict(obj) -> dict:
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, (list, tuple)):
        if len(obj) == 2 and isinstance(obj[0], str) and not isinstance(obj[1], (dict, list, tuple)):
            return {obj[0]: obj[1]}
        res = {}
        for el in obj:
            if isinstance(el, dict):
                res.update(el)
            elif isinstance(el, (list, tuple)) and len(el) == 2 and isinstance(el[0], str):
                res[el[0]] = el[1]
        return res
    return {}


import json
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from advisor_agent import ALERTS_EN, Advisor, MultiAdvisor, TEXT, make_models, new_state
from advisor_core import Bylaw
from config import API_KEY, require_api_key

app = FastAPI(title="SVNU & SVU Multi-Faculty Academic Advisor API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

API_KEY = require_api_key()
FACULTIES_DIR = Path("data/faculties")
DEFAULT_FACULTY = "all"

PREFERRED_ORDER = [
    "svnu_fci",
    "svnu_medicine",
    "svnu_pharmacy",
    "svnu_physical_therapy",
    "svnu_business",
    "svnu_alsun_fr",
    "svu_dentistry_ug",
    "svu_dentistry_pg",
    "svu_nursing",
]

llm, vision, embedder = make_models(API_KEY)
ADVISORS: dict[str, Advisor] = {}
FACULTY_META: dict[str, dict] = {}


def _scan_faculties_metadata():
    if FACULTIES_DIR.exists():
        dirs = sorted(
            [d for d in FACULTIES_DIR.iterdir() if d.is_dir()],
            key=lambda d: PREFERRED_ORDER.index(d.name) if d.name in PREFERRED_ORDER else 99,
        )
        for fdir in dirs:
            b_json = fdir / "bylaw.json"
            b_md = fdir / "bylaw_ar.md"
            b_cfg = fdir / "prompt_config.json"
            if b_json.exists() and b_md.exists():
                cfg = json.loads(b_cfg.read_text(encoding="utf-8")) if b_cfg.exists() else {}
                data = json.loads(b_json.read_text(encoding="utf-8"))
                src = data.get("source") if isinstance(data.get("source"), dict) else {}
                rules = data.get("rules") if isinstance(data.get("rules"), dict) else {}
                grad = rules.get("graduation") if isinstance(rules.get("graduation"), dict) else {}
                progs = cfg.get("programs") or (
                    {"CS": "علوم الحاسب", "IT": "تكنولوجيا المعلومات", "IS": "نظم المعلومات", "AI": "الذكاء الاصطناعي"}
                    if fdir.name == "svnu_fci"
                    else {"GENERAL": "البرنامج العام"}
                )
                FACULTY_META[fdir.name] = {
                    "id": fdir.name,
                    "name_ar": cfg.get("name_ar") or src.get("name_ar") or fdir.name,
                    "name_en": cfg.get("name_en") or src.get("name_en") or fdir.name,
                    "system_type": cfg.get("system_type") or src.get("system_type") or "credit_hours",
                    "programs": progs,
                    "grad_hours": grad.get("credit_hours") or 144,
                    "courses_count": len(data.get("courses") or []),
                    "data_path": str(b_json),
                    "text_path": str(b_md),
                    "config_path": str(b_cfg) if b_cfg.exists() else None,
                }


def get_advisor(fid: str | None):
    if (fid == "all" or not fid) and FACULTY_META:
        for k in FACULTY_META:
            if k not in ADVISORS:
                m = FACULTY_META[k]
                b = Bylaw(data_path=m["data_path"], text_path=m["text_path"], config_path=m["config_path"])
                ADVISORS[k] = Advisor(b, llm, vision=vision, embedder=embedder)
        if "all" not in ADVISORS:
            ADVISORS["all"] = MultiAdvisor({k: ADVISORS[k] for k in FACULTY_META}, llm)
        return "all", ADVISORS["all"]
    target = fid if (fid and fid in FACULTY_META) else next(iter(FACULTY_META), DEFAULT_FACULTY)
    if target not in ADVISORS:
        if target in FACULTY_META:
            m = FACULTY_META[target]
            b = Bylaw(data_path=m["data_path"], text_path=m["text_path"], config_path=m["config_path"])
            ADVISORS[target] = Advisor(b, llm, vision=vision, embedder=embedder)
            print(f"⚡ Loaded faculty [{target}]: {b.faculty_name_ar}")
        elif Path("svu_fci_bylaw_2019.json").exists():
            b = Bylaw("svu_fci_bylaw_2019.json", "bylaw_ar.md")
            ADVISORS[target] = Advisor(b, llm, vision=vision, embedder=embedder)
    return target, ADVISORS[target]


_scan_faculties_metadata()
if FACULTY_META:
    get_advisor(DEFAULT_FACULTY)
else:
    get_advisor(DEFAULT_FACULTY)

SESSIONS: dict[str, dict] = {}


def get_session(session_id: str, faculty_id: str | None = None) -> dict:
    target_fid, _ = get_advisor(faculty_id)
    if session_id not in SESSIONS:
        SESSIONS[session_id] = new_state(target_fid)
    elif faculty_id and SESSIONS[session_id].get("faculty_id") != target_fid:
        SESSIONS[session_id] = new_state(target_fid)
    return SESSIONS[session_id]


def safe_status(student, fid: str) -> dict:
    _, adv = get_advisor(fid)
    grad_hours = (adv.b.rules.get("graduation") or {}).get("credit_hours") or 144
    min_cgpa = float((adv.b.rules.get("graduation") or {}).get("min_cgpa") or 2.0)
    if not student.attempts:
        return {
            "cgpa": 0.0,
            "passed_hours": 0,
            "grad_hours": grad_hours,
            "level": 1,
            "under_observation": False,
        }
    st = adv.rules.status(student)
    st["grad_hours"] = grad_hours
    st["under_observation"] = st.get("cgpa", 0.0) < min_cgpa and st.get("passed_hours", 0) > 0
    return st


class FacultyReq(BaseModel):
    session_id: str
    faculty_id: str


class ChatReq(BaseModel):
    session_id: str
    message: str
    lang: str = "ar"
    faculty_id: str | None = None


class ProgramReq(BaseModel):
    session_id: str
    program: str
    faculty_id: str | None = None


class ConfirmReq(BaseModel):
    session_id: str
    accept: bool
    lang: str = "ar"
    faculty_id: str | None = None


class ResetReq(BaseModel):
    session_id: str
    faculty_id: str | None = None


@app.get("/api/faculties")
def list_faculties():
    items = [
        {k: v for k, v in meta.items() if k not in ("data_path", "text_path", "config_path")}
        for meta in FACULTY_META.values()
    ]
    if items:
        all_item = {
            "id": "all",
            "name_ar": f"جميع الكليات ({len(items)} كليات - عام)",
            "name_en": f"All Faculties ({len(items)} Faculties - General)",
            "system_type": "multi",
            "programs": {"GENERAL": "البرنامج العام"},
            "grad_hours": 144,
            "courses_count": sum(x.get("courses_count", 0) for x in items),
        }
        items = [all_item] + items
    return {"default": "all" if items else DEFAULT_FACULTY, "faculties": items}


@app.post("/api/faculty")
def switch_faculty(req: FacultyReq):
    fid, adv = get_advisor(req.faculty_id)
    SESSIONS[req.session_id] = new_state(fid)
    return {
        "ok": True,
        "faculty_id": fid,
        "name_ar": adv.b.faculty_name_ar,
        "programs": adv.b.programs,
        "status": safe_status(SESSIONS[req.session_id]["student"], fid),
    }


@app.post("/api/program")
def set_program(req: ProgramReq):
    st = get_session(req.session_id, req.faculty_id)
    st["student"].program = req.program
    return {"ok": True, "program": req.program, "faculty_id": st["faculty_id"]}


@app.post("/api/chat/stream")
def chat_stream(req: ChatReq):
    state = get_session(req.session_id, req.faculty_id)
    fid, adv = get_advisor(state["faculty_id"])
    student = state["student"]
    lang = req.lang if req.lang in ("ar", "en") else "ar"

    def event_gen():
        final_text = ""
        try:
            for partial in adv.ask_stream(req.message, student, state["history"], lang, context=state["context"]):
                final_text = partial
                yield f"data: {json.dumps({'text': partial}, ensure_ascii=False)}\n\n"
            state["history"] += [("user", req.message), ("assistant", final_text)]
            yield f"data: {json.dumps({'done': True, 'status': safe_status(student, fid)}, ensure_ascii=False)}\n\n"
        except Exception as e:
            err_msg = f"⚠️ خطأ من الخادم: {e}"
            yield f"data: {json.dumps({'text': err_msg, 'done': True}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/api/upload")
async def upload_transcript(
    files: list[UploadFile] = File(default=[]),
    file: UploadFile | None = File(default=None),
    session_id: str = Form(...),
    lang: str = Form("ar"),
    prompt: str = Form(""),
    faculty_id: str = Form(DEFAULT_FACULTY),
):
    state = get_session(session_id, faculty_id)
    fid, adv = get_advisor(state["faculty_id"])
    student = state["student"]
    t = TEXT[lang if lang in ("ar", "en") else "ar"]

    upload_list = [f for f in (files or []) if f and f.filename]
    if not upload_list and file and file.filename:
        upload_list = [file]
    if not upload_list:
        return {"reply": t["unreadable"], "has_pending": False, "status": safe_status(student, fid)}

    all_rows, all_bad, raw_sections = [], [], []
    has_out_of_scope = False

    for idx, up_file in enumerate(upload_list, start=1):
        suffix = Path(up_file.filename or "file.pdf").suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await up_file.read())
            tmp_path = tmp.name

        try:
            rows, bad, raw = adv.read_file(tmp_path)
            if rows:
                all_rows.extend(rows)
                all_bad.extend(bad)
                continue

            if not raw.strip() and suffix != ".pdf" and adv.vision is not None:
                raw = adv.image_text(tmp_path)

            if raw.strip() == "OUT_OF_SCOPE":
                has_out_of_scope = True
            elif raw.strip():
                header = f"--- مستند ({idx}) ---\n" if len(upload_list) > 1 else ""
                raw_sections.append(f"{header}{raw.strip()}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    if all_rows:
        state["pending"] = all_rows
        table = "\n".join(
            f"| {r['code']} | {adv.b.courses[r['code']].get('name_en') or adv.b.courses[r['code']].get('name_ar', r['code'])} | {r['grade']} | {r['term'] or '-'} |"
            for r in all_rows
        )
        reply = f"{t['read']}\n\n{t['head']}\n|---|---|---|---\n{table}\n\n"
        if all_bad:
            reply += f"{len(all_bad)} {t['bad']}.\n\n"
        if prompt.strip():
            extra_ans = adv.ask(prompt.strip(), student, state["history"], lang, context=table)
            reply += f"---\n\n{extra_ans}\n\n"
        reply += t["confirm"]
        return {"reply": reply, "has_pending": True, "status": safe_status(student, fid)}

    if raw_sections:
        combined_raw = "\n\n".join(raw_sections)
        state["context"] = combined_raw
        reply = adv.ask(prompt.strip() or t["explain"], student, state["history"], lang, context=combined_raw)
        return {"reply": reply, "has_pending": False, "status": safe_status(student, fid)}

    if has_out_of_scope:
        refusal = (
            f"⚠️ عذراً، هذا النظام مخصص حصرياً لتحليل الصور والمستندات المتعلقة بكشوف الدرجات، "
            f"التقديرات، واللائحة الأكاديمية لـ ({adv.b.faculty_name_ar}). "
            "يُرجى رفع صور لكشف درجاتك أو لصفحات من اللائحة فقط."
            if lang == "ar"
            else "⚠️ Sorry, this system is exclusively dedicated to analyzing images and documents related to "
            "academic transcripts, grades, GPA evaluations, and faculty bylaws."
        )
        return {"reply": refusal, "has_pending": False, "status": safe_status(student, fid)}

    return {"reply": t["unreadable"], "has_pending": False, "status": safe_status(student, fid)}


@app.post("/api/confirm")
def confirm_transcript(req: ConfirmReq):
    state = get_session(req.session_id, req.faculty_id)
    fid, adv = get_advisor(state["faculty_id"])
    student = state["student"]
    t = TEXT[req.lang if req.lang in ("ar", "en") else "ar"]
    if req.accept and state["pending"]:
        for row in state["pending"]:
            if row not in student.attempts:
                student.attempts.append(row)
        state["pending"] = []
        reply = t["saved"].format(**adv.rules.status(student))
        notes = adv.rules.alerts(student)
        if notes:
            reply += "\n\n" + (ALERTS_EN if req.lang == "en" else "\n".join(f"- {n}" for n in notes))
    else:
        state["pending"] = []
        reply = t["cancelled"]
    return {"reply": reply, "status": safe_status(student, fid)}


@app.post("/api/reset")
def reset_session(req: ResetReq):
    fid, _ = get_advisor(req.faculty_id or SESSIONS.get(req.session_id, {}).get("faculty_id"))
    SESSIONS[req.session_id] = new_state(fid)
    return {"ok": True, "faculty_id": fid}


app.mount("/assets", StaticFiles(directory="static/assets"), name="assets")


@app.get("/")
def serve_home():
    return FileResponse("static/index.html")

# --- developer card (auto) ---
try:
    from developer_hook import install as _dev_install
    _dev_install(app)
except Exception as _e:
    print("developer card hook failed:", _e)