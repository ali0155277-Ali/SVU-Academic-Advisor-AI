"""Developer profile for the advisor bot.

Usage (one line before the LLM call):

    from developer_profile import maybe_developer_reply
    reply = maybe_developer_reply(user_text, fmt="html", photo_url="/assets/developer.jpg")
    if reply:
        return reply          # skip the model: this answer is fixed on purpose

Stdlib only. Edit PROFILE / LINKS / BIO_* below to change what the bot says.
"""
from __future__ import annotations

import base64
import html
import re
import unicodedata
from pathlib import Path

NAME_EN = "Ali Gabriel Ali"
NAME_AR ="ِAli Gabriel Ali"

# (key, label_ar, label_en, url, icon)
LINKS = [
    ("linkedin", "لينكد إن", "LinkedIn", "https://www.linkedin.com/in/ali-gabriel-ali015/", "💼"),
    ("whatsapp", "واتساب", "WhatsApp", "https://wa.me/201552772343", "💬"),
    ("facebook", "فيسبوك", "Facebook", "https://www.facebook.com/lyjbrylalhwary.2025", "👤"),
    ("email", "البريد الإلكتروني", "Email", "mailto:ali.0155277@gmail.com", "✉️"),
    ("portfolio", "الموقع الشخصي", "Portfolio", "https://raspy-silence-e045.ali-0155277.workers.dev/", "🌐"),
    ("github", "جيت هاب", "GitHub", "https://github.com/ali0155277-Ali", "💻"),
]

TITLE_EN = "AI Engineer · Machine Learning · Deep Learning · Computer Vision"
TITLE_AR = "مهندس ذكاء اصطناعي · تعلّم الآلة · التعلّم العميق · رؤية الحاسب"

BIO_EN = [
    f"{NAME_EN} is an AI Engineer focused on Machine Learning, Deep Learning and Computer Vision, building intelligent "
    "systems around Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG). He also develops "
    "cross-platform mobile applications with Flutter and Dart, using Firebase as the backend, and is currently "
    "learning AI Automation. He studies at South Valley National University and is a Certified AI Specialist "
    "(NTI / Huawei Egyptian Talent Academy).",
    "He designed and developed this academic advisor assistant to help students get clear, reliable answers about "
    "regulations, courses and academic planning.",
]
FOCUS_EN = [
    "AI Engineering: Machine Learning, Deep Learning and Computer Vision",
    "LLMs and RAG: retrieval-grounded assistants built on Large Language Models",
    "Data analysis: SQL, Pandas, NumPy and interactive Power BI dashboards",
    "Mobile development: Flutter and Dart with Firebase as the backend",
]
LEARNING_EN = "AI Automation"

BIO_AR = [
    f"{NAME_AR} مهندس ذكاء اصطناعي متخصص في تعلّم الآلة والتعلّم العميق ورؤية الحاسب، ويبني أنظمة ذكية "
    "قائمة على النماذج اللغوية الكبيرة (LLMs) وتقنية الاسترجاع المعزّز بالتوليد (RAG). ويطوّر كذلك تطبيقات موبايل "
    "متعددة المنصات باستخدام Flutter وDart مع Firebase كـ Backend، ويتعلّم حاليًا أتمتة الذكاء الاصطناعي "
    "(AI Automation). طالب بجامعة جنوب الوادي الأهلية، وحاصل على شهادة Certified AI Specialist من "
    "NTI / Huawei Egyptian Talent Academy.",
    "صمّم وطوّر مساعد الإرشاد الأكاديمي هذا ليمنح الطلاب إجابات واضحة وموثوقة عن اللوائح والمقررات والتخطيط الدراسي.",
]
FOCUS_AR = [
    "هندسة الذكاء الاصطناعي: تعلّم الآلة والتعلّم العميق ورؤية الحاسب",
    "النماذج اللغوية الكبيرة وRAG: مساعدات ذكية تعتمد على استرجاع المعلومات الموثوقة",
    "تحليل البيانات: SQL وPandas وNumPy ولوحات Power BI التفاعلية",
    "تطوير تطبيقات الموبايل: Flutter وDart مع Firebase كـ Backend",
]
LEARNING_AR = "أتمتة الذكاء الاصطناعي (AI Automation)"

# (group_ar, group_en, items) - the stack from the GitHub README
TECH = [
    ("هندسة الذكاء الاصطناعي", "AI Engineering",
     ["Machine Learning", "Deep Learning", "Computer Vision", "LLMs", "RAG"]),
    ("مكتبات وأدوات الذكاء الاصطناعي", "AI Libraries & Tools", ["OpenCV", "TensorFlow", "PyTorch", "Jupyter"]),
    ("لغات البرمجة", "Programming Languages", ["Python", "Dart", "C++", "Bash"]),
    ("تحليل البيانات وذكاء الأعمال", "Data Analysis & BI", ["SQL", "Pandas", "NumPy", "Power BI"]),
    ("تطبيقات الموبايل والـ Backend", "Mobile & Backend", ["Flutter", "Dart", "Firebase (Backend)"]),
    ("واجهات الويب", "Front-End", ["HTML5", "CSS3", "JavaScript", "React"]),
    ("أدوات وبيئة العمل", "Tools & Environment", ["Linux", "Git", "VS Code"]),
]
TOOLS = " · ".join(dict.fromkeys(i for *_g, items in TECH for i in items))

# ------------------------------------------------------------------ detection
_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "")
    t = _TASHKEEL.sub("", t)
    t = re.sub("[إأآٱ]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    t = re.sub(r"[؟?!.,،:;\"'()\[\]]+", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()


_Q = r"(?:مين|من|منو|مين هو|من هو|مين هي|مين اللي|من الذي|من اللي|مين الي|من الي)"
_VERB_K = r"(?:طورك|صممك|عملك|برمجك|صنعك|بناك|انشاك|ابتكرك|كتبك|ركبك|اسسك|خلقك)"
_NOUN_K = r"(?:مطورك|مبرمجك|مصممك|صانعك|منشئك|مبتكرك|مؤسسك)"
_BOTNOUN = r"(?:(?:هذا|هذه|ده|دا|دي)\s+)?(?:ال?بوت|ال?شات(?: بوت)?|ال?مساعد|ال?تطبيق|ال?موقع|ال?منصه|ال?برنامج|(?:ال?مشروع|ال?نظام) (?:ده|دا|دي|هذا|هذه))"
_AR_PATTERNS = [
    re.compile(rf"\b{_Q}\b.*\b{_VERB_K}\b"),
    re.compile(rf"\b{_NOUN_K}\b"),
    re.compile(rf"\b{_Q}\b\s+(?:هو\s+|اللي\s+|الي\s+|الذي\s+)?(?:عمل|صمم|طور|برمج|بني|انشا|صنع|كتب)\s+{_BOTNOUN}"),
    re.compile(rf"\b{_Q}\b\s+(?:هو\s+)?(?:صاحب|مالك|وراء|ورا|مطور|مبرمج|مصمم|صانع)\s+{_BOTNOUN}"),
    re.compile(r"\bمين ورا\b|\bمن وراء\b"),
    re.compile(rf"\b{_Q}\b\s+(?:ال)?(?:مطور|مبرمج|مصمم|منشئ|صانع|مؤسس)(?:\s+(?:بتاع|بتاعك|بتاعتك|بتاعه|ده|دا|دي|هذا|هذه)(?:\s+(?:ال?بوت|ال?مساعد|ال?شات|ال?موقع|ال?مشروع|ال?نظام))?)?\s*$"),
    re.compile(rf"\b(?:ال)?(?:مطور|مبرمج|مصمم|منشئ|صانع)\s+(?:بتاعك|بتاعتك|بتاع\s+{_BOTNOUN})"),
    re.compile(rf"\b{_Q}\b.*\b(?:عاملك|بانيك|مصممك|مطورك|منشئك|اللي\s+عمل\s+(?:ده|دا|هذا))\b"),
    re.compile(r"\bانت تبع مين\b|\bمين اللي مشغلك\b"),
]
_THIS = r"(?:this(?=\s*(?:bot|assistant|chatbot|app|application|system|platform|site|website|project|tool)\b)|this\s*$|you\b)"
_EN_PATTERNS = [
    re.compile(rf"\bwho\s+(?:has\s+|have\s+)?(?:developed|created|built|made|designed|programmed|coded|trained|authored|invented)\s+{_THIS}"),
    re.compile(r"\bwho(?:\s+is|\s+are|\s+was|\s+s\b|s\b)\s+(?:your|the)\s+(?:developer|creator|author|maker|designer|programmer|builder|owner|engineer)s?\b"),
    re.compile(r"\b(?:your|this\s+(?:bot|assistant|chatbot|app|application|system|platform))(?:'?s)?\s+(?:developer|creator|author|maker|designer|programmer|builder)s?\b"),
    re.compile(r"\bwho(?:\s+is|\s+are|\s+s\b|s\b)\s+behind\s+(?:you|this\s+(?:bot|assistant|chatbot|app|project|system))\b"),
    re.compile(r"\bwho\s+(?:developed|created|built|made|designed|programmed)\s+(?:the|this)\s+(?:bot|assistant|chatbot|app|application|platform|website)\b"),
    re.compile(r"\bwho\s+do\s+you\s+belong\s+to\b|\bwho\s+owns\s+you\b"),
]


def is_developer_question(text: str) -> bool:
    t = _norm(text)
    if not t:
        return False
    return any(p.search(t) for p in _AR_PATTERNS) or any(p.search(t) for p in _EN_PATTERNS)


def detect_lang(text: str) -> str:
    ar = len(re.findall(r"[\u0600-\u06FF]", text or ""))
    en = len(re.findall(r"[A-Za-z]", text or ""))
    return "ar" if ar and ar * 2 >= en else "en"


# ------------------------------------------------------------------- rendering
def photo_data_uri(path: str | Path) -> str:
    """Embed the photo directly in the answer (works even if static files are not served)."""
    p = Path(path)
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


def _parts(lang: str):
    ar = lang == "ar"
    return dict(
        ar=ar, name=NAME_AR if ar else NAME_EN, title=TITLE_AR if ar else TITLE_EN,
        bio=BIO_AR if ar else BIO_EN, focus=FOCUS_AR if ar else FOCUS_EN,
        focus_h="مجالات التخصص" if ar else "Areas of expertise",
        tech_h="التقنيات والأدوات" if ar else "Tech stack",
        learn_h="يتعلّم حاليًا" if ar else "Currently learning",
        learn=LEARNING_AR if ar else LEARNING_EN,
        contact_h="للتواصل معه" if ar else "Get in touch",
        lead="هذا المساعد من تطوير:" if ar else "This assistant was developed by:",
        groups=[(g_ar if ar else g_en, items) for g_ar, g_en, items in TECH],
    )


def developer_markdown(lang: str = "ar", photo_url: str = "/assets/developer.jpg") -> str:
    p = _parts(lang)
    lines = [p["lead"], "", f"![{NAME_EN}]({photo_url})", "", f"## {p['name']}", f"*{p['title']}*", ""]
    lines += [b + "\n" for b in p["bio"]]
    lines += [f"**{p['focus_h']}**"] + [f"- {f}" for f in p["focus"]]
    lines += ["", f"**{p['learn_h']}:** {p['learn']}", "", f"**{p['tech_h']}**"]
    lines += [f"- {g}: {' · '.join(items)}" for g, items in p["groups"]]
    lines += ["", f"**{p['contact_h']}**"]
    for _k, lab_ar, lab_en, url, icon in LINKS:
        lines.append(f"- {icon} [{lab_ar if p['ar'] else lab_en}]({url})")
    return "\n".join(lines)


_CSS = """
.dv-card{animation:dv-in .8s cubic-bezier(.2,.8,.2,1) both,dv-glow 4s ease-in-out 1s infinite}
.dv-card p{margin:.5em 0;line-height:1.75}
.dv-card ul{margin:.4em 0;padding-inline-start:1.2em;line-height:1.8}
.dv-photo{overflow:hidden;position:relative}
.dv-photo img{display:block;width:100%;height:auto;animation:dv-zoom 2.2s cubic-bezier(.2,.8,.2,1) both}
.dv-photo:after{content:"";position:absolute;inset:auto 0 0 0;height:35%;background:linear-gradient(transparent,#0f1a33)}
.dv-up{opacity:0;animation:dv-up .7s ease-out both;animation-delay:calc(.35s + var(--i,0) * .09s)}
.dv-h{font-weight:700;margin:1.1em 0 .3em;color:#9fb8ff}
.dv-chips{display:flex;flex-wrap:wrap;gap:.35em;margin:.2em 0 .6em}
.dv-gl{font-size:.82em;opacity:.75;margin-top:.5em}
.dv-chip{padding:.22em .7em;border-radius:8px;background:#16264d;border:1px solid #27407f;font-size:.85em;
 opacity:0;animation:dv-pop .5s cubic-bezier(.2,1.4,.4,1) both;animation-delay:calc(.6s + var(--i,0) * .04s);
 transition:transform .2s,background .2s}
.dv-chip:hover{transform:translateY(-2px) scale(1.06);background:#22397a}
.dv-btn{display:inline-flex;gap:.4em;align-items:center;margin:.25em;padding:.5em 1em;border-radius:999px;background:#1d2f5c;
 color:#fff;text-decoration:none;font-size:.9em;opacity:0;animation:dv-pop .55s cubic-bezier(.2,1.4,.4,1) both;
 animation-delay:calc(1.1s + var(--i,0) * .08s);transition:transform .2s,background .2s,box-shadow .2s}
.dv-btn:hover{background:#2b4488;transform:translateY(-3px);box-shadow:0 6px 16px rgba(80,130,255,.35)}
.dv-learn{display:inline-flex;align-items:center;gap:.55em;padding:.4em .9em;border-radius:999px;background:#13305a;border:1px solid #2f6bd1}
.dv-dot{width:.6em;height:.6em;border-radius:50%;background:#4ade80;animation:dv-pulse 1.6s ease-out infinite}
@keyframes dv-in{from{opacity:0;transform:translateY(18px) scale(.97)}to{opacity:1;transform:none}}
@keyframes dv-zoom{from{transform:scale(1.12)}to{transform:scale(1)}}
@keyframes dv-up{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes dv-pop{from{opacity:0;transform:scale(.6)}to{opacity:1;transform:none}}
@keyframes dv-pulse{0%{box-shadow:0 0 0 0 rgba(74,222,128,.7)}100%{box-shadow:0 0 0 .7em rgba(74,222,128,0)}}
@keyframes dv-glow{0%,100%{box-shadow:0 8px 30px rgba(0,0,0,.25)}50%{box-shadow:0 8px 36px rgba(70,120,255,.35)}}
@media (prefers-reduced-motion:reduce){.dv-card,.dv-card *{animation:none!important;opacity:1!important}}
"""


def developer_html(lang: str = "ar", photo_url: str = "/assets/developer.jpg") -> str:
    p = _parts(lang)
    e = html.escape
    direction = "rtl" if p["ar"] else "ltr"
    btns = "".join(
        f'<a class="dv-btn" style="--i:{i}" href="{e(url, quote=True)}" target="_blank" rel="noopener noreferrer">'
        f'<span>{icon}</span>{e(lab_ar if p["ar"] else lab_en)}</a>'
        for i, (_k, lab_ar, lab_en, url, icon) in enumerate(LINKS))
    focus = "".join(f"<li>{e(f)}</li>" for f in p["focus"])
    bio = "".join(f"<p>{e(b)}</p>" for b in p["bio"])
    n = 0
    groups = ""
    for g, items in p["groups"]:
        chips = ""
        for it in items:
            chips += f'<span class="dv-chip" dir="ltr" style="--i:{n}">{e(it)}</span>'
            n += 1
        groups += f'<div class="dv-gl">{e(g)}</div><div class="dv-chips">{chips}</div>'
    return f"""<div class="dv-card" dir="{direction}" style="max-width:560px;border-radius:18px;overflow:hidden;background:#0f1a33;color:#eaf0ff;font-family:system-ui,'Segoe UI',Tahoma,sans-serif;box-shadow:0 8px 30px rgba(0,0,0,.25)">
<style>{_CSS}</style>
<div class="dv-photo"><img src="{e(photo_url, quote=True)}" alt="{e(NAME_EN)}"/></div>
<div style="padding:.4em 1.4em 1.4em">
<div class="dv-up" style="--i:0;opacity:.8;font-size:.9em">{e(p['lead'])}</div>
<h2 class="dv-up" style="--i:1;margin:.2em 0 0;font-size:1.5em">{e(p['name'])}</h2>
<div class="dv-up" style="--i:2;color:#9fb8ff;margin-bottom:.6em">{e(p['title'])}</div>
<div class="dv-up" style="--i:3">{bio}</div>
<div class="dv-up" style="--i:4"><div class="dv-h">{e(p['learn_h'])}</div><span class="dv-learn"><span class="dv-dot"></span>{e(p['learn'])}</span></div>
<div class="dv-up" style="--i:5"><div class="dv-h">{e(p['focus_h'])}</div><ul>{focus}</ul></div>
<div class="dv-up" style="--i:6"><div class="dv-h">{e(p['tech_h'])}</div>{groups}</div>
<div class="dv-up" style="--i:7"><div class="dv-h">{e(p['contact_h'])}</div><div>{btns}</div></div>
</div></div>"""


def developer_reply(lang: str = "ar", fmt: str = "html", photo_url: str = "/assets/developer.jpg") -> str:
    return developer_html(lang, photo_url) if fmt == "html" else developer_markdown(lang, photo_url)


def maybe_developer_reply(user_text: str, fmt: str = "html", photo_url: str = "/assets/developer.jpg") -> str | None:
    """Returns the developer card if the user asks who built the bot, else None."""
    if is_developer_question(user_text):
        return developer_reply(detect_lang(user_text), fmt, photo_url)
    return None
