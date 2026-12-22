"""
Knowvia: ask questions, get answers from Wikipedia (Streamlit).

Run:  python3 -m streamlit run curio_app.py

The backend (Wikipedia search + answer generation) lives in backend.py and is imported below:
    search_and_answer(question, history) -> dict(answer=str, sources=list[dict])
Each source dict contains: title, url (a https://en.wikipedia.org/wiki/... link), excerpt.
Setup (API key, database location) is described in README.md.

Saved chats are kept in st.session_state and also written to
curio_chats.json next to this file, so they survive an app restart.
"""
import copy
import html
import json
import random
import re
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, unquote, urlencode, urlparse
from urllib.request import Request, urlopen

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Knowvia", layout="wide")

# ==========================================================================
# BACKEND  (real Wikipedia search + answer pipeline - see backend.py)
# ==========================================================================
from backend import check_configuration, search_and_answer  # noqa: E402


# ==========================================================================
# UI HELPERS  (presentation only - no backend logic in here)
# ==========================================================================

# --------------------------------------------------------------------------
# Look: one plain black theme. Change the colours in the first lines of _CSS.
# --------------------------------------------------------------------------
_CSS = """
<style>
:root{ --bg:#0a0a0a; --raised:#171717; --hover:#1f1f1f; --line:#2a2a2a; --text:#ededed; --muted:#9b9b9b; --link:#8ab4f8;
  --font:system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif; color-scheme:dark; }

/* Page */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stBottom"], [data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"]{ background:var(--bg) !important; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp td, .stApp th, .stApp button,
.stApp input, .stApp textarea, [data-testid="stMarkdownContainer"]{ color:var(--text); font-family:var(--font) !important; letter-spacing:normal; }
.stApp a{ color:var(--link); }
[data-testid="stHeader"]{ background:var(--bg); }
[data-testid="stAppDeployButton"], [data-testid="stDecoration"]{ display:none; }
[data-testid="stIconMaterial"]{ color:var(--muted); }
.block-container{ max-width:760px; padding:4.5rem 1.5rem 2rem; }
.block-container:has(.st-key-reader){ max-width:1240px; }
[data-testid="stBottomBlockContainer"]{ max-width:760px; padding:.5rem 1.5rem 1.5rem; }
*{ overflow-wrap:anywhere; }
[data-testid="stMarkdownContainer"]:has(> [class^="kv-"]){ margin-bottom:0; }
[data-testid="stTooltipContent"], [data-testid="stTooltipContent"] *{ background:var(--hover) !important; color:var(--text) !important; }
[data-testid="stStatusWidget"] [data-testid="stStatusWidgetRunningIcon"], [data-testid="stStatusWidgetRunningManIcon"]{ display:none; }

/* Buttons: plain by default */
.stApp [data-testid="stButton"] button, .stApp [data-testid="stDownloadButton"] button, .stApp [data-testid="stLinkButton"] a{
  background:transparent; color:var(--text); border:1px solid var(--line); border-radius:8px; min-height:2.5rem; padding:.3rem .9rem;
  font-weight:400; box-shadow:none; text-decoration:none; }
.stApp [data-testid="stButton"] button:hover, .stApp [data-testid="stDownloadButton"] button:hover, .stApp [data-testid="stLinkButton"] a:hover{
  background:var(--hover); border-color:var(--line); color:var(--text); }
.stApp button:focus-visible, .stApp a:focus-visible{ outline:2px solid var(--text) !important; outline-offset:2px; box-shadow:none !important; }
.stApp button p{ font-size:.94rem; }

/* Sidebar */
[data-testid="stSidebarResizeHandle"]{ background-image:none !important; }
[data-testid="stSidebar"]{ background:#000 !important; border-right:1px solid var(--line); }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{ gap:.3rem; }
.kv-brand{ font-size:1.2rem; font-weight:600; padding:0 0 .9rem .7rem; }
.kv-side-note{ color:var(--muted) !important; font-size:.88rem; padding:1.2rem 0 .3rem .7rem; }
.st-key-chatlist{ border:0 !important; padding:0 !important; }
[class*="st-key-chatsel_"] button, [class*="st-key-chatact_"] button{ border-color:transparent !important; padding:.3rem .7rem !important; justify-content:flex-start !important; }
[class*="st-key-chatact_"] button{ background:var(--hover) !important; }
[class*="st-key-chatsel_"] button > div, [class*="st-key-chatact_"] button > div{ justify-content:flex-start; width:100%; min-width:0; }
[class*="st-key-chatsel_"] button p, [class*="st-key-chatact_"] button p{ width:100%; text-align:left; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
[class*="st-key-deletechat_"] button{ border-color:transparent !important; padding:0 !important; width:100%; }
[class*="st-key-deletechat_"] button p{ color:var(--muted); font-size:1.1rem; }
[class*="st-key-deletechat_"] button:hover p{ color:var(--text); }

/* Home */
.kv-home{ padding-top:16vh; }
.kv-home div{ font-size:2rem; font-weight:600; line-height:1.2; }
.kv-home p{ color:var(--muted); font-size:1.02rem; margin:.5rem 0 1rem; }
.st-key-suggestions{ gap:0 !important; padding-top:.6rem; }
.st-key-suggestions [data-testid="stButton"] button{ width:100%; justify-content:flex-start; border:0; border-bottom:1px solid var(--line); border-radius:0; padding:.55rem .1rem; min-height:2.9rem; }
.st-key-suggestions [data-testid="stButton"], .st-key-suggestions [data-testid="stElementContainer"]{ width:100% !important; }
.st-key-suggestions button > div{ justify-content:flex-start; }
.st-key-suggestions button p{ color:#c9c9c9; font-size:1rem; text-align:left; }
.st-key-suggestions button:hover p{ color:var(--text); }
.stApp .st-key-suggestions [data-testid="stButton"] button:hover, .stApp .st-key-suggestions[data-testid="stButton"] button:hover, .stApp .st-key-suggestions button:hover{ background:transparent !important; }

/* Question box */
[data-testid="stChatInput"]{ background:var(--raised) !important; border:1px solid #3a3a3a !important; border-radius:12px !important; box-shadow:none !important; }
[data-testid="stChatInput"]:focus-within{ border-color:#7a7a7a !important; }
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] div{ background:transparent !important; border-color:transparent !important; box-shadow:none !important; }
[data-testid="stChatInput"] textarea{ color:var(--text) !important; caret-color:var(--text); font-size:1rem !important; }
[data-testid="stChatInput"] textarea::placeholder{ color:var(--muted) !important; opacity:1; }
[data-testid="stChatInputSubmitButton"]{ background:var(--text) !important; border-radius:8px !important; }
[data-testid="stChatInputSubmitButton"] *{ color:#000 !important; }
[data-testid="stChatInputSubmitButton"]:disabled{ background:#333 !important; }
[data-testid="stChatInputSubmitButton"]:disabled *{ color:#8a8a8a !important; }

/* Conversation */
[data-testid="stChatMessage"]{ background:transparent !important; border:0; padding:0; gap:0; }
[data-testid="stChatMessage"] > :first-child:not([data-testid="stChatMessageContent"]){ display:none; }
[data-testid="stChatMessageContent"]{ margin:0; padding:0; }
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li{ font-size:1.03rem; line-height:1.7; }
[data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2, [data-testid="stChatMessage"] h3, [data-testid="stChatMessage"] h4{
  font-size:1.15rem; font-weight:600; line-height:1.35; padding:.7rem 0 .2rem; }
.kv-q{ font-size:1.5rem; font-weight:600; line-height:1.3; white-space:pre-wrap; scroll-margin-top:4.5rem; }
.kv-gap{ border-top:1px solid var(--line); margin:1.4rem 0 1rem; }
.kv-cite{ font-size:.8em; color:var(--link) !important; text-decoration:none; padding:0 .15em; }
[data-testid="stChatMessage"] code{ background:var(--raised); color:var(--text); }
[data-testid="stChatMessage"] pre{ background:var(--raised) !important; border:1px solid var(--line); border-radius:8px; }
[data-testid="stChatMessage"] table{ border-collapse:collapse; }
[data-testid="stChatMessage"] td, [data-testid="stChatMessage"] th{ border:1px solid var(--line) !important; padding:.45rem .7rem; }
.kv-note{ color:var(--muted) !important; font-size:1rem; line-height:1.6; }

/* Sources */
.kv-src-head{ font-weight:600; font-size:1rem; padding-top:.5rem; }
[id^="kv-src-"]{ display:block; scroll-margin-top:6rem; }
[class*="st-key-srcbox_"]{ gap:0 !important; }
[class*="st-key-read_article_"] button{ width:100%; justify-content:flex-start !important; border:0 !important; border-bottom:1px solid var(--line) !important; border-radius:0 !important; padding:.5rem .1rem !important; }
[class*="st-key-read_article_"] button > div{ justify-content:flex-start; min-width:0; width:100%; }
[class*="st-key-read_article_"] button p{ text-align:left; color:#c9c9c9; width:100%; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
[class*="st-key-read_article_"] button:hover p{ color:var(--text); }
.stApp [class*="st-key-read_article_"] [data-testid="stButton"] button:hover, .stApp [class*="st-key-read_article_"][data-testid="stButton"] button:hover, .stApp [class*="st-key-read_article_"] button:hover{ background:transparent !important; }

/* Article panel */
.st-key-reader{ border-left:1px solid var(--line); padding-left:1.5rem; }
[data-testid="stColumn"]:has(.st-key-reader){ position:sticky; top:4.5rem; align-self:flex-start; max-height:calc(100vh - 12rem); overflow-y:auto; }
.kv-read-title{ font-size:1.3rem; font-weight:600; line-height:1.3; }
.kv-read-img{ max-width:100%; border-radius:6px; margin:.3rem 0 .6rem; }
.st-key-reader iframe{ border:1px solid var(--line) !important; border-radius:8px; }

@media (max-width:640px){ .block-container{ padding:3.5rem 1rem 1.5rem; } .kv-home{ padding-top:8vh; } .kv-home div{ font-size:1.6rem; } .kv-q{ font-size:1.25rem; }
  .st-key-reader{ border-left:0; padding-left:0; } [data-testid="stColumn"]:has(.st-key-reader){ position:static; max-height:none; } }
</style>
"""


def inject_theme():
    st.markdown(_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Static layout pieces
# --------------------------------------------------------------------------
def _short(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def render_home():
    st.markdown('<div class="kv-home"><div role="heading" aria-level="1">What do you want to know?</div>'
                '<p>Answers come from Wikipedia, with the articles they used.</p></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Answers & sources
# --------------------------------------------------------------------------
_CITE_GROUP = re.compile(r"\[(\s*(?:Sources?\s*)?\d+(?:\s*,\s*(?:Sources?\s*)?\d+)*\s*)\](?!\()", re.I)
_NUM = re.compile(r"\d+")


def format_answer_html(answer_text: str, n_sources: int = 0, uid: int = 0) -> str:
    """Turn "[Source 2]" into a small link to that source. Numbers that match no source are left out."""
    def repl(m):
        nums = [int(n) for n in _NUM.findall(m.group(1))]
        if "source" not in m.group(1).lower() and not all(1 <= n <= n_sources for n in nums):
            return m.group(0)          # ordinary brackets such as [1945]
        return "".join(f'<a class="kv-cite" href="#kv-src-{uid}-{n}" target="_self">[{n}]</a>'
                       for n in nums if 1 <= n <= n_sources)
    return _CITE_GROUP.sub(repl, answer_text)


def render_question(text: str, uid: int = 0):
    st.markdown(f'<div class="kv-q" id="kv-q-{uid}">{html.escape(text)}</div>', unsafe_allow_html=True)


def scroll_to_question(uid: int):
    """Show the newest question at the top, so you read the answer from its start and not its end."""
    script = ("<script>[60,250,600].forEach(function(t){setTimeout(function(){"
              f"var q=document.getElementById('kv-q-{uid}');if(q)q.scrollIntoView({{block:'start'}});}},t);}});</script>")
    try:
        st.html(script, unsafe_allow_javascript=True)
    except TypeError:
        pass          # older Streamlit: the page just stays where it is


def render_answer(answer_text: str, n_sources: int = 0, uid: int = 0):
    st.markdown(format_answer_html(answer_text, n_sources, uid), unsafe_allow_html=True)


def render_sources(sources, uid: int = 0):
    """Plain numbered list. Clicking a title opens the article next to the answer."""
    if not sources:
        return
    st.markdown('<div class="kv-src-head">Sources</div>', unsafe_allow_html=True)
    with st.container(key=f"srcbox_{uid}"):
        for i, source in enumerate(sources, 1):
            title = str(source.get("title") or f"Source {i}")
            url = str(source.get("url") or "")
            st.markdown(f'<span id="kv-src-{uid}-{i}"></span>', unsafe_allow_html=True)
            if st.button(_plain_label(f"{i}.  {title}"), key=f"read_article_{uid}_{i}", disabled=not url,
                         use_container_width=True):
                st.session_state.article_url = url
                st.session_state.article_title = title
                st.session_state.article_open = True
                st.session_state.article_full = False
                st.session_state.article_html = ""
                st.session_state.article_error = ""
                st.rerun()


def answer_markdown(question: str, answer: str, sources) -> str:
    lines = [f"# {question}", "", answer, "", "## Sources", ""]
    for i, source in enumerate(sources, 1):
        title = str(source.get("title") or f"Source {i}")
        url = str(source.get("url") or "")
        lines.append(f"{i}. [{title}]({url})" if url else f"{i}. {title}")
    return "\n".join(lines) + "\n"


def render_save_answer(question: str, answer: str, sources, uid: int = 0):
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:40] or "answer"
    st.download_button("Save answer", data=answer_markdown(question, answer, sources),
                       file_name=f"knowvia-{slug}.md", mime="text/markdown", key=f"dl_{uid}")


# --------------------------------------------------------------------------
# Article reader (fetches the cited Wikipedia page for the side panel)
# This is frontend-only: it needs just the source URL, not the database.
# --------------------------------------------------------------------------
WIKI_USER_AGENT = "Knowvia/1.0 (Streamlit research workspace)"
ARTICLE_ERROR_TEXT = ("This article couldn't be loaded here. "
                      "Use the button below to open it on Wikipedia.")


def _wikipedia_title_from_url(url: str):
    """Return (host, page title) for a Wikipedia article URL, or raise ValueError."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not (host == "wikipedia.org" or host.endswith(".wikipedia.org")) or not parsed.path.startswith("/wiki/"):
        raise ValueError("Not a Wikipedia article URL")
    title = unquote(parsed.path[len("/wiki/"):])
    if not title:
        raise ValueError("Missing article title")
    return host, title


def _wiki_get_json(url: str, timeout: int = 8) -> dict:
    request = Request(url, headers={"User-Agent": WIKI_USER_AGENT, "Accept": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _safe_image(url) -> str:
    """Only allow images served by Wikimedia."""
    url = str(url or "")
    return url if url.startswith("https://upload.wikimedia.org/") else ""


@st.cache_data(show_spinner=False, ttl=600)
def _fetch_wikipedia_summary(host: str, title: str) -> dict:
    """Short summary + thumbnail for an article. Returns {} on any failure (cached briefly so we don't retry every rerun)."""
    try:
        data = _wiki_get_json(f"https://{host}/api/rest_v1/page/summary/{quote(title, safe='')}?redirect=true", timeout=5)
        return dict(title=str(data.get("title") or title.replace("_", " ")),
                    description=str(data.get("description") or ""),
                    extract=str(data.get("extract") or ""),
                    image=_safe_image((data.get("thumbnail") or {}).get("source")))
    except Exception:
        return {}


def get_wikipedia_summary(url: str):
    """Summary dict for a Wikipedia URL, or None when it isn't available."""
    try:
        host, title = _wikipedia_title_from_url(url)
    except ValueError:
        return None
    return _fetch_wikipedia_summary(host, title) or None


@st.cache_data(show_spinner=False, ttl=1800)
def _fetch_featured(day: str) -> dict:
    try:
        tfa = _wiki_get_json(f"https://en.wikipedia.org/api/rest_v1/feed/featured/{day}", timeout=3).get("tfa") or {}
        return dict(title=str(tfa.get("normalizedtitle") or tfa.get("title") or "").replace("_", " "),
                    extract=str(tfa.get("extract") or ""),
                    image=_safe_image((tfa.get("thumbnail") or {}).get("source")))
    except Exception:
        return {}


def get_featured_article():
    """Wikipedia's featured article of the day (falls back to yesterday's), or None."""
    today = datetime.now(timezone.utc).date()
    for day in (today, today - timedelta(days=1)):
        item = _fetch_featured(day.strftime("%Y/%m/%d"))
        if item.get("title"):
            return item
    return None


FALLBACK_TOPICS = ["Coral reef", "Black hole", "Silk Road", "Aurora", "Octopus", "Fibonacci sequence",
                   "Printing press", "Great Barrier Reef"]


def random_wikipedia_title() -> str:
    try:
        title = _wiki_get_json("https://en.wikipedia.org/api/rest_v1/page/random/summary", timeout=4).get("title")
        if title:
            return str(title)
    except Exception:
        pass
    return random.choice(FALLBACK_TOPICS)


@st.cache_data(show_spinner=False, ttl=3600)
def _fetch_wikipedia_html(host: str, title: str) -> str:
    params = urlencode(dict(action="parse", page=title, prop="text", format="json", formatversion=2,
                            redirects=1, disableeditsection=1, disablelimitreport=1))
    data = _wiki_get_json(f"https://{host}/w/api.php?{params}", timeout=10)
    if "error" in data:
        raise ValueError(data["error"].get("info", "Article not found"))
    # <base> makes Wikipedia's relative links/images work inside the reader iframe and opens links in a new tab
    text = re.sub(r"<script\b.*?</script>", "", data["parse"]["text"], flags=re.S | re.I)   # never embed scripts
    return f'<base href="https://{host}/" target="_blank">' + text


def load_wikipedia_article(url: str):
    """Fill st.session_state.article_html, or article_error if the page can't be loaded."""
    try:
        host, title = _wikipedia_title_from_url(url)
        st.session_state.article_html = _fetch_wikipedia_html(host, title)
        st.session_state.article_error = ""
    except Exception:
        st.session_state.article_html = ""
        st.session_state.article_error = ARTICLE_ERROR_TEXT


_ARTICLE_COLORS = dict(text="#ededed", muted="#9b9b9b", link="#8ab4f8", border="#2a2a2a", panel="#171717", accent="#2a2a2a")

_ARTICLE_CSS = """
<style>
:root{color-scheme:dark}
body{font:15px/1.7 system-ui,-apple-system,'Segoe UI',Roboto,Arial,sans-serif;color:@text@;margin:0;padding:16px 20px 20px;background:#0a0a0a}
h1,h2,h3,h4{font-weight:600;line-height:1.3;color:@text@}
h2{font-size:1.35rem;margin:1.6em 0 .5em;padding-bottom:.3em;border-bottom:1px solid @border@}
h3{font-size:1.1rem;margin:1.3em 0 .4em}
p{margin:.7em 0}
a{color:@link@;text-decoration:underline;text-decoration-color:@border@;text-underline-offset:2px}
a:hover{text-decoration-color:@link@}
sup{line-height:0;font-size:.7em} sup a{text-decoration:none}
img{max-width:100%;height:auto;border-radius:4px}
figure,.thumb{margin:1em 0}
figcaption,.thumbcaption{font-size:.82rem;color:@muted@;line-height:1.5}
table{border-collapse:collapse;max-width:100%}
td,th{border:1px solid @border@;padding:6px 8px;font-size:.88rem}
th{background:@panel@;font-weight:600}
/* Wikipedia ships its own inline colours/floats; force them to follow the Knowvia theme and the narrow panel */
.mw-parser-output [style*="color"], .mw-parser-output [style*="background"]{background:transparent !important;color:inherit !important}
.mw-parser-output a{color:@link@ !important}
.mw-parser-output .infobox, .mw-parser-output .infobox_v2, .mw-parser-output .tright, .mw-parser-output .floatright,
.mw-parser-output [style*="float"], .mw-parser-output figure{float:none !important;clear:both;width:100% !important;max-width:100% !important;margin:1em 0 !important}
.mw-parser-output .infobox, .mw-parser-output .infobox_v2{background:@panel@ !important;color:@text@ !important;font-size:.85rem}
.mw-parser-output .infobox *{background-color:transparent !important;color:inherit !important}
.mw-parser-output .infobox a{color:@link@ !important}
.hatnote{color:@muted@;font-size:.85rem;font-style:italic}
blockquote{margin:1em 0;padding:.2em 1em;border-left:3px solid @accent@;color:@muted@}
ul,ol{padding-left:1.3em}
hr{border:0;border-top:1px solid @border@}
.mw-editsection,.navbox,.vertical-navbox,.metadata,.mw-references-wrap,.ambox,.sistersitebox,.noprint,.mw-empty-elt,.sidebar,.sidebar-collapse{display:none !important}
</style>
"""


def show_html_frame(content: str, height: int):
    """Embed an HTML string in an iframe (st.iframe on new Streamlit, components.html on older versions)."""
    if hasattr(st, "iframe"):
        st.iframe(content, height=height)
    else:
        components.html(content, height=height, scrolling=True)


def _article_css() -> str:
    css = _ARTICLE_CSS
    for name, value in _ARTICLE_COLORS.items():
        css = css.replace(f"@{name}@", value)
    return css


# --------------------------------------------------------------------------
# States
# --------------------------------------------------------------------------
def render_loading():
    st.markdown('<div class="kv-note">Searching Wikipedia…</div>', unsafe_allow_html=True)


def render_empty():
    st.markdown('<div class="kv-note">Nothing useful came up. Try different or more specific words.</div>',
                unsafe_allow_html=True)


def render_error():
    st.markdown('<div class="kv-note">That didn’t work: the AI service gave no answer. Ask again in a moment. '
                'The exact error is in the terminal.</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Saved chats (session_state + JSON file next to this file)
# --------------------------------------------------------------------------
CHATS_FILE = Path(__file__).with_name("curio_chats.json")
MAX_SAVED_CHATS = 50


def load_chats() -> list:
    try:
        data = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
        return [c for c in data if isinstance(c, dict) and c.get("id") and c.get("messages")][:MAX_SAVED_CHATS]
    except Exception:
        return []


def persist_chats():
    try:
        CHATS_FILE.write_text(json.dumps(st.session_state.chats, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass          # read-only filesystem: chats still live in st.session_state for this session


def chat_title(messages) -> str:
    first = next((m["content"] for m in messages if m["role"] == "user"), "Untitled chat")
    return _short(first, 48)


def save_current_chat():
    """Store/update the active conversation in the saved list (most recent first). Empty chats are not saved."""
    msgs = st.session_state.messages
    if not msgs:
        return
    chats, cid = st.session_state.chats, st.session_state.chat_id
    entry = next((c for c in chats if c["id"] == cid), None)
    if entry is None:
        entry = dict(id=cid)
    else:
        chats.remove(entry)
    entry["title"] = chat_title(msgs)
    entry["messages"] = copy.deepcopy(msgs)
    chats.insert(0, entry)
    del chats[MAX_SAVED_CHATS:]
    persist_chats()


def start_new_chat():
    save_current_chat()
    st.session_state.messages = []
    st.session_state.pending = None
    st.session_state.chat_id = uuid.uuid4().hex
    st.session_state.article_open = False


def open_chat(chat_id: str):
    save_current_chat()
    chat = next((c for c in st.session_state.chats if c["id"] == chat_id), None)
    if chat:
        st.session_state.messages = copy.deepcopy(chat["messages"])
        st.session_state.chat_id = chat_id
        st.session_state.pending = None
        st.session_state.article_open = False


def _plain_label(text: str) -> str:
    """Escape markdown characters so a chat title is shown literally on a button."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!~$<>|])", r"\\\1", text)


def delete_saved_chat(chat_id: str):
    """Delete a saved chat and clear it if it is currently open."""
    st.session_state.chats = [
        c for c in st.session_state.chats if c.get("id") != chat_id
    ]
    if st.session_state.chat_id == chat_id:
        st.session_state.messages = []
        st.session_state.chat_id = uuid.uuid4().hex
        st.session_state.pending = None
        st.session_state.article_open = False
    st.session_state.pending_delete_chat_id = None
    persist_chats()


def render_saved_chats():
    chats = st.session_state.chats
    if not chats:
        return
    st.markdown('<div class="kv-side-note">Chats</div>', unsafe_allow_html=True)

    opts = dict(key="chatlist", border=False)
    if len(chats) > 8:
        opts["height"] = 400
    try:
        box = st.container(**opts)
    except TypeError:
        box = st.container()

    with box:
        for c in chats:
            cid = c["id"]
            active = cid == st.session_state.chat_id and bool(st.session_state.messages)
            with st.container():
                title_col, delete_col = st.columns([0.84, 0.16], gap=None)
                with title_col:
                    key = f"{'chatact' if active else 'chatsel'}_{cid}"
                    if st.button(
                        _plain_label(c["title"]),
                        key=key,
                        use_container_width=True,
                        help=c["title"],
                    ):
                        open_chat(cid)
                        st.rerun()

                with delete_col:
                    if st.button("×", key=f"deletechat_{cid}", help="Delete saved chat"):
                        st.session_state.pending_delete_chat_id = cid
                        st.rerun()

                if st.session_state.get("pending_delete_chat_id") == cid:
                    st.caption("Delete this saved chat?")
                    yes_col, no_col = st.columns(2, gap="small")
                    with yes_col:
                        if st.button("Delete", key=f"confirmdelete_{cid}", use_container_width=True):
                            delete_saved_chat(cid)
                            st.rerun()
                    with no_col:
                        if st.button("Cancel", key=f"canceldelete_{cid}", use_container_width=True):
                            st.session_state.pending_delete_chat_id = None
                            st.rerun()


# ==========================================================================
# APP
# ==========================================================================
SUGGESTIONS = ["What is artificial intelligence?", "Explain photosynthesis.",
               "Who was Albert Einstein?", "What is quantum computing?"]


def render_suggestions():
    """Plain list of example questions; a click asks the question."""
    with st.container(key="suggestions"):
        for i, question_text in enumerate(SUGGESTIONS):
            if st.button(question_text, key=f"sugg_{i}", use_container_width=True):
                ask(question_text)
        if st.button("Pick a random article", key="sugg_random", use_container_width=True):
            ask(f"Tell me about {random_wikipedia_title()}.")
        featured = get_featured_article()      # last, so a slow feed never delays the rest of the page
        if featured and st.button(_plain_label(f"Today on Wikipedia: {featured['title']}"), key="today_ask",
                                  use_container_width=True):
            ask(f"Tell me about {featured['title']}.")


def ask(text: str):
    """Add the question to the chat and reload; the answer is generated at the end of the next run."""
    st.session_state.messages.append(dict(role="user", content=text))
    st.session_state.pending = text
    st.session_state.scroll_to_last = True
    st.rerun()


_STATE_DEFAULTS = {
    "messages": [],
    "pending": None,
    "chat_id": None,          # filled below
    "article_open": False,
    "article_full": False,
    "article_url": "",
    "article_title": "",
    "article_html": "",
    "article_error": "",
}
for _key, _default in _STATE_DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = copy.deepcopy(_default)
if st.session_state.chat_id is None:
    st.session_state.chat_id = uuid.uuid4().hex
if "chats" not in st.session_state:
    st.session_state.chats = load_chats()

has_messages = bool(st.session_state.messages)

inject_theme()

# Stop with a clear message if the API key or the Wikipedia database is missing.
_setup_problems = check_configuration()
if _setup_problems:
    for _problem in _setup_problems:
        st.error(_problem)
    st.stop()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown('<div class="kv-brand">Knowvia</div>', unsafe_allow_html=True)
    if st.button("New chat", use_container_width=True, key="new_chat"):
        start_new_chat()
        st.rerun()
    render_saved_chats()

# ---------------- Home page ----------------
if not has_messages:
    render_home()
    typed = st.container().chat_input("Ask a question")
    if typed:
        ask(typed)
    render_suggestions()
    st.stop()

# ---------------- Conversation ----------------
typed = st.chat_input("Ask a follow-up")       # outside any container, so it stays at the bottom of the window
if typed:
    ask(typed)

show_reader = bool(st.session_state.article_open and st.session_state.article_url)
if show_reader:
    chat_col, reader_col = st.columns([1.25, 1], gap="large")
else:
    chat_col, reader_col = st.container(), None

with chat_col:
    for idx, m in enumerate(st.session_state.messages):
        if m["role"] == "user":
            if idx > 0:
                st.markdown('<div class="kv-gap"></div>', unsafe_allow_html=True)
            render_question(m["content"], idx)
            continue
        with st.chat_message("assistant"):
            if m.get("kind") == "empty":
                render_empty()
            elif m.get("kind") == "error":
                render_error()
            else:
                sources = m.get("sources") or []
                render_answer(m["content"], len(sources), idx)
                render_sources(sources, idx)
                prev = st.session_state.messages[idx - 1] if idx > 0 else {}
                if sources:
                    render_save_answer(prev.get("content", "Answer") if prev.get("role") == "user" else "Answer",
                                       m["content"], sources, idx)
    answer_box = st.container()
    if st.session_state.pop("scroll_to_last", False):
        last = [i for i, m in enumerate(st.session_state.messages) if m["role"] == "user"]
        if last:
            scroll_to_question(last[-1])

if reader_col is not None:
    with reader_col, st.container(key="reader"):
        article_url = st.session_state.article_url
        summary = get_wikipedia_summary(article_url)
        show_full = bool(st.session_state.article_full or not summary)   # no summary -> straight to full article
        head_l, head_r = st.columns([3, 1], vertical_alignment="center")
        with head_l:
            st.markdown(f'<div class="kv-read-title">'
                        f'{html.escape(st.session_state.article_title or "Wikipedia article")}</div>',
                        unsafe_allow_html=True)
        with head_r:
            if st.button("Close", key="close_article", use_container_width=True):
                st.session_state.article_open = False
                st.rerun()

        if show_full:
            if not st.session_state.article_html and not st.session_state.article_error:
                with st.spinner("Loading article…"):
                    load_wikipedia_article(article_url)
            if st.session_state.article_html:
                show_html_frame(_article_css() + st.session_state.article_html, height=560)
            else:
                st.markdown(f'<div class="kv-note">{html.escape(st.session_state.article_error)}</div>',
                            unsafe_allow_html=True)
        else:
            extract = html.escape(" ".join(summary.get("extract", "").split()))
            image = summary.get("image", "")
            st.markdown((f'<img class="kv-read-img" src="{html.escape(image, quote=True)}" alt="">' if image else "")
                        + f'<p>{extract}</p>', unsafe_allow_html=True)

        if summary:
            if st.button("Show summary" if show_full else "Read full article", key="reader_toggle",
                         use_container_width=True):
                st.session_state.article_full = not show_full
                st.rerun()
        st.link_button("Open on Wikipedia", article_url, use_container_width=True)

# ---------------- Answer the newest question ----------------
question = st.session_state.pending
st.session_state.pending = None

if question:
    with answer_box:
        render_loading()
        # hide what is left of the previous page (such as the home page list) while the answer is prepared
        st.markdown('<style>.block-container [data-stale="true"]{display:none !important}</style>', unsafe_allow_html=True)
    try:
        # earlier messages (everything before the question just added) enable follow-ups
        result = search_and_answer(question, st.session_state.messages[:-1])
        if not result.get("answer"):
            st.session_state.messages.append(dict(role="assistant", content="", sources=[], kind="empty"))
        else:
            st.session_state.messages.append(dict(role="assistant", content=result["answer"],
                                                  sources=result.get("sources") or [], kind="answer"))
    except Exception as _err:
        print(f"[Knowvia] answer failed: {type(_err).__name__}: {_err}", file=sys.stderr)
        st.session_state.messages.append(dict(role="assistant", content="", sources=[], kind="error"))
    save_current_chat()
    st.session_state.scroll_to_last = True
    st.rerun()
