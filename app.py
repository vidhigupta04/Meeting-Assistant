import os
import tempfile
import time
 
import streamlit as st
from dotenv import load_dotenv
 
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.rag_engine import build_rag_chain, ask_question
 
load_dotenv()
 
st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)
 
# ---------------------------------------------------------------- styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500&display=swap');
 
:root {
    --ink: #12102B;
    --panel: #1D1A3F;
    --line: #34307A;
    --violet: #7C6CFF;
    --mint: #3EE0C5;
    --text: #F2EFFF;
    --muted: #A9A4D6;
}
 
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: var(--ink); color: var(--text); }
section[data-testid="stSidebar"] { background: var(--panel); border-right: 1px solid var(--line); }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.02em; }
 
/* The one animated moment: a flowing gradient headline */
.hero {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: clamp(2rem, 5vw, 3.4rem);
    line-height: 1.1;
    background: linear-gradient(90deg, #7C6CFF, #3EE0C5, #7C6CFF);
    background-size: 200% auto;
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: flow 6s linear infinite;
    margin-bottom: 0.2rem;
}
@keyframes flow { to { background-position: 200% center; } }
.sub { color: var(--muted); margin-bottom: 1.6rem; }
 
.title-card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-left: 4px solid var(--mint);
    border-radius: 10px;
    padding: 1rem 1.3rem;
    margin: 0.5rem 0 1rem 0;
}
.title-card h2 { margin: 0; font-size: 1.5rem; }
 
.stat {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 0.8rem 1rem;
}
.stat b { font-family: 'Space Grotesk'; font-size: 1.5rem; color: var(--mint); }
.stat span { display: block; color: var(--muted); font-size: 0.85rem; }
 
.stButton > button, .stDownloadButton > button {
    background: var(--violet); color: white; border: 0; border-radius: 8px;
    font-weight: 500; transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-1px); box-shadow: 0 6px 18px rgba(124,108,255,.4); color: white;
}
div[data-baseweb="tab-list"] { gap: 6px; }
button[data-baseweb="tab"] { border-radius: 8px 8px 0 0; }
 
@media (prefers-reduced-motion: reduce) {
    .hero { animation: none; }
    .stButton > button, .stDownloadButton > button { transition: none; }
}
</style>
""",
    unsafe_allow_html=True,
)
 
# ---------------------------------------------------------------- state
for key, default in {
    "result": None,
    "messages": [],
    "source_label": "",
}.items():
    st.session_state.setdefault(key, default)
 
 
# ---------------------------------------------------------------- helpers
def typewriter(text: str, placeholder, delay: float = 0.012):
    """Reveal text word by word so answers feel like they're being typed."""
    shown = ""
    for word in text.split(" "):
        shown += word + " "
        placeholder.markdown(shown + "▌")
        time.sleep(delay)
    placeholder.markdown(shown)
 
 
def run_pipeline_with_ui(source: str, language: str) -> dict:
    """Same steps as run_pipeline(), with live progress for each stage."""
    steps = [
        "Downloading and splitting audio",
        "Transcribing speech",
        "Writing a title",
        "Summarizing",
        "Finding action items",
        "Finding key decisions",
        "Finding open questions",
        "Indexing for chat",
    ]
    out = {}
    progress = st.progress(0.0)
 
    with st.status("Working on your video…", expanded=True) as status:
        def tick(i):
            st.write(f"⏳ {steps[i]}")
            progress.progress(i / len(steps))
 
        tick(0)
        chunks = process_input(source)
 
        tick(1)
        out["transcript"] = transcribe_all(chunks, language)
 
        tick(2)
        out["title"] = generate_title(out["transcript"])
 
        tick(3)
        out["summary"] = summarize(out["transcript"])
 
        tick(4)
        out["action_items"] = extract_action_items(out["transcript"])
 
        tick(5)
        out["key_decisions"] = extract_key_decisions(out["transcript"])
 
        tick(6)
        out["open_questions"] = extract_questions(out["transcript"])
 
        tick(7)
        out["rag_chain"] = build_rag_chain(out["transcript"])
 
        progress.progress(1.0)
        status.update(label="Done. Your video is ready.", state="complete", expanded=False)
 
    time.sleep(0.4)
    progress.empty()
    return out
 
 
def build_report(r: dict) -> str:
    return (
        f"# {r['title']}\n\n"
        f"## Summary\n{r['summary']}\n\n"
        f"## Action items\n{r['action_items']}\n\n"
        f"## Key decisions\n{r['key_decisions']}\n\n"
        f"## Open questions\n{r['open_questions']}\n\n"
        f"## Transcript\n{r['transcript']}\n"
    )
 
 
# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 🎬 Video source")
    mode = st.radio("Input type", ["YouTube URL", "Upload file"], label_visibility="collapsed")
 
    source = None
    if mode == "YouTube URL":
        source = st.text_input("YouTube URL", placeholder="https://youtube.com/watch?v=…")
    else:
        up = st.file_uploader(
            "Audio or video file",
            type=["mp3", "wav", "m4a", "mp4", "mkv", "webm", "mov"],
        )
        if up is not None:
            suffix = os.path.splitext(up.name)[1]
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(up.getbuffer())
            tmp.close()
            source = tmp.name
 
    language = st.selectbox("Spoken language", ["english", "hinglish"])
 
    go = st.button("Analyze video", use_container_width=True, disabled=not source)
 
    if st.session_state.result:
        st.divider()
        st.download_button(
            "Download report (.md)",
            build_report(st.session_state.result),
            file_name="video_report.md",
            use_container_width=True,
        )
        if st.button("Start over", use_container_width=True):
            st.session_state.result = None
            st.session_state.messages = []
            st.rerun()
 
# ---------------------------------------------------------------- main
st.markdown('<div class="hero">AI Video Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub">Turn any video into a summary, action items and a chat you can ask questions.</div>',
    unsafe_allow_html=True,
)
 
if go and source:
    try:
        st.session_state.result = run_pipeline_with_ui(source, language)
        st.session_state.messages = []
        st.session_state.source_label = source
        st.toast("Analysis complete", icon="✅")
    except Exception as e:
        st.error(f"Something went wrong while processing the video: {e}")
 
result = st.session_state.result
 
if not result:
    st.info("Paste a YouTube link or upload a file in the sidebar, then choose Analyze video.")
    st.stop()
 
# Title + quick stats
st.markdown(
    f'<div class="title-card"><h2>{result["title"]}</h2></div>',
    unsafe_allow_html=True,
)
words = len(result["transcript"].split())
c1, c2, c3 = st.columns(3)
c1.markdown(f'<div class="stat"><b>{words:,}</b><span>words transcribed</span></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="stat"><b>~{max(1, round(words / 150))} min</b><span>estimated speaking time</span></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="stat"><b>{language.title()}</b><span>language</span></div>', unsafe_allow_html=True)
st.write("")
 
tab_sum, tab_act, tab_dec, tab_q, tab_tr, tab_chat = st.tabs(
    ["📋 Summary", "✅ Action items", "🔑 Decisions", "❓ Open questions", "📝 Transcript", "💬 Chat"]
)
 
with tab_sum:
    st.markdown(result["summary"])
with tab_act:
    st.markdown(result["action_items"])
with tab_dec:
    st.markdown(result["key_decisions"])
with tab_q:
    st.markdown(result["open_questions"])
with tab_tr:
    st.text_area("Full transcript", result["transcript"], height=400, label_visibility="collapsed")
 
with tab_chat:
    st.caption("Ask anything about the video. Answers come from the transcript.")
 
    if not st.session_state.messages:
        suggestions = [
            "What were the main points?",
            "Who is responsible for what?",
            "What was decided?",
        ]
        cols = st.columns(len(suggestions))
        for col, s in zip(cols, suggestions):
            if col.button(s, key=f"sugg_{s}", use_container_width=True):
                st.session_state.pending = s
                st.rerun()
 
    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🤖"):
            st.markdown(m["content"])
 
    question = st.chat_input("Ask about the video…")
    question = question or st.session_state.pop("pending", None)
 
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(question)
 
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Searching the transcript…"):
                try:
                    answer = ask_question(result["rag_chain"], question)
                except Exception as e:
                    answer = f"I couldn't answer that: {e}"
            typewriter(str(answer), st.empty())
 
        st.session_state.messages.append({"role": "assistant", "content": str(answer)})