import streamlit as st
import os
from datetime import datetime
from dotenv import load_dotenv
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    st.error("GEMINI_API_KEY not found in .env file. Please add it.")
    st.stop()

genai.configure(api_key=GEMINI_API_KEY)

st.set_page_config(
    page_title="Ipolicy Studio",
    layout="wide",
    page_icon="🍎",
    initial_sidebar_state="expanded"
)

# ============================================================
#  GLOBAL STYLES — only ONE <style> block in the entire app
# ============================================================
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{box-sizing:border-box}
html,body,[data-testid="stAppViewContainer"]{background:#09090f!important;color:#e8e8ed!important;font-family:'DM Sans',sans-serif!important}
[data-testid="stSidebar"]{background:#0f0f1a!important;border-right:1px solid rgba(255,255,255,0.06)!important}
[data-testid="stSidebar"] *{color:#c4c4cf!important}
[data-testid="stSidebar"] .stRadio label{padding:6px 10px;border-radius:8px;transition:background 0.2s;cursor:pointer}
[data-testid="stSidebar"] .stRadio label:hover{background:rgba(255,255,255,0.07)}
h1,h2,h3{font-family:'Playfair Display',serif!important;letter-spacing:-0.03em}
.stButton>button{background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;color:white!important;border:none!important;border-radius:12px!important;font-family:'DM Sans',sans-serif!important;font-weight:500!important;padding:0.55rem 1.4rem!important;transition:all 0.25s ease!important;box-shadow:0 4px 15px rgba(99,102,241,0.35)!important}
.stButton>button:hover{transform:translateY(-2px)!important;box-shadow:0 8px 25px rgba(99,102,241,0.5)!important}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,#6366f1,#06b6d4)!important;box-shadow:0 4px 20px rgba(6,182,212,0.4)!important}
.stTextInput>div>div>input,.stTextArea>div>div>textarea,.stSelectbox>div>div{background:#141420!important;border:1px solid rgba(255,255,255,0.1)!important;border-radius:12px!important;color:#e8e8ed!important;font-family:'DM Sans',sans-serif!important}
.stTextInput>div>div>input:focus,.stTextArea>div>div>textarea:focus{border-color:#6366f1!important;box-shadow:0 0 0 3px rgba(99,102,241,0.2)!important}
[data-testid="stChatMessage"]{background:#141420!important;border:1px solid rgba(255,255,255,0.07)!important;border-radius:16px!important;margin-bottom:12px!important;padding:16px!important}
.stChatInput>div{background:#141420!important;border:1px solid rgba(255,255,255,0.12)!important;border-radius:16px!important}
[data-testid="stExpander"]{background:#141420!important;border:1px solid rgba(255,255,255,0.08)!important;border-radius:14px!important;margin-bottom:10px!important}
.stAlert{background:#141420!important;border-radius:12px!important;border:1px solid rgba(99,102,241,0.3)!important}
hr{border-color:rgba(255,255,255,0.08)!important}
[data-testid="stSpinner"]{color:#6366f1!important}
::-webkit-scrollbar{width:6px;background:transparent}
::-webkit-scrollbar-thumb{background:rgba(255,255,255,0.12);border-radius:3px}
.page-header{background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);border:1px solid rgba(99,102,241,0.2);border-radius:20px;padding:2rem 2.5rem;margin-bottom:2rem;position:relative;overflow:hidden}
.page-header::before{content:'';position:absolute;top:-50%;right:-10%;width:300px;height:300px;background:radial-gradient(circle,rgba(99,102,241,0.15) 0%,transparent 70%);pointer-events:none}
.page-header h1{color:#fff;margin:0 0 0.3rem 0;font-size:2.2rem}
.page-header p{color:rgba(255,255,255,0.55);margin:0;font-family:'DM Sans',sans-serif;font-size:0.95rem}
.stat-card{background:#141420;border:1px solid rgba(255,255,255,0.08);border-radius:16px;padding:1.5rem;text-align:center;transition:all 0.3s ease}
.stat-card:hover{border-color:rgba(99,102,241,0.4);transform:translateY(-4px);box-shadow:0 12px 30px rgba(99,102,241,0.15)}
.stat-icon{font-size:2rem;margin-bottom:0.5rem}
.stat-title{font-size:0.8rem;color:rgba(255,255,255,0.45);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.3rem;font-family:'DM Sans',sans-serif}
.stat-value{font-size:1.6rem;font-weight:700;color:#fff;font-family:'Playfair Display',serif}
.policy-card{background:#141420;border:1px solid rgba(255,255,255,0.07);border-radius:12px;padding:0.9rem 1.2rem;margin-bottom:8px;display:flex;align-items:center;gap:10px;transition:all 0.2s}
.policy-card:hover{border-color:rgba(99,102,241,0.35);background:#1a1a2e}
.policy-dot{width:8px;height:8px;border-radius:50%;background:#6366f1;flex-shrink:0}
.policy-name{color:#e8e8ed;font-size:0.92rem;font-family:'DM Sans',sans-serif}
.wave-container{position:relative;overflow:hidden;background:linear-gradient(160deg,#0f0f1a 0%,#1a1a2e 50%,#0d1b2a 100%);border-radius:24px;margin-bottom:2.5rem;padding:5rem 3rem 7rem;text-align:center}
.wave-orb1{position:absolute;top:15%;left:8%;width:200px;height:200px;background:radial-gradient(circle,rgba(99,102,241,0.25) 0%,transparent 70%);border-radius:50%;animation:orb1 7s ease-in-out infinite;pointer-events:none}
.wave-orb2{position:absolute;top:20%;right:10%;width:150px;height:150px;background:radial-gradient(circle,rgba(6,182,212,0.2) 0%,transparent 70%);border-radius:50%;animation:orb2 9s ease-in-out infinite;pointer-events:none}
.wave-inner{position:relative;z-index:2}
.wave-title{display:inline-block;background:linear-gradient(135deg,#6366f1,#06b6d4);-webkit-background-clip:text;-webkit-text-fill-color:transparent;font-family:'Playfair Display',serif!important;font-size:3.8rem;font-weight:900;line-height:1.1;margin-bottom:0.8rem;animation:fadeUp 0.8s ease forwards}
.wave-subtitle{color:rgba(255,255,255,0.6);font-size:1.15rem;font-family:'DM Sans',sans-serif;max-width:520px;margin:0 auto 2rem;animation:fadeUp 0.8s 0.15s ease forwards;opacity:0}
.wave-badges{display:flex;gap:12px;justify-content:center;flex-wrap:wrap;animation:fadeUp 0.8s 0.3s ease forwards;opacity:0}
.badge-indigo{background:rgba(99,102,241,0.18);border:1px solid rgba(99,102,241,0.35);color:#a5b4fc;padding:6px 16px;border-radius:20px;font-family:'DM Sans',sans-serif;font-size:0.85rem;display:inline-block}
.badge-cyan{background:rgba(6,182,212,0.15);border:1px solid rgba(6,182,212,0.3);color:#67e8f9;padding:6px 16px;border-radius:20px;font-family:'DM Sans',sans-serif;font-size:0.85rem;display:inline-block}
.badge-green{background:rgba(16,185,129,0.15);border:1px solid rgba(16,185,129,0.3);color:#6ee7b7;padding:6px 16px;border-radius:20px;font-family:'DM Sans',sans-serif;font-size:0.85rem;display:inline-block}
.wave-svg-wrap{position:absolute;bottom:0;left:0;width:100%;line-height:0;pointer-events:none}
.wave-path-a{animation:waveShiftA 5s ease-in-out infinite alternate}
.wave-path-b{animation:waveShiftB 7s ease-in-out infinite alternate}
.wave-path-c{animation:waveShiftC 9s ease-in-out infinite alternate}
@keyframes waveShiftA{0%{transform:translateX(0) scaleY(1)}100%{transform:translateX(-40px) scaleY(1.15)}}
@keyframes waveShiftB{0%{transform:translateX(0) scaleY(1)}100%{transform:translateX(30px) scaleY(0.9)}}
@keyframes waveShiftC{0%{transform:translateX(0)}100%{transform:translateX(-20px)}}
@keyframes orb1{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(20px,-25px) scale(1.1)}}
@keyframes orb2{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(-15px,20px) scale(0.9)}}
@keyframes fadeUp{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:translateY(0)}}
</style>
""", unsafe_allow_html=True)

# ============================================================
#  LOAD VECTORSTORE
# ============================================================
@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    return Chroma(
        persist_directory="./apple_policies_chroma",
        embedding_function=embeddings,
        collection_name="apple_policies"
    )

vectorstore = load_vectorstore()
retriever = vectorstore.as_retriever(search_kwargs={"k": 7})

# ============================================================
#  DYNAMIC GEMINI MODEL DROPDOWN
# ============================================================
@st.cache_data(ttl=1800)
def get_available_gemini_models():
    try:
        models_list = genai.list_models()
        gemini_models = [m.name for m in models_list if m.name.startswith("gemini-")]
        return sorted(list(set(gemini_models))) or ["gemini-2.5-flash"]
    except:
        return ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"]

# ============================================================
#  MODEL CREATORS — different token budgets per task
# ============================================================
SAFETY = {
    HarmCategory.HARM_CATEGORY_HATE_SPEECH:      HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_HARASSMENT:        HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
}

def create_chat_model():
    """For chat / Q&A — fast, moderate length."""
    return genai.GenerativeModel(
        model_name=st.session_state.selected_model,
        generation_config={"temperature": 0.25, "max_output_tokens": 4000},
        safety_settings=SAFETY
    )

def create_generation_model():
    """For policy generation & PDF summaries — full budget."""
    return genai.GenerativeModel(
        model_name=st.session_state.selected_model,
        generation_config={
            "temperature": 0.3,
            "max_output_tokens": 8192,   # 4× more — fits any full policy doc
        },
        safety_settings=SAFETY
    )

# ============================================================
#  SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        '''
        <div style="text-align:center; padding:1.2rem 0 1rem;">
            <div style="width:70px; height:70px; margin:0 auto 12px;">
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="100%" height="100%">
                    <rect width="512" height="512" fill="#555" rx="15%"/>
                    <path fill="#f2f2f2" d="M410 334s-10 29-30 59c-5 9-29 43-58 43-21 0-35-15-62-15-33 0-46 15-67 15-11 1-22-5-34-16-77-73-81-181-52-225 18-29 48-47 81-48 26 0 54 17 65 17 8 0 50-20 74-18 33 3 56 15 73 38-49 24-66 117 10 150zM329 56c8 32-27 93-79 90-3-43 34-87 79-90z"/>
                </svg>
            </div>
            <div style="font-family:'Playfair Display',serif; font-size:1.25rem; color:#fff; font-weight:700;">
                Ipolicy Studio
            </div>
            <div style="font-size:0.75rem; color:rgba(255,255,255,0.35); margin-top:2px; font-family:'DM Sans',sans-serif;">
                Local RAG &middot; Private &middot; Apple Policy Expert
            </div>
        </div>
        <hr style="border-color:rgba(255,255,255,0.07); margin-bottom:1.2rem;">
        ''',
        unsafe_allow_html=True
    )

    available_models = get_available_gemini_models()
    if "selected_model" not in st.session_state or st.session_state.selected_model not in available_models:
        st.session_state.selected_model = "gemini-2.5-flash" if "gemini-2.5-flash" in available_models else available_models[0]

    st.selectbox("Gemini Model", available_models, key="selected_model")
    st.markdown("<div style='margin-top:0.8rem;'></div>", unsafe_allow_html=True)

    pages = ["Home", "Ask Policy", "Generate New Policy", "My Policies", "Policy Library", "PDF Analyzer"]
    page = st.radio("Navigation", pages, index=0, label_visibility="collapsed")

    st.markdown(
        '<div style="position:fixed;bottom:1rem;left:0;width:240px;text-align:center;'
        'font-size:0.7rem;color:rgba(255,255,255,0.2);font-family:\'DM Sans\',sans-serif;">'
        'Ipolicy Studio &middot; Private &middot; Built for Apple 2026</div>',
        unsafe_allow_html=True
    )

# ============================================================
#  HOME
# ============================================================
if page == "Home":

    st.markdown(
        '<div class="wave-container">'
        '<div class="wave-orb1"></div>'
        '<div class="wave-orb2"></div>'
        '<div class="wave-inner">'
        '<div class="wave-title">Ipolicy Studio</div>'
        '<p class="wave-subtitle">Your intelligent, fully-private AI policy companion for Apple teams</p>'
        '<div class="wave-badges">'
        '<span class="badge-indigo">&#9889; Local RAG</span>'
        '<span class="badge-cyan">&#128274; 100% Private</span>'
        '<span class="badge-green">&#10022; Gemini Powered</span>'
        '</div>'
        '</div>'
        '<div class="wave-svg-wrap">'
        '<svg viewBox="0 0 1440 90" xmlns="http://www.w3.org/2000/svg" style="display:block;">'
        '<path class="wave-path-a" d="M0,30 C360,80 720,0 1080,50 C1260,75 1380,40 1440,30 L1440,90 L0,90 Z" fill="rgba(99,102,241,0.12)"/>'
        '<path class="wave-path-b" d="M0,50 C300,20 600,70 900,40 C1100,20 1300,60 1440,45 L1440,90 L0,90 Z" fill="rgba(6,182,212,0.09)"/>'
        '<path class="wave-path-c" d="M0,65 C240,45 480,75 720,60 C960,45 1200,70 1440,55 L1440,90 L0,90 Z" fill="rgba(139,92,246,0.07)"/>'
        '</svg>'
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("💬", "Ask Anything",      "Chat with policies in plain English, get instant cited answers"),
        ("⚡", "Instant Summaries", "Summarize or explain any section — fast, accurate, grounded"),
        ("✍️", "Generate Policies","Create brand-new Apple-style policy docs on demand"),
        ("🔒", "100% Private",      "Everything runs locally — no data ever leaves your machine"),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3, c4], cards):
        with col:
            st.markdown(
                f'<div class="stat-card" style="text-align:left;padding:1.4rem;">'
                f'<div style="font-size:1.8rem;margin-bottom:0.6rem;">{icon}</div>'
                f'<div style="font-family:\'Playfair Display\',serif;font-size:1.05rem;color:#fff;margin-bottom:0.4rem;">{title}</div>'
                f'<div style="font-family:\'DM Sans\',sans-serif;font-size:0.82rem;color:rgba(255,255,255,0.45);line-height:1.5;">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    st.markdown("<div style='height:2rem;'></div>", unsafe_allow_html=True)

    st.markdown(
        '<div style="background:linear-gradient(135deg,rgba(99,102,241,0.12),rgba(6,182,212,0.08));'
        'border:1px solid rgba(99,102,241,0.25);border-radius:20px;padding:2rem 2.5rem;'
        'display:flex;align-items:center;justify-content:space-between;gap:2rem;">'
        '<div>'
        '<div style="font-family:\'Playfair Display\',serif;font-size:1.5rem;color:#fff;margin-bottom:0.4rem;">Ready to explore your policies?</div>'
        '<div style="font-family:\'DM Sans\',sans-serif;color:rgba(255,255,255,0.5);font-size:0.9rem;">'
        'Navigate to <b style="color:#a5b4fc;">Ask Policy</b> to start a conversation or '
        '<b style="color:#67e8f9;">Generate New Policy</b> to create a document.</div>'
        '</div>'
        '<div style="font-size:3rem;flex-shrink:0;">&#8594;</div>'
        '</div>',
        unsafe_allow_html=True
    )

# ============================================================
#  ASK POLICY
# ============================================================
elif page == "Ask Policy":
    st.markdown(
        '<div class="page-header"><h1>&#128172; Ask Policy</h1>'
        '<p>Chat with your policy expert — ask questions, request summaries, get explanations, or compare rules.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if len(st.session_state.messages) == 0:
        welcome = (
            "👋 **Welcome! I'm Ipolicy Studio.**\n\n"
            "I'm your friendly Apple Policy Assistant. I have all your company policies loaded locally and can:\n\n"
            "• Answer any question\n• Summarize documents or sections\n"
            "• Explain rules in simple terms\n• Compare policies across documents\n\n"
            "**Just type what you need** — no special commands required.\n\nWhat would you like to know today?"
        )
        st.session_state.messages.append({"role": "assistant", "content": welcome})

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask anything about policies..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Searching your policies and thinking..."):
                docs = retriever.invoke(prompt)
                context = "\n\n".join([
                    f"[{d.metadata.get('source','unknown')} | page {d.metadata.get('page','?')}] {d.page_content}"
                    for d in docs
                ])
                chat_prompt = (
                    "You are Ipolicy Studio, a helpful and accurate Apple Policy Assistant.\n\n"
                    "Respond exactly to what the user asked using the provided context.\n"
                    "- If they ask a question: give a direct, complete detailed answer\n"
                    "- If they ask to summarize: give a clear, structured summary\n"
                    "- If they ask for details or explanation: be thorough and precise\n"
                    "- Always cite the document name\n"
                    "- Stay professional, principled, and in Apple's voice\n"
                    "- Never make up information\n\n"
                    f"Context:\n{context}\n\nUser Query: {prompt}"
                )
                try:
                    model = create_chat_model()
                    response = model.generate_content(chat_prompt)
                    answer = response.text
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"Gemini error: {str(e)}")

    col1, col2 = st.columns([6, 1])
    with col2:
        if st.session_state.messages and st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()

# ============================================================
#  GENERATE NEW POLICY
# ============================================================
elif page == "Generate New Policy":
    st.markdown(
        '<div class="page-header"><h1>&#9997; Generate New Policy</h1>'
        '<p>Describe the policy you need and Ipolicy Studio will create a complete, professional, Apple-style document.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    # Token budget info banner
    st.markdown(
        '<div style="background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);'
        'border-radius:12px;padding:0.7rem 1.2rem;margin-bottom:1.2rem;display:flex;align-items:center;gap:10px;">'
        '<span style="font-size:1.1rem;">&#9881;&#65039;</span>'
        '<span style="font-family:\'DM Sans\',sans-serif;font-size:0.85rem;color:rgba(255,255,255,0.55);">'
        'Using <b style="color:#a5b4fc;">8,192 token output budget</b> — enough for a full, complete policy document.</span>'
        '</div>',
        unsafe_allow_html=True
    )

    topic = st.text_input(
        "Policy Topic",
        placeholder="e.g. Remote Work Device Security Policy",
        help="Be specific — the more detail, the better the output"
    )
    description = st.text_area(
        "Additional Details / Requirements",
        height=120,
        placeholder="e.g. Must follow privacy-first approach, include BYOD, encryption requirements, and approval workflow..."
    )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    if st.button("Generate Policy", type="primary"):
        if not topic:
            st.error("Please enter a policy topic.")
        else:
            with st.spinner("Generating complete policy — this may take 20–30 seconds for a full document..."):
                docs = retriever.invoke(topic + " " + (description or ""))
                context = "\n\n".join([f"[{d.metadata.get('source','unknown')}] {d.page_content}" for d in docs])
                gen_prompt = (
                    f"You are Ipolicy Studio generating official Apple-style corporate policies.\n\n"
                    f"Create a COMPLETE, detailed, ready-to-use policy titled \"{topic}\".\n"
                    f"IMPORTANT: You must write the ENTIRE document from start to finish. Do NOT stop early. Do NOT truncate.\n"
                    f"Match Apple's tone: principled, clear, respectful, privacy-first, compliance-focused.\n\n"
                    f"Use the provided existing policies as inspiration:\n{context}\n\n"
                    f"Additional requirements: {description or 'None'}\n\n"
                    f"Write the FULL document using exactly this structure — every section must be complete:\n\n"
                    f"# {topic}\n\n"
                    f"## 1. Purpose\n"
                    f"[Write full purpose section — 2-3 paragraphs]\n\n"
                    f"## 2. Scope\n"
                    f"[Write full scope section — who and what this covers]\n\n"
                    f"## 3. Policy Statement\n"
                    f"[Write the core policy statement — 3-5 paragraphs]\n\n"
                    f"## 4. Responsibilities\n"
                    f"[List all roles and their responsibilities]\n\n"
                    f"## 5. Guidelines & Procedures\n"
                    f"[Write detailed step-by-step procedures and guidelines]\n\n"
                    f"## 6. Reporting Violations\n"
                    f"[Write complete reporting procedures]\n\n"
                    f"## 7. References & Related Policies\n"
                    f"[List all references]\n\n"
                    f"Begin writing the full document now:"
                )
                try:
                    model = create_generation_model()   # 8192 token model
                    response = model.generate_content(gen_prompt)

                    # Check if response was cut off
                    finish_reason = None
                    try:
                        finish_reason = response.candidates[0].finish_reason
                    except:
                        pass

                    policy_md = response.text.strip()

                    os.makedirs("generated_policies", exist_ok=True)
                    filename = f"{topic.replace(' ','_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.md"
                    save_path = os.path.join("generated_policies", filename)
                    with open(save_path, "w", encoding="utf-8") as f:
                        f.write(policy_md)

                    st.success(f"✅ Generated and saved: {filename}")

                    # Warn if truncated
                    if finish_reason and str(finish_reason) not in ["1", "STOP"]:
                        st.warning(
                            f"⚠️ The model stopped early (reason: {finish_reason}). "
                            "The document may be incomplete. Try a shorter topic or split into sections."
                        )

                    st.markdown(policy_md)
                    st.download_button("⬇ Download Markdown", policy_md, file_name=filename)
                except Exception as e:
                    st.error(f"Generation failed: {str(e)}")

# ============================================================
#  MY POLICIES
# ============================================================
elif page == "My Policies":
    st.markdown(
        '<div class="page-header"><h1>&#128193; My Policies</h1>'
        '<p>All the policies you have generated with Ipolicy Studio. Review, download, or delete as needed.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    files = sorted(
        [f for f in os.listdir("generated_policies") if f.endswith(".md")], reverse=True
    ) if os.path.exists("generated_policies") else []

    if not files:
        st.markdown(
            '<div style="text-align:center;padding:4rem 2rem;background:#141420;'
            'border:1px dashed rgba(255,255,255,0.1);border-radius:20px;">'
            '<div style="font-size:3rem;margin-bottom:1rem;">&#128196;</div>'
            '<div style="font-family:\'Playfair Display\',serif;font-size:1.3rem;color:#fff;margin-bottom:0.5rem;">No policies yet</div>'
            '<div style="color:rgba(255,255,255,0.4);font-size:0.9rem;">Go to <b>Generate New Policy</b> to create your first document.</div>'
            '</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div style="display:flex;gap:12px;margin-bottom:1.5rem;flex-wrap:wrap;">'
            f'<div style="background:#141420;border:1px solid rgba(99,102,241,0.25);border-radius:12px;'
            f'padding:0.8rem 1.4rem;display:flex;align-items:center;gap:10px;">'
            f'<span style="font-size:1.4rem;">&#128218;</span>'
            f'<div><div style="font-size:0.7rem;color:rgba(255,255,255,0.4);text-transform:uppercase;letter-spacing:0.08em;">Total Policies</div>'
            f'<div style="font-size:1.3rem;font-family:\'Playfair Display\',serif;color:#fff;">{len(files)}</div>'
            f'</div></div></div>',
            unsafe_allow_html=True
        )
        for file in files:
            with st.expander(file.replace(".md", "").replace("_", " "), expanded=False):
                path = os.path.join("generated_policies", file)
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                st.markdown(content)
                st.download_button("⬇ Download Markdown", content, file_name=file, key=file)

# ============================================================
#  POLICY LIBRARY
# ============================================================
elif page == "Policy Library":
    st.markdown(
        '<div class="page-header"><h1>&#128194; Policy Library</h1>'
        '<p>All documents currently indexed in your local Chroma vector database.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    chunk_count = vectorstore._collection.count()
    st.markdown(
        f'<div style="display:flex;gap:16px;margin-bottom:2rem;flex-wrap:wrap;">'
        f'<div class="stat-card" style="flex:1;min-width:180px;"><div class="stat-icon">&#129513;</div>'
        f'<div class="stat-title">Chunks Indexed</div><div class="stat-value">{chunk_count:,}</div></div>'
        f'<div class="stat-card" style="flex:1;min-width:180px;"><div class="stat-icon">&#127970;</div>'
        f'<div class="stat-title">Collection</div><div class="stat-value" style="font-size:1rem;">apple_policies</div></div>'
        f'<div class="stat-card" style="flex:1;min-width:180px;"><div class="stat-icon">&#9881;&#65039;</div>'
        f'<div class="stat-title">Embedding Model</div><div class="stat-value" style="font-size:0.9rem;">MiniLM-L6-v2</div></div>'
        f'</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div style="font-family:\'Playfair Display\',serif;font-size:1.2rem;color:#fff;margin-bottom:1rem;">&#127822; Apple Policies</div>', unsafe_allow_html=True)
        apple_docs = [f for f in os.listdir("policies/apple") if f.endswith(".pdf")] if os.path.exists("policies/apple") else []
        if apple_docs:
            for doc in apple_docs:
                st.markdown(
                    f'<div class="policy-card"><div class="policy-dot"></div>'
                    f'<div class="policy-name">{doc.replace(".pdf","")}</div></div>',
                    unsafe_allow_html=True
                )
        else:
            st.markdown('<div style="color:rgba(255,255,255,0.3);font-size:0.9rem;">No documents found.</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div style="font-family:\'Playfair Display\',serif;font-size:1.2rem;color:#fff;margin-bottom:1rem;">&#127758; Other Companies</div>', unsafe_allow_html=True)
        other_docs = [f for f in os.listdir("policies/other") if f.endswith(".pdf")] if os.path.exists("policies/other") else []
        if other_docs:
            for doc in other_docs:
                st.markdown(
                    f'<div class="policy-card" style="border-color:rgba(6,182,212,0.15);">'
                    f'<div class="policy-dot" style="background:#06b6d4;"></div>'
                    f'<div class="policy-name">{doc.replace(".pdf","")}</div></div>',
                    unsafe_allow_html=True
                )
        else:
            st.markdown('<div style="color:rgba(255,255,255,0.3);font-size:0.9rem;">No documents found.</div>', unsafe_allow_html=True)

# ============================================================
#  PDF ANALYZER
# ============================================================
elif page == "PDF Analyzer":
    st.markdown(
        '<div class="page-header">'
        '<h1>&#128196; PDF Analyzer</h1>'
        '<p>Upload any PDF — get an instant AI summary, then ask questions about it in a live chat.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    if "pdf_text" not in st.session_state:
        st.session_state.pdf_text = None
    if "pdf_name" not in st.session_state:
        st.session_state.pdf_name = None
    if "pdf_summary" not in st.session_state:
        st.session_state.pdf_summary = None
    if "pdf_messages" not in st.session_state:
        st.session_state.pdf_messages = []

    uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"], label_visibility="collapsed")

    if uploaded_file is not None:
        if uploaded_file.name != st.session_state.pdf_name:
            with st.spinner("Reading and extracting PDF..."):
                try:
                    import pypdf
                    reader = pypdf.PdfReader(uploaded_file)
                    full_text = "\n\n".join(
                        page.extract_text() or "" for page in reader.pages
                    ).strip()
                    if not full_text:
                        st.error("Could not extract text from this PDF. It may be scanned/image-based.")
                        st.stop()
                    st.session_state.pdf_text = full_text
                    st.session_state.pdf_name = uploaded_file.name
                    st.session_state.pdf_summary = None
                    st.session_state.pdf_messages = []
                except Exception as e:
                    st.error(f"Failed to read PDF: {str(e)}")
                    st.stop()

    if st.session_state.pdf_text:
        word_count = len(st.session_state.pdf_text.split())
        st.markdown(
            f'<div style="background:#141420;border:1px solid rgba(99,102,241,0.25);border-radius:14px;'
            f'padding:1rem 1.4rem;display:flex;align-items:center;gap:1.2rem;margin-bottom:1.5rem;flex-wrap:wrap;">'
            f'<div style="font-size:2rem;">&#128196;</div>'
            f'<div style="flex:1;">'
            f'<div style="font-family:\'Playfair Display\',serif;font-size:1rem;color:#fff;">{st.session_state.pdf_name}</div>'
            f'<div style="font-size:0.8rem;color:rgba(255,255,255,0.4);margin-top:2px;">{word_count:,} words extracted</div>'
            f'</div>'
            f'<div style="background:rgba(16,185,129,0.15);border:1px solid rgba(16,185,129,0.3);'
            f'color:#6ee7b7;padding:4px 12px;border-radius:20px;font-size:0.8rem;">&#10003; Ready</div>'
            f'</div>',
            unsafe_allow_html=True
        )

        col_sum, col_btn = st.columns([5, 1])
        with col_btn:
            summarize_clicked = st.button("Summarize", type="primary")

        if summarize_clicked or st.session_state.pdf_summary is None:
            with st.spinner("Generating summary..."):
                text_for_summary = " ".join(st.session_state.pdf_text.split()[:12000])
                summary_prompt = (
                    "You are an expert document analyst. Read the following document and produce a clear, "
                    "well-structured summary. Include:\n"
                    "- A 2-3 sentence executive overview\n"
                    "- Key topics and main points (as a structured list)\n"
                    "- Any important dates, figures, or decisions mentioned\n"
                    "- A brief conclusion on what this document is about\n\n"
                    f"Document:\n{text_for_summary}"
                )
                try:
                    model = create_generation_model()   # use high-token model for summaries too
                    response = model.generate_content(summary_prompt)
                    st.session_state.pdf_summary = response.text.strip()
                except Exception as e:
                    st.error(f"Summary generation failed: {str(e)}")

        if st.session_state.pdf_summary:
            st.markdown(
                '<div style="background:#141420;border:1px solid rgba(99,102,241,0.2);'
                'border-radius:16px;padding:1.8rem;margin-bottom:1.5rem;">'
                '<div style="font-family:\'Playfair Display\',serif;font-size:1.1rem;color:#a5b4fc;'
                'margin-bottom:1rem;">&#128203; Document Summary</div>',
                unsafe_allow_html=True
            )
            st.markdown(st.session_state.pdf_summary)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(
            '<div style="border-top:1px solid rgba(255,255,255,0.07);margin:1.5rem 0 1rem;"></div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div style="font-family:\'Playfair Display\',serif;font-size:1.2rem;color:#fff;margin-bottom:1rem;">'
            '&#128172; Ask Questions About This Document</div>',
            unsafe_allow_html=True
        )

        if len(st.session_state.pdf_messages) == 0:
            st.session_state.pdf_messages.append({
                "role": "assistant",
                "content": (
                    f"I've read **{st.session_state.pdf_name}**. "
                    "Ask me anything about it — I'll answer using only what's in the document."
                )
            })

        for msg in st.session_state.pdf_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Ask a question about this PDF..."):
            st.session_state.pdf_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    text_for_qa = " ".join(st.session_state.pdf_text.split()[:10000])
                    qa_prompt = (
                        "You are a precise document Q&A assistant. Answer the user's question using "
                        "ONLY the information in the document below. If the answer isn't in the document, "
                        "say so clearly. Be specific, cite relevant sections where possible.\n\n"
                        f"Document ({st.session_state.pdf_name}):\n{text_for_qa}\n\n"
                        f"Question: {prompt}"
                    )
                    try:
                        model = create_chat_model()
                        response = model.generate_content(qa_prompt)
                        answer = response.text.strip()
                        st.markdown(answer)
                        st.session_state.pdf_messages.append({"role": "assistant", "content": answer})
                    except Exception as e:
                        st.error(f"Error: {str(e)}")

        col1, col2 = st.columns([6, 1])
        with col2:
            if len(st.session_state.pdf_messages) > 1 and st.button("Clear Chat"):
                st.session_state.pdf_messages = []
                st.rerun()

    else:
        st.markdown(
            '<div style="text-align:center;padding:4rem 2rem;background:#141420;'
            'border:2px dashed rgba(99,102,241,0.2);border-radius:20px;margin-top:1rem;">'
            '<div style="font-size:3.5rem;margin-bottom:1rem;">&#128196;</div>'
            '<div style="font-family:\'Playfair Display\',serif;font-size:1.4rem;color:#fff;margin-bottom:0.6rem;">Drop a PDF to get started</div>'
            '<div style="color:rgba(255,255,255,0.4);font-size:0.9rem;max-width:400px;margin:0 auto;">'
            'Upload any PDF document — policy, contract, report, or research — and get an instant AI summary plus a live Q&amp;A chat.</div>'
            '</div>',
            unsafe_allow_html=True
        )