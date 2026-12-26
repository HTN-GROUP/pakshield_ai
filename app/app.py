import inspect
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from chatbot import SIGNAL_TEXT, ChatBot, find_signals
from dataset import encode
from models import build_model
from preprocess import clean

GITHUB_URL = "https://github.com/HTN-GROUP/pakshield_ai"

st.set_page_config(page_title="PakShield AI", page_icon=str(Path(__file__).with_name("favicon.png")), layout="wide")

# Streamlit renamed use_container_width -> width="stretch"; support both.
STRETCH = {"width": "stretch"} if "width" in inspect.signature(st.button).parameters else {"use_container_width": True}


def html(s):
    # strip indentation so Markdown never treats the HTML as a code block
    st.markdown("\n".join(line.strip() for line in s.splitlines() if line.strip()), unsafe_allow_html=True)


html("""
<style>
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2rem; max-width: 1240px;}
.hero {position: relative; overflow: hidden; padding: 34px 28px; border-radius: 24px; text-align: center;
  background: radial-gradient(circle at 15% 20%, rgba(34,211,238,0.35), transparent 45%),
              radial-gradient(circle at 85% 80%, rgba(16,185,129,0.40), transparent 45%),
              linear-gradient(135deg, #0F2A43 0%, #0B1F33 100%);
  border: 1px solid #1E3A5F; margin-bottom: 18px;}
.hero .shield {font-size: 3rem; line-height: 1;}
.hero h1 {margin: 8px 0 4px 0; font-size: 2.4rem; font-weight: 800; letter-spacing: -0.5px;
  background: linear-gradient(90deg, #34D399, #22D3EE); -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {color: #CBD5E1; margin: 0; font-size: 1.05rem;}
.pills {margin-top: 14px;}
.pill {display: inline-block; padding: 5px 14px; margin: 3px; border-radius: 999px; font-size: 0.8rem;
  background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.15); color: #E2E8F0;}
.stats {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 18px;}
.stat {background: #111B2E; border: 1px solid #1E2D47; border-radius: 16px; padding: 14px; text-align: center;}
.stat .v {font-size: 1.5rem; font-weight: 800; color: #34D399;}
.stat .l {font-size: 0.78rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 1px;}
.label {color: #94A3B8; font-size: 0.85rem; margin: 6px 0 4px 2px;}
button[data-baseweb="tab"] {font-weight: 700; font-size: 1rem;}
.stTextArea textarea {background: #0F1A2E !important; border: 1.5px solid #1F3350 !important;
  border-radius: 14px !important; color: #E5E7EB !important; font-size: 1rem !important;}
.stTextArea textarea:focus {border-color: #10B981 !important; box-shadow: 0 0 0 2px rgba(16,185,129,0.25) !important;}
div.stButton > button {border-radius: 12px; border: 1px solid #1F3350; background: #111B2E; color: #CBD5E1;
  font-size: 0.82rem; transition: all 0.15s;}
div.stButton > button:hover {border-color: #22D3EE; color: #22D3EE; transform: translateY(-1px);}
div.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, #10B981, #34D399); border: none; color: #04121F;
  font-weight: 800; font-size: 1.05rem; padding: 0.7rem 1rem;}
div.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
  color: #04121F; filter: brightness(1.1); transform: translateY(-1px);}
.result {display: flex; align-items: center; gap: 22px; padding: 22px 24px; border-radius: 20px; margin-top: 20px;}
.result.scam {background: linear-gradient(135deg, rgba(244,63,94,0.18), rgba(244,63,94,0.05)); border: 1px solid #F43F5E;}
.result.safe {background: linear-gradient(135deg, rgba(16,185,129,0.18), rgba(16,185,129,0.05)); border: 1px solid #10B981;}
.gauge {width: 112px; height: 112px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;}
.gauge-in {width: 86px; height: 86px; border-radius: 50%; background: #04141A; display: flex;
  align-items: center; justify-content: center; font-weight: 800; font-size: 1.45rem; color: #fff;}
.result h2 {margin: 0; font-size: 1.9rem; font-weight: 800;}
.result.scam h2 {color: #FB7185;}
.result.safe h2 {color: #34D399;}
.result p {margin: 4px 0 0 0; color: #CBD5E1;}
.tip {margin-top: 14px; padding: 14px 18px; border-radius: 14px; background: rgba(34,211,238,0.08);
  border: 1px solid rgba(34,211,238,0.35); color: #BAE6FD; font-size: 0.95rem;}
.flags-title {margin: 18px 0 6px 2px; color: #94A3B8; font-size: 0.85rem;}
.flag {display: inline-block; padding: 6px 14px; margin: 4px 6px 4px 0; border-radius: 999px;
  background: rgba(245,158,11,0.12); border: 1px solid #F59E0B; color: #FCD34D; font-size: 0.85rem;}
.privacy {text-align: center; color: #64748B; font-size: 0.8rem; margin-top: 22px;}
.footer {text-align: center; color: #64748B; font-size: 0.8rem; margin-top: 30px;}
.st-key-chat_panel {background: #0A2127; border: 1px solid #17453F; border-radius: 20px; padding: 0 14px 14px;
  box-shadow: 0 18px 50px rgba(0,0,0,0.45); gap: 0.6rem !important;}
.chat-head {margin: 0 -14px; padding: 16px 18px; border-radius: 20px 20px 0 0; color: #fff; font-weight: 800; font-size: 1.1rem;
  background: linear-gradient(90deg, #064E45, #0B3B39);}
.chat-head small {display: block; font-weight: 500; opacity: 0.85; font-size: 0.8rem;}
.st-key-chat_panel div.stButton > button {font-size: 0.76rem; padding: 0.3rem;}
@media (min-width: 900px) {div[data-testid="stColumn"]:has(.st-key-chat_panel) {position: sticky; top: 3.5rem; align-self: flex-start;}}
.stApp {background: radial-gradient(ellipse at 45% 0%, #0B3A38 0%, #04141A 62%) fixed;}
header[data-testid="stHeader"] {background: #04141A !important;}
section[data-testid="stSidebar"] {background: #06191E; border-right: 1px solid #123A35;}
div[data-testid="stColumn"]:has(.st-key-chat_panel) {top: 4.5rem !important;}
.hero {background: #061D21 !important; border-color: #17453F !important;}
.hero::after {content: ""; position: absolute; left: 50%; top: 50%; width: 460px; height: 460px; margin: -230px 0 0 -230px; border-radius: 50%;
  background: radial-gradient(#2DF5C0 1.3px, transparent 1.8px) 0 0 / 11px 11px; pointer-events: none; opacity: 0.55;
  -webkit-mask: radial-gradient(circle, transparent 34%, #000 52%, transparent 71%); mask: radial-gradient(circle, transparent 34%, #000 52%, transparent 71%);
  animation: orb 40s linear infinite;}
@keyframes orb {to {transform: rotate(360deg);}}
.hero > * {position: relative; z-index: 1;}
.hero .shield {display: inline-block; font-size: 1.1rem !important; font-weight: 800; color: #031A16; background: #10B981; border-radius: 12px; padding: 10px 12px;}
</style>
""")


@st.cache_resource
def load():
    vocab = json.load(open(ROOT / "artifacts" / "vocab.json", encoding="utf-8"))
    ckpt = torch.load(ROOT / "artifacts" / "model.pt", map_location="cpu")
    model = build_model(ckpt["params"], len(vocab))
    model.load_state_dict(ckpt["state"])
    model.eval()
    mp = ROOT / "artifacts" / "test_metrics.json"
    metrics = json.load(open(mp)) if mp.exists() else {}
    return model, vocab, ckpt["params"], metrics


model, vocab, params, metrics = load()


def scam_probability(text):
    """Probability (0..1) that the text is a scam."""
    x = torch.tensor([encode(clean(text), vocab)])
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0][1].item()


EXAMPLES = {
    "Roman Urdu scam": "Aap ka Easypaisa account block ho jayega, link click karein http://bit.ly/4821",
    "Prize scam": "Congratulations! You won 50,000 rupees. Claim your prize now: http://claim-now.net/123",
    "Normal chat": "Assalam o alaikum, kal shaam ko milte hain",
    "Real OTP": "Aap ka OTP 4821 hai. Ye code kisi ko share na karein.",
}

if "msg" not in st.session_state:
    st.session_state.msg = ""


def set_msg(text):
    st.session_state.msg = text


with st.sidebar:
    st.markdown("### PakShield AI")
    st.write("Checks if an SMS or WhatsApp message is a **scam**, in **English** and **Roman Urdu**.")
    st.markdown("**Model:** " + params["model_type"].upper() + " (character-level, PyTorch)")
    if metrics:
        st.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
        st.metric("Recall", f"{metrics['recall'] * 100:.1f}%")
    st.markdown("### Stay safe")
    st.markdown("- Never share OTP, PIN or CNIC\n- Do not click unknown links\n"
                "- Banks never ask for your PIN by SMS\n- Verify through the official helpline")
    st.markdown("**Report scams:** FIA **1991**, PTA **0800-55055**, spam SMS to **9000**")
    st.caption("Built with PyTorch.")

html("""
<div class="hero">
<div class="shield">PS</div>
<h1>PakShield AI</h1>
<p>Instantly check if a message is a scam</p>
<div class="pills"><span class="pill">English</span><span class="pill">Roman Urdu</span><span class="pill">PyTorch</span><span class="pill">AI chat assistant</span></div>
</div>
""")

if metrics:
    html(f"""
    <div class="stats">
    <div class="stat"><div class="v">{metrics['f1'] * 100:.1f}%</div><div class="l">Test F1</div></div>
    <div class="stat"><div class="v">{metrics['acc'] * 100:.1f}%</div><div class="l">Accuracy</div></div>
    <div class="stat"><div class="v">{params['model_type'].upper()}</div><div class="l">Best model</div></div>
    </div>
    """)

main_col, chat_col = st.columns([1.7, 1], gap="large")
tab_check, tab_model = main_col.tabs(["Detector", "Model & results"])

# ============================================================== Detector tab
with tab_check:
    html('<div class="label">Paste a message to check</div>')
    st.text_area("message", key="msg", height=130, label_visibility="collapsed",
                 placeholder="Aap ka Easypaisa account block ho jayega, link click karein")

    html('<div class="label">Or try an example</div>')
    cols = st.columns(2)
    for i, (label, text) in enumerate(EXAMPLES.items()):
        cols[i % 2].button(label, on_click=set_msg, args=(text,), key=f"ex_{label}", **STRETCH)

    check = st.button("Check", type="primary", key="check_btn", **STRETCH)

    if check:
        message = st.session_state.msg
        if not message.strip():
            st.warning("Please paste a message first.")
        else:
            scam = scam_probability(message)
            is_scam = scam >= 0.5
            conf = (scam if is_scam else 1 - scam) * 100
            color = "#F43F5E" if is_scam else "#10B981"
            verdict = "🚨 SCAM DETECTED" if is_scam else "✅ LOOKS SAFE"
            sentence = (f"The model is {conf:.1f}% confident this is a scam message." if is_scam
                        else f"The model is {conf:.1f}% confident this message is safe.")
            html(f"""
            <div class="result {'scam' if is_scam else 'safe'}">
            <div class="gauge" style="background: conic-gradient({color} {conf}%, rgba(255,255,255,0.08) 0);"><div class="gauge-in">{conf:.0f}%</div></div>
            <div>
            <h2>{verdict}</h2>
            <p>{sentence}</p>
            </div>
            </div>
            """)
            if is_scam:
                html("""<div class="tip"><b>Safety tip:</b> do not click any link or reply. Never share your OTP, PIN or CNIC.
                Contact your bank or wallet only through its official helpline.</div>""")
            else:
                html('<div class="tip"><b>Safety tip:</b> no detector is perfect. If you are unsure, do not click links or share personal details.</div>')

            found = find_signals(message)
            if found:
                html('<div class="flags-title">Warning signs spotted (simple keyword check, separate from the AI model)</div>')
                html("".join(f'<span class="flag">{SIGNAL_TEXT["en"][k]}</span>' for k in found))

    html('<div class="privacy">This app does not save or store the message you paste.</div>')

# ============================================================== Model tab
with tab_model:
    st.markdown("#### Test-set results")
    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("F1 (scam)", f"{metrics['f1'] * 100:.1f}%")
        c2.metric("Accuracy", f"{metrics['acc'] * 100:.1f}%")
        c3.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
        c4.metric("Recall", f"{metrics['recall'] * 100:.1f}%")

    gp = ROOT / "artifacts" / "per_group_metrics.json"
    if gp.exists():
        st.markdown("#### Results by data group")
        table = pd.read_json(gp)
        table = table.rename(columns={"group": "Group", "n": "Messages", "scam": "Scams", "accuracy": "Accuracy",
                                      "precision": "Precision", "recall": "Recall", "f1": "F1"})
        st.dataframe(table.round(3), hide_index=True)
        st.caption("source=real are Roman Urdu messages written by the team and held out from training. "
                   "source=template and template_en are generated from templates, so they are the easiest groups. "
                   "source=uci is the English UCI SMS Spam Collection.")

    cm, lc = ROOT / "artifacts" / "confusion_matrix.png", ROOT / "artifacts" / "loss_curves.png"
    if cm.exists() and lc.exists():
        a, b = st.columns(2)
        a.image(str(cm), caption="Confusion matrix (test set)")
        b.image(str(lc), caption="Training and validation loss")

    st.caption("Roman Urdu training data is partly template-generated plus real messages written by the team, "
               "so real-world accuracy can be lower than these test numbers.")
    st.markdown(f"Source code: {GITHUB_URL}")

# ============================================================== Floating chat box
if "bot" not in st.session_state:
    st.session_state.bot = ChatBot(scam_probability, info={"model_type": params["model_type"], "f1": metrics.get("f1")})
if "chat" not in st.session_state:
    st.session_state.chat = [{"role": "assistant", "content":
                              "Assalam o alaikum! 👋 Paste a suspicious SMS or WhatsApp message (English or Roman Urdu) and I'll check it, "
                              "or ask me a safety question."}]
def queue_prompt(text):
    st.session_state.pending = text


with chat_col:
    with st.container(key="chat_panel"):
        html('<div class="chat-head">PakShield Assistant<small>Check a message or ask a safety question · English and Roman Urdu</small></div>')
        quick = {"I shared my OTP": "I shared my OTP with someone, what now?",
                 "How do I report a scam?": "How do I report a scam?",
                 "How can I spot a scam?": "How can I identify a scam?"}
        
        for label, text in quick.items():
            st.button(label, on_click=queue_prompt, args=(text,), key=f"q_{label}", **STRETCH)
        box = st.container(height=300, border=False)
        prompt = st.chat_input("Paste a message or ask a question…", key="chat_box") or st.session_state.pop("pending", None)
        if prompt:
            st.session_state.chat.append({"role": "user", "content": prompt})
            st.session_state.chat.append({"role": "assistant", "content": st.session_state.bot.reply(prompt)})
        with box:
            for m in st.session_state.chat:
                with st.chat_message(m["role"], avatar=str(Path(__file__).with_name("favicon.png")) if m["role"] == "assistant" else ":material/person:"):
                    st.markdown(m["content"])
        st.caption("Rules + our PyTorch model. Messages are not stored. It can make mistakes.")

html('<div class="footer">PakShield AI · Programming for AI · Project 3: PyTorch + MLflow</div>')
