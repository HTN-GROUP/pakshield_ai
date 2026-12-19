import json
import sys
from pathlib import Path

import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from models import build_model
from dataset import encode
from preprocess import clean

st.set_page_config(page_title="PakShield AI", page_icon="🛡️", layout="centered")


def html(s):
    # strip indentation so Markdown never treats the HTML as a code block
    st.markdown("\n".join(line.strip() for line in s.splitlines() if line.strip()), unsafe_allow_html=True)


html("""
<style>
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2rem; max-width: 780px;}
.hero {position: relative; overflow: hidden; padding: 38px 28px; border-radius: 24px; text-align: center;
  background: radial-gradient(circle at 15% 20%, rgba(34,211,238,0.35), transparent 45%),
              radial-gradient(circle at 85% 80%, rgba(16,185,129,0.40), transparent 45%),
              linear-gradient(135deg, #0F2A43 0%, #0B1F33 100%);
  border: 1px solid #1E3A5F; margin-bottom: 20px;}
.hero .shield {font-size: 3.2rem; line-height: 1;}
.hero h1 {margin: 8px 0 4px 0; font-size: 2.5rem; font-weight: 800; letter-spacing: -0.5px;
  background: linear-gradient(90deg, #34D399, #22D3EE); -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;}
.hero p {color: #CBD5E1; margin: 0; font-size: 1.05rem;}
.pills {margin-top: 16px;}
.pill {display: inline-block; padding: 5px 14px; margin: 3px; border-radius: 999px; font-size: 0.8rem;
  background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.15); color: #E2E8F0;}
.stats {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 22px;}
.stat {background: #111B2E; border: 1px solid #1E2D47; border-radius: 16px; padding: 14px; text-align: center;}
.stat .v {font-size: 1.5rem; font-weight: 800; color: #34D399;}
.stat .l {font-size: 0.78rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 1px;}
.label {color: #94A3B8; font-size: 0.85rem; margin: 6px 0 4px 2px;}
.stTextArea textarea {background: #0F1A2E !important; border: 1.5px solid #1F3350 !important;
  border-radius: 14px !important; color: #E5E7EB !important; font-size: 1rem !important;}
.stTextArea textarea:focus {border-color: #10B981 !important; box-shadow: 0 0 0 2px rgba(16,185,129,0.25) !important;}
div.stButton > button {border-radius: 12px; border: 1px solid #1F3350; background: #111B2E; color: #CBD5E1;
  font-size: 0.82rem; transition: all 0.15s;}
div.stButton > button:hover {border-color: #22D3EE; color: #22D3EE; transform: translateY(-1px);}
div.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, #10B981, #06B6D4); border: none; color: #04121F;
  font-weight: 800; font-size: 1.05rem; padding: 0.7rem 1rem;}
div.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
  color: #04121F; filter: brightness(1.1); transform: translateY(-1px);}
.result {display: flex; align-items: center; gap: 22px; padding: 22px 24px; border-radius: 20px; margin-top: 20px;}
.result.scam {background: linear-gradient(135deg, rgba(244,63,94,0.18), rgba(244,63,94,0.05)); border: 1px solid #F43F5E;}
.result.safe {background: linear-gradient(135deg, rgba(16,185,129,0.18), rgba(16,185,129,0.05)); border: 1px solid #10B981;}
.gauge {width: 112px; height: 112px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;}
.gauge-in {width: 86px; height: 86px; border-radius: 50%; background: #0B1220; display: flex;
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
.footer {text-align: center; color: #64748B; font-size: 0.8rem; margin-top: 44px;}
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

EXAMPLES = {
    "🇵🇰 Roman Urdu scam": "Aap ka Easypaisa account block ho jayega, link click karein http://bit.ly/4821",
    "🎁 Prize scam": "Congratulations! You won 50,000 rupees. Claim your prize now: http://claim-now.net/123",
    "💬 Normal chat": "Assalam o alaikum, kal shaam ko milte hain",
    "🔐 Real OTP": "Aap ka OTP 4821 hai. Ye code kisi ko share na karein.",
}

FLAGS = {
    "🔗 Contains a link": lambda t: "<link>" in t,
    "📞 Contains a phone number": lambda t: "<phone>" in t,
    "🔑 Asks for OTP, PIN or CNIC": lambda t: any(w in t for w in ["otp", "pin ", "cnic", "password"]),
    "⏰ Urgency or threat": lambda t: any(w in t for w in ["block", "band ho", "suspend", "expire", "urgent", "24 ghant", "abhi"]),
    "💰 Money or prize offer": lambda t: any(w in t for w in ["prize", "inam", "lucky", "won", "jeeta", "lakh", "rupay", "winner"]),
}

if "msg" not in st.session_state:
    st.session_state.msg = ""


def set_msg(text):
    st.session_state.msg = text


with st.sidebar:
    st.markdown("### 🛡️ PakShield AI")
    st.write("Checks if an SMS or WhatsApp message is a **scam**, in **English** and **Roman Urdu**.")
    st.markdown("**Model:** " + params["model_type"].upper() + " (character-level, PyTorch)")
    if metrics:
        st.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
        st.metric("Recall", f"{metrics['recall'] * 100:.1f}%")
    st.markdown("### Stay safe")
    st.markdown("- Never share OTP, PIN or CNIC\n- Do not click unknown links\n"
                "- Banks never ask for your PIN by SMS\n- Verify through the official helpline")
    st.caption("Built with PyTorch, Optuna and MLflow.")

html("""
<div class="hero">
<div class="shield">🛡️</div>
<h1>PakShield AI</h1>
<p>Instantly check if a message is a scam</p>
<div class="pills"><span class="pill">English</span><span class="pill">Roman Urdu</span><span class="pill">PyTorch</span><span class="pill">MLflow tracked</span></div>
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

html('<div class="label">Paste a message to check</div>')
st.text_area("message", key="msg", height=130, label_visibility="collapsed",
             placeholder="Aap ka Easypaisa account block ho jayega, link click karein")

html('<div class="label">Or try an example</div>')
cols = st.columns(len(EXAMPLES))
for col, (label, text) in zip(cols, EXAMPLES.items()):
    col.button(label, on_click=set_msg, args=(text,), use_container_width=True)

check = st.button("🔍  Check message", type="primary", use_container_width=True)

if check:
    message = st.session_state.msg
    if not message.strip():
        st.warning("Please paste a message first.")
    else:
        cleaned = clean(message)
        x = torch.tensor([encode(cleaned, vocab)])
        with torch.no_grad():
            prob = torch.softmax(model(x), dim=1)[0]
        scam = prob[1].item()
        is_scam = scam >= 0.5
        conf = (scam if is_scam else 1 - scam) * 100
        color = "#F43F5E" if is_scam else "#10B981"

        html(f"""
        <div class="result {'scam' if is_scam else 'safe'}">
        <div class="gauge" style="background: conic-gradient({color} {conf}%, rgba(255,255,255,0.08) 0);"><div class="gauge-in">{conf:.0f}%</div></div>
        <div>
        <h2>{'🚨 SCAM DETECTED' if is_scam else '✅ LOOKS SAFE'}</h2>
        <p>{'The model is ' + f'{conf:.1f}% confident this is a scam message.' if is_scam else 'The model is ' + f'{conf:.1f}% confident this message is safe.'}</p>
        </div>
        </div>
        """)

        if is_scam:
            html("""<div class="tip"><b>Safety tip:</b> do not click any link or reply. Never share your OTP, PIN or CNIC.
            Contact your bank or wallet only through its official helpline.</div>""")
        else:
            html('<div class="tip">No detector is perfect. If you are unsure, do not click links or share personal details.</div>')

        found = [name for name, rule in FLAGS.items() if rule(cleaned.lower())]
        if found:
            html('<div class="flags-title">Warning signs spotted (simple keyword check, separate from the AI model)</div>')
            html("".join(f'<span class="flag">{f}</span>' for f in found))

html('<div class="footer">PakShield AI · Programming for AI · Project 3: PyTorch + MLflow</div>')