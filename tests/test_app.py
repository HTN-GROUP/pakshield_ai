"""End-to-end check of the Streamlit app against the project requirements.
Run from the project root:  python tests/test_app.py
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app" / "app.py")

CASES = [
    ("Aap ka Easypaisa account block ho jayega, link click karein", "SCAM"),
    ("Ap ka JazzCash account band ho jayga, jldi link click krein", "SCAM"),
    ("Congratulations! You won a free prize, click to claim", "SCAM"),
    ("Assalam o alaikum, kal shaam ko milte hain", "SAFE"),
    ("Meeting at 5 pm, see you there", "SAFE"),
    ("Your OTP for login is 553821. Do not share this code with anyone.", "SAFE"),
]

ok = True
print("=== Detector tab (paste a message -> Check -> Scam/Safe + confidence + safety tip) ===")
for msg, expected in CASES:
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception, at.exception
    at.text_area(key="msg").set_value(msg).run()
    at.button(key="check_btn").click().run()
    assert not at.exception, at.exception
    page = " ".join(m.value for m in at.markdown)
    got = "SCAM" if "SCAM DETECTED" in page else "SAFE" if "LOOKS SAFE" in page else "NONE"
    good = got == expected and "%" in page and "Safety tip" in page
    ok = ok and good
    print("PASS" if good else "FAIL", "|", expected, "->", got, "|", msg[:55])

print("\n=== Floating chat box ===")
CHAT = [
    ("Aap ka account block ho jayega, apna PIN aur CNIC bhej dein", "SCAM"),
    ("I shared my OTP with someone, what now?", "Call your bank"),
    ("How do I report a scam?", "9000"),
    ("phishing kya hai?", "Phishing"),
    ("Assalam o alaikum, kal shaam ko milte hain", "SAFE"),
]
at = AppTest.from_file(APP, default_timeout=90).run()
at.button(key="chat_toggle").click().run()
for text, expect in CHAT:
    at.chat_input[0].set_value(text).run()
    assert not at.exception, at.exception
    reply = at.chat_message[-1].markdown[0].value
    good = expect.lower() in reply.lower()
    ok = ok and good
    print("PASS" if good else "FAIL", "|", text[:50], "->", reply.splitlines()[0][:60])

print("\nALL REQUIREMENTS OK" if ok else "\nSOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
