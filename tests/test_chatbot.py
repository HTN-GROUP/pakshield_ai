"""Unit tests for the chat assistant routing (no model needed).  Run: python tests/test_chatbot.py"""
import sys
sys.path.insert(0, "src")
from chatbot import ChatBot

bot = ChatBot(lambda t: 0.97 if "block" in t.lower() or "inam" in t.lower() else 0.02)
CASES = [
    ("hi", "greet"), ("Assalam o alaikum", "greet"), ("help", "help"), ("thanks", "thanks"), ("shukriya", "thanks"),
    ("I shared my OTP with someone, what now?", "shared_secret"),
    ("maine OTP share kar diya ab kya karun", "shared_secret"),
    ("I clicked the link in a message", "clicked_link"),
    ("mere paise chale gaye", "lost_money"),
    ("how do I report a scam?", "how_report"), ("scam kahan report karun", "how_report"),
    ("what is phishing?", "what_is_phishing"), ("phishing kya hai", "what_is_phishing"),
    ("how can I identify a scam?", "spot_scam"),
    ("kya main OTP share kar sakta hoon?", "otp_safe"),
    ("do you store my messages?", "privacy"), ("who are you?", "about"),
    ("Aap ka account block ho jayega, PIN bhej dein", "check"),
    ("Your parcel is held at customs, pay fee at http://x.com/1", "check"),
    ("Assalam o alaikum, kal shaam ko milte hain", "check"),
    ("Aap ke account se 5000 rupay nikal liye gaye hain. Wapas lene ke liye link par login karein", "check"),
    ("Your OTP is 4821. We sent you this code for login.", "check"),
    ("check: Aap ka inam nikla hai", "check"),
]
bad = 0
for text, expected in CASES:
    got, _ = bot.reply_with_intent(text)
    flag = "PASS" if got == expected else "FAIL"
    bad += got != expected
    print(flag, "|", f"{expected:17}", "->", got, "|", text[:55])

bot2 = ChatBot(lambda t: 0.97)
bot2.reply("Aap ka account block ho jayega, PIN bhej dein")
why = bot2.reply("why?")
assert "Warning signs" in why or "Nishaniyan" in why, why
assert "9000" in bot2.reply("what should I do?")
print("PASS | follow-ups (why? / what should I do?) use the last checked message")
print("\nALL CHATBOT TESTS PASSED" if not bad else f"\n{bad} FAILED")
raise SystemExit(1 if bad else 0)
