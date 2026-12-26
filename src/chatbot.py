"""PakShield chat assistant.

A small rule-based assistant that wraps the trained PyTorch scam detector:

* If the user pastes a message, it runs the model and explains WHY the message looks
  suspicious (warning signs) and what to do.
* If the user asks a safety question ("I shared my OTP", "how do I report a scam?",
  "phishing kya hai?") it answers from a curated knowledge base, in English or Roman Urdu.

No external LLM or internet connection is needed, so it is free, fast and easy to explain
in the viva: intent rules + our own model.
"""
import re

from preprocess import clean

MAX_CHARS = 1000

# Helplines verified on PTA / FIA / SBP pages (Dec 2026)
FIA = "FIA Cyber Crime helpline **1991** (also 051-9106384) or complaint.fia.gov.pk"
PTA = "PTA toll-free complaint line **0800-55055** or complaint.pta.gov.pk"
SPAM = "PTA spam reporting: send the sender's number, a space, then the message text to **9000**"
SBP = "for banking fraud you can also write to the State Bank of Pakistan: cpd.helpdesk@sbp.org.pk"

URDU_WORDS = set("""aap ap hai hain hoon ho ka ki ke ko mein main maine mene mujhe mera meri hum tum kya kaise kyun kyon
kab kahan nahi nhi kar karo karein karen kiya diya di gaya gayi gaye raha rahi se par pe liye bhai yaar shukriya salam
assalam paise paisay pese raqam bata batao batayein bhej bhejo bhejein warna abhi jaldi band chahiye karna karun
kitna kuch sab bohot bahut acha theek hoga ho jayega jayegi""".split())


def is_roman_urdu(text):
    tokens = re.findall(r"[a-z]+", text.lower())
    if not tokens:
        return False
    hits = sum(t in URDU_WORDS for t in tokens)
    return hits >= 3 or hits / len(tokens) >= 0.3


# ----------------------------------------------------------------------------
# Warning signs (simple keyword rules, separate from the neural network)
# ----------------------------------------------------------------------------
NEGATION = r"(na karein|na karen|na batayein|na bataein|mat |do not|don't|never|kisi ko .{0,12}na )"


def find_signals(text):
    """Returns a list of signal keys found in the message."""
    t = text.lower()
    c = clean(text)
    found = []
    if "<link>" in c or re.search(r"https?://|www\.|bit\.ly|tinyurl|\blink\b", t):
        found.append("link")
    if "<phone>" in c:
        found.append("phone")
    secret = re.search(r"\b(otp|pin|cnic|cvv|password|passcode|card number|account number)\b", t)
    ask = re.search(r"(bhej|bata|share|send|provide|verify|enter|dein|karein|batayein|update|photo)", t)
    if secret and ask and not re.search(NEGATION, t):
        found.append("secret")
    if re.search(r"block|suspend|expire|band ho|freeze|24 ghant|within 24|urgent|immediately|turant|foran|warna|otherwise|last chance|final warning", t):
        found.append("urgency")
    if re.search(r"prize|inam|lucky|jeeta|winner|\bwon\b|lottery|lakh|cash|refund|loan|bonus|reward|jackpot|congratulations|mubarak ho", t):
        found.append("money")
    if re.search(r"(processing|registration|advance|customs|clearance)? ?fee|fee (jama|bhej|pay)|jurmana", t):
        found.append("fee")
    if re.search(r"bisp|ehsaas|\bfia\b|nadra|\bpta\b|\bsbp\b|easypaisa|jazzcash|bank|customs", t) and (
            "link" in found or "secret" in found or "urgency" in found or "fee" in found):
        found.append("impersonation")
    return found


SIGNAL_TEXT = {
    "en": {
        "link": "🔗 Contains a link (scammers use fake links to steal logins)",
        "phone": "📞 Asks you to contact a phone number",
        "secret": "🔑 Asks for an OTP, PIN, CNIC or card details (real banks never do)",
        "urgency": "⏰ Uses urgency or threats (block, suspend, expire, 'or else')",
        "money": "💰 Promises a prize, refund, loan or money",
        "fee": "💸 Asks for a fee or payment",
        "impersonation": "🏦 Pretends to come from a bank, wallet or government body",
    },
    "ur": {
        "link": "🔗 Link maujood hai (scammer jaali link se login churate hain)",
        "phone": "📞 Kisi phone number par rabta karne ko kehta hai",
        "secret": "🔑 OTP, PIN, CNIC ya card ki details maangta hai (asli bank kabhi nahi maangta)",
        "urgency": "⏰ Jaldi ya dhamki (block, band, expire, 'warna')",
        "money": "💰 Inam, refund, loan ya paison ka wada",
        "fee": "💸 Fee ya payment maangta hai",
        "impersonation": "🏦 Bank, wallet ya sarkari idare ka naam istemal karta hai",
    },
}

ADVICE_SCAM = {
    "en": ("**What to do:**\n"
           "- Do **not** click the link, reply, or call the number.\n"
           "- Never share your OTP, PIN, CNIC or card details.\n"
           "- Check using the **official app or the helpline printed on your card**, not the details in the message.\n"
           "- Report it: " + SPAM + ". Then block the sender."),
    "ur": ("**Aap ko kya karna chahiye:**\n"
           "- Link par click **na** karein, jawab na dein, aur number par call na karein.\n"
           "- OTP, PIN, CNIC ya card ki details kisi ko na batayein.\n"
           "- **Official app ya card par likhi helpline** se tasdeeq karein, message mein diye number se nahi.\n"
           "- Report karein: sender ka number, space, phir message likh kar **9000** par bhej dein. Phir sender ko block karein."),
}
ADVICE_SAFE = {
    "en": "No detector is perfect. If anything asks for money, codes or a click, verify through the official app or helpline first.",
    "ur": "Koi bhi detector 100% sahi nahi hota. Agar message paise, code ya click maange to pehle official app ya helpline se tasdeeq karein.",
}

# ----------------------------------------------------------------------------
# Knowledge base (answers in English and Roman Urdu)
# ----------------------------------------------------------------------------
KB = {
    "help": {
        "en": ("I'm the **PakShield assistant** 🛡️. I can:\n"
               "- **Check a message**: paste any SMS or WhatsApp text (English or Roman Urdu) and I'll tell you if it looks like a scam.\n"
               "- **Explain why** it looks suspicious: ask *why?* after a check.\n"
               "- **Answer safety questions**: *I shared my OTP, what now?*, *How do I report a scam?*, *What is phishing?*, *How do I spot a scam?*"),
        "ur": ("Main **PakShield assistant** hoon 🛡️. Main yeh kar sakta hoon:\n"
               "- **Message check karna**: koi bhi SMS ya WhatsApp text paste karein, main bataunga scam hai ya nahi.\n"
               "- **Wajah batana**: check ke baad *kyun?* poochein.\n"
               "- **Safety sawal**: *maine OTP share kar diya*, *scam kahan report karun?*, *phishing kya hai?*"),
    },
    "greet": {
        "en": "Hello! 👋 Paste a suspicious message and I'll check it, or ask me a safety question.",
        "ur": "Assalam o alaikum! 👋 Koi shak wala message paste karein, main check karunga, ya safety ka sawal poochein.",
    },
    "thanks": {
        "en": "You're welcome! Stay safe 🛡️. Paste another message any time.",
        "ur": "Khushi hui! Mehfooz rahein 🛡️. Jab chahein aur message check karwayein.",
    },
    "bye": {
        "en": "Goodbye! Remember: never share your OTP or PIN with anyone. 🛡️",
        "ur": "Allah hafiz! Yaad rakhein: OTP ya PIN kisi ko na batayein. 🛡️",
    },
    "shared_secret": {
        "en": ("Act fast. Do this **now**:\n"
               "1. **Call your bank or wallet helpline immediately** (use the number inside the official app or on the back of your card) and ask them to block the account or card.\n"
               "2. **Change your PIN and password** in the official app and log out of other devices.\n"
               "3. **Do not send more money or codes.** Scammers often call again pretending to fix the problem.\n"
               "4. **Report it:** " + FIA + "; " + SBP + ".\n"
               "5. Keep screenshots of the message and the sender's number."),
        "ur": ("Foran yeh karein:\n"
               "1. **Apne bank ya wallet ki helpline par abhi call karein** (official app ya card ke peeche likha number) aur account ya card block karwayein.\n"
               "2. Official app mein **PIN aur password badal lein** aur doosre devices se logout karein.\n"
               "3. **Mazeed paise ya code na bhejein.** Scammer dobara call kar ke masla theek karne ka bahana karte hain.\n"
               "4. **Report karein:** FIA Cyber Crime helpline **1991** ya complaint.fia.gov.pk.\n"
               "5. Message aur sender ke number ka screenshot mehfooz rakhein."),
    },
    "clicked_link": {
        "en": ("Don't panic, but act quickly:\n"
               "1. **Do not enter any details** on that page. If you already did, follow the steps for *I shared my OTP/PIN*.\n"
               "2. If something was downloaded, **do not open it** and uninstall any new app you don't recognise.\n"
               "3. Change your banking and wallet passwords from a safe device and check for unknown transactions.\n"
               "4. Report the message: " + SPAM + ", and " + FIA + "."),
        "ur": ("Ghabrayein nahi, magar jaldi karein:\n"
               "1. Us page par **koi details na likhein.** Agar likh di hain to *maine OTP/PIN share kar diya* wale steps follow karein.\n"
               "2. Agar kuch download hua hai to **use na kholein** aur koi nayi anjaan app uninstall kar dein.\n"
               "3. Kisi mehfooz device se bank aur wallet ke password badlein aur anjaan transactions check karein.\n"
               "4. Message report karein: **9000** par (sender ka number, space, message) aur FIA **1991** par."),
    },
    "lost_money": {
        "en": ("I'm sorry this happened. Do this right now:\n"
               "1. **Call your bank or wallet helpline immediately** to freeze the account and try to stop the transfer. Speed matters.\n"
               "2. **File a complaint:** " + FIA + ". Include transaction IDs, screenshots and the sender's number.\n"
               "3. " + SBP[0].upper() + SBP[1:] + ".\n"
               "4. Change PINs and passwords, and **never pay a 'recovery fee'** to anyone who contacts you afterwards."),
        "ur": ("Mujhe afsos hai. Abhi yeh karein:\n"
               "1. **Apne bank ya wallet ki helpline par foran call karein** taake account freeze ho aur transfer rok sakein. Waqt bohot ahem hai.\n"
               "2. **Shikayat darj karein:** FIA Cyber Crime helpline **1991** ya complaint.fia.gov.pk. Transaction ID, screenshots aur sender ka number saath rakhein.\n"
               "3. Banking fraud ke liye State Bank of Pakistan ko bhi likh sakte hain: cpd.helpdesk@sbp.org.pk.\n"
               "4. PIN aur password badlein, aur baad mein koi bhi **'recovery fee' hargiz na dein**."),
    },
    "how_report": {
        "en": ("You can report a scam in these ways:\n"
               "- **Spam SMS:** " + SPAM + ".\n"
               "- **Get a number blocked:** " + PTA + ".\n"
               "- **Investigation:** " + FIA + ".\n"
               "- Also tell your mobile operator and your bank or wallet through their **official** helpline."),
        "ur": ("Scam report karne ke tareeqay:\n"
               "- **Spam SMS:** sender ka number, space, phir message likh kar **9000** par bhej dein (PTA).\n"
               "- **Number block karwana:** PTA toll-free **0800-55055** ya complaint.pta.gov.pk.\n"
               "- **Tehqeeqat:** FIA Cyber Crime helpline **1991** (051-9106384) ya complaint.fia.gov.pk.\n"
               "- Apne mobile operator aur bank ya wallet ko unki **official** helpline par bhi batayein."),
    },
    "what_is_phishing": {
        "en": ("**Phishing** (by SMS it is called *smishing*) is when a scammer pretends to be a trusted organisation, "
               "such as a bank, Easypaisa/JazzCash, BISP, PTA or a courier, to trick you into clicking a fake link or giving secrets "
               "like your OTP, PIN, CNIC or card details. The goal is to steal your money or identity."),
        "ur": ("**Phishing** (SMS mein ise *smishing* kehte hain) tab hoti hai jab scammer kisi bharose mand idare, jaise bank, Easypaisa/JazzCash, "
               "BISP, PTA ya courier, ka naam le kar aap ko jaali link par click karwata hai ya OTP, PIN, CNIC aur card ki details maangta hai. "
               "Maqsad aap ke paise ya shanakht churana hota hai."),
    },
    "spot_scam": {
        "en": ("Red flags of a scam message:\n"
               "- **Urgency or threats**, like 'your account will be blocked in 24 hours'\n"
               "- **Asks for OTP, PIN, CNIC or card numbers**. Real banks never do this\n"
               "- **Unknown links or numbers**, especially shortened links like bit.ly\n"
               "- **Prizes, refunds, loans or jobs** you never applied for, often with a **fee**\n"
               "- Pretends to be an **official body** but comes from a normal mobile number\n"
               "- Strange spelling or grammar\n\n"
               "When unsure: don't click, don't reply, and verify through the official app or helpline."),
        "ur": ("Scam message ki nishaniyan:\n"
               "- **Jaldi ya dhamki**, jaise 'aap ka account 24 ghantay mein band ho jayega'\n"
               "- **OTP, PIN, CNIC ya card number maangna.** Asli bank kabhi nahi maangta\n"
               "- **Anjaan link ya number**, khaas tor par bit.ly jaise chhote link\n"
               "- **Inam, refund, loan ya job** jis ke liye aap ne apply nahi kiya, aksar **fee** ke saath\n"
               "- Sarkari idare ka naam, magar aam mobile number se message\n"
               "- Ajeeb spelling ya grammar\n\n"
               "Shak ho to: click na karein, jawab na dein, aur official app ya helpline se tasdeeq karein."),
    },
    "otp_safe": {
        "en": "**Never** share your OTP, PIN, CVV or password with anyone, even someone claiming to be from your bank. Banks and wallets never ask for them by SMS, call or WhatsApp.",
        "ur": "OTP, PIN, CVV ya password **kisi ko bhi na batayein**, chahe woh khud ko bank ka numainda kahe. Bank aur wallet SMS, call ya WhatsApp par yeh kabhi nahi maangte.",
    },
    "privacy": {
        "en": "This app does not save or store your messages. They are processed in memory to give you a result. Still, avoid pasting real names, account numbers or live OTPs.",
        "ur": "Yeh app aap ke messages save ya store nahi karti. Result dene ke liye woh sirf memory mein process hote hain. Phir bhi asli naam, account number ya active OTP paste na karein.",
    },
    "languages": {
        "en": "Yes. I understand **English and Roman Urdu** (and mixed messages), because the model reads text character by character, so spelling variations like *jaldi / jldi / jaldee* still look similar.",
        "ur": "Ji haan. Main **English aur Roman Urdu** (aur mix messages) samajhta hoon, kyunke model text ko harf ba harf parhta hai, is liye *jaldi / jldi / jaldee* jaise spelling farq phir bhi milte julte lagte hain.",
    },
}

# Order matters: the most specific intents first.
INTENTS = [
    ("shared_secret", r"\bi(?:'ve| have|ve)?\b.{0,15}(shared|gave|told|sent|entered).{0,25}\b(otp|pin|cnic|password|cvv|card)\b"
                      r"|\b(otp|pin|cnic|password|cvv)\b.{0,25}(share kar diya|bata diya|bata di|bhej diya|bhej di|de diya|de di|dal diya|enter kar diya)"
                      r"|(maine|mene|main ne).{0,30}\b(otp|pin|cnic|password|cvv)\b"),
    ("clicked_link", r"\bi\b.{0,12}(clicked|opened|tapped|pressed).{0,25}(link|it|that|message)"
                     r"|(maine|mene|main ne).{0,20}link|link.{0,20}(click kar (diya|liya)|open kar (diya|liya)|khol (diya|liya))|click kar (diya|liya)"),
    ("lost_money", r"\b(i|i was|i got|i've been)\b.{0,15}(scammed|cheated|robbed|defrauded)|\bi\b.{0,12}lost.{0,15}(money|rupees|rs|paise|cash|funds|account)"
                   r"|my (money|rupees|account|balance|funds).{0,30}(lost|stolen|gone|missing|deducted|withdrawn|transferred)"
                   r"|\b(mere|meri|mera|mujhe|maine|mene)\b.{0,30}(paise|paisay|raqam|rupay|pese|account).{0,25}(kat gaye|chale gaye|nikal gaye|nikal liye|chori)"
                   r"|(fraud|dhoka|scam) (ho gaya|hua|ho gya)|got (scammed|cheated)"),
    ("how_report", r"(how|where).{0,20}(report|complain)|report (kaise|kahan|kidhar)|(shikayat|complaint).{0,15}(kaise|kahan|karni|karun)"
                   r"|(fia|pta|nr3c|cyber ?crime).{0,20}(number|helpline|complaint|contact)|scam.{0,15}report"),
    ("what_is_phishing", r"(what is|what's|explain|define).{0,15}(phishing|smishing|scam|fraud)|(phishing|smishing).{0,10}(kya|what)"),
    ("spot_scam", r"(how|kaise).{0,25}(identify|spot|recogni[sz]e|pehchan|pehchaan|detect|tell).{0,25}(scam|fraud|fake|phishing)"
                  r"|(scam|fraud|fake).{0,15}(kaise|how).{0,15}(pehchan|identify|spot)|\b(tips|red flags|warning signs)\b|bachne|bachein"),
    ("otp_safe", r"(should i|can i|kya main|kya mein).{0,30}(share|bata|give|de ).{0,20}\b(otp|pin|cnic)\b"
                 r"|(should i|can i|kya main|kya mein).{0,20}\b(otp|pin|cnic)\b.{0,20}(share|bata|give|de )"
                 r"|is it safe to share|\b(otp|pin)\b.{0,20}(share|bata).{0,15}(chahiye|karna|safe)"),
    ("privacy", r"(do|does|will).{0,15}(you|this|it).{0,15}(store|save|keep|log|record)|is my (data|privacy|message)|data safe|mera data|store karte|save karte"),
    ("languages", r"(do you|can you|kya aap).{0,25}(urdu|english|roman)"),
    ("about", r"(who|what) (are|r) you|aap kaun|tum kaun|about (you|this|the model)|how (do|does) (you|it|this) work|\baccuracy\b|\bf1\b|which model|kaise kaam|kya model"),
    ("help", r"^(help|menu|options|commands)\b|what can you do|aap kya kar sakte|how to use"),
]
COMPILED = [(name, re.compile(p)) for name, p in INTENTS]
CHECK_CMD = re.compile(r"^\s*/?(check|scan|verify|test|detect)\s*[:\-]\s*(.+)$", re.I | re.S)
GREET = re.compile(r"^(hi+|hello|hey|hy|salam|salaam|slam|aoa|assalam.*|as-?salam.*)\b")
THANKS = re.compile(r"(thanks|thank you|thx|shukriya|shukria|jazak)")
BYE = re.compile(r"^(bye|goodbye|allah hafiz|khuda hafiz)\b")
WHY = re.compile(r"^(why|kyun|kyon|explain|wajah)\b|why (is|was) (this|it)|kis wajah")
WHAT_NOW = re.compile(r"what (should|do|can) i do|what now|ab kya karun|kya karun|kya karna chahiye")


class ChatBot:
    """predict_fn(text) -> probability (0..1) that the text is a scam."""

    def __init__(self, predict_fn, info=None):
        self.predict_fn = predict_fn
        self.info = info or {}
        self.last = None  # last checked message

    # -- public API ---------------------------------------------------------
    def reply(self, text):
        return self.reply_with_intent(text)[1]

    def reply_with_intent(self, text):
        raw = (text or "").strip()
        if not raw:
            return "empty", KB["help"]["en"]
        raw = raw[:MAX_CHARS]
        lang = "ur" if is_roman_urdu(raw) else "en"
        low = re.sub(r"\s+", " ", raw.lower())
        words = low.split()

        m = CHECK_CMD.match(raw)
        if m:
            return "check", self._check(m.group(2).strip(), lang)

        if len(words) <= 6 and BYE.match(low):
            return "bye", KB["bye"][lang]
        if len(words) <= 6 and THANKS.search(low):
            return "thanks", KB["thanks"][lang]
        if len(words) <= 5 and GREET.match(low):
            return "greet", KB["greet"][lang]

        # Questions never contain links or long numbers; scam messages usually do.
        looks_like_message = bool(re.search(r"https?://|www\.|\d{5,}", low))
        if len(words) <= 30 and not looks_like_message:
            for name, pattern in COMPILED:
                if name in ("help", "about") and len(words) > 8:
                    continue
                if pattern.search(low):
                    return name, self._kb(name, lang)
            if WHY.search(low) and len(words) <= 8:
                return "why", self._why(lang)
            if WHAT_NOW.search(low) and len(words) <= 8:
                return "what_now", self._what_now(lang)

        if len(words) >= 3:
            return "check", self._check(raw, lang)
        return "unknown", self._unknown(lang)

    # -- helpers ------------------------------------------------------------
    def _kb(self, name, lang):
        if name == "about":
            return self._about(lang)
        return KB[name][lang]

    def _about(self, lang):
        kind = str(self.info.get("model_type", "cnn")).upper()
        f1 = self.info.get("f1")
        score = f" On our held-out test set it scores **F1 = {f1 * 100:.1f}%**." if f1 else ""
        if lang == "ur":
            score = f" Hamare test set par iska **F1 = {f1 * 100:.1f}%** hai." if f1 else ""
            return (f"Main PyTorch mein bana hua **character-level {kind} model** istemal karta hoon (Optuna se tune, MLflow se track), "
                    f"jo English SMS aur Roman Urdu messages par train hua hai.{score} Main ghalat bhi ho sakta hoon, is liye mujhe "
                    "ek warning ki tarah samjhein, guarantee ki tarah nahi.")
        return (f"I use a **character-level {kind} built in PyTorch** (tuned with Optuna, tracked with MLflow), trained on English SMS "
                f"data plus Roman Urdu messages.{score} I can still be wrong, so treat me as a warning signal, not a guarantee.")

    def _unknown(self, lang):
        if lang == "ur":
            return "Mujhe samajh nahi aaya. Koi SMS ya WhatsApp message paste karein, ya *help* likhein."
        return "I didn't catch that. Paste a message you want me to check, or type *help*."

    def _check(self, message, lang):
        p = float(self.predict_fn(message))
        signals = find_signals(message)
        self.last = dict(text=message, p=p, signals=signals, lang=lang)
        pct = p * 100
        if p >= 0.8:
            head = f"🚨 **Very likely a SCAM**: scam probability {pct:.0f}%"
        elif p >= 0.5:
            head = f"⚠️ **Probably a SCAM**: scam probability {pct:.0f}%"
        elif p >= 0.2:
            head = f"🤔 **Probably SAFE, but double-check**: scam probability {pct:.0f}%"
        else:
            head = f"✅ **Looks SAFE**: scam probability {pct:.0f}%"

        parts = [head]
        names = SIGNAL_TEXT[lang]
        if signals:
            title = "Warning signs I noticed:" if lang == "en" else "Mujhe yeh nishaniyan nazar aayin:"
            parts.append(f"**{title}**\n" + "\n".join(f"- {names[s]}" for s in signals))
        elif p >= 0.5:
            parts.append("The wording and character patterns match known scam messages." if lang == "en"
                         else "Is ke alfaaz aur harf ka andaaz maloom scam messages se milta hai.")
        if p >= 0.5:
            parts.append(ADVICE_SCAM[lang])
        else:
            if signals:
                parts.append("It has some warning signs, so stay careful." if lang == "en"
                             else "Is mein kuch nishaniyan hain, is liye ehtiyat karein.")
            parts.append(ADVICE_SAFE[lang])
        return "\n\n".join(parts)

    def _why(self, lang):
        if not self.last:
            return ("Paste a message first and I'll explain my verdict." if lang == "en"
                    else "Pehle koi message paste karein, phir main wajah bataunga.")
        s = self.last
        names = SIGNAL_TEXT[lang]
        if s["signals"]:
            body = "\n".join(f"- {names[k]}" for k in s["signals"])
            intro = "I looked at two things: the neural network's score and simple warning signs." if lang == "en" \
                else "Maine do cheezein dekhin: neural network ka score aur saadi nishaniyan."
            return f"{intro}\n\n**{'Warning signs' if lang == 'en' else 'Nishaniyan'}:**\n{body}\n\n" + \
                   (f"Model scam probability: **{s['p'] * 100:.0f}%**." if lang == "en"
                    else f"Model ke mutabiq scam ka imkaan: **{s['p'] * 100:.0f}%**.")
        return (f"No obvious keyword warning signs, so the verdict comes mainly from the model's character patterns (scam probability {s['p'] * 100:.0f}%)."
                if lang == "en" else
                f"Koi wazeh nishani nahi mili, is liye faisla zyada tar model ke harf ke andaaz par hai (scam ka imkaan {s['p'] * 100:.0f}%).")

    def _what_now(self, lang):
        if self.last and self.last["p"] >= 0.5:
            return ADVICE_SCAM[lang]
        if self.last:
            return ADVICE_SAFE[lang]
        return ("Paste the message you received and I'll tell you what to do." if lang == "en"
                else "Jo message mila hai woh paste karein, phir main bataunga kya karna hai.")
