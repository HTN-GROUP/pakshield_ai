"""Builds data/processed/{train,val,test}.csv

Sources (column `source`):
  uci       English messages, UCI SMS Spam Collection (data/raw/sms.tsv)
  template  Roman Urdu messages generated from scam/safe templates with spelling noise
  real      Roman Urdu messages written/collected by the team (data/raw/roman_urdu_manual.csv)

Real messages are split FIRST (60/15/25) so that validation and test contain real
messages the model never saw. Only the real *training* part is repeated (x3).
"""
import os
import random
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from preprocess import clean

random.seed(42)
SEED = 42
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# ---------- 1. English data (UCI SMS Spam Collection) ----------
uci_path = "data/raw/sms.tsv"
if not os.path.exists(uci_path):
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    urllib.request.urlretrieve(url, uci_path)
eng = pd.read_csv(uci_path, sep="\t", header=None, names=["label", "text"])
eng["label"] = (eng["label"] == "spam").astype(int)
eng["lang"], eng["source"] = "en", "uci"

# ---------- 2. Roman Urdu template data ----------
brands = ["Easypaisa", "JazzCash", "HBL", "UBL", "Meezan Bank", "Allied Bank", "NayaPay", "SadaPay", "Bank Alfalah"]
amounts = ["5,000", "10,000", "25,000", "50,000", "1 lakh", "5 lakh", "2,500", "15,000"]
shops = ["Daraz", "Imtiaz", "Carrefour", "Foodpanda", "Shell petrol pump", "Metro"]
telcos = ["Jazz", "Zong", "Telenor", "Ufone", "PTCL"]
times = ["3", "4", "5", "10", "11"]
days = ["kal", "parso", "aaj", "Monday ko", "Friday ko"]


def link():  return random.choice(["http://bit.ly/", "https://tinyurl.com/", "http://www.pk-verify.com/", "https://claim-now.net/"]) + str(random.randint(100, 9999))
def phone(): return "03" + random.choice(["00", "01", "21", "33", "45"]) + str(random.randint(1000000, 9999999))
def num():   return str(random.randint(10000000, 99999999))
def otp():   return str(random.randint(1000, 999999))


scam_t = [
    # scams WITH a link or phone number
    "Aap ka {b} account block ho jayega, abhi link click karein {l}",
    "Aap ka {b} account 24 ghantay mein band ho jayega. Verify karne ke liye {l} par click karein",
    "Mubarak ho! Aap ne {a} rupay ka inam jeeta hai. Claim karne ke liye {l} par click karein",
    "BISP ki taraf se aap ko {a} rupay milenge. Apna CNIC aur PIN bhejein {l}",
    "Ehsaas program: aap ka {a} ka wazifa tayyar hai. Registration ke liye {l} kholein",
    "Ghar baithay {a} rupay rozana kamayein! Abhi WhatsApp karein {p}",
    "Job offer: Dubai mein naukri, tankhwah {a} rupay. Processing fee jama karwayein {p}",
    "{b} alert: aap ke account se {a} rupay nikal liye gaye hain. Wapas lene ke liye {l} par login karein",
    "Ghalti se aap ke {b} mein {a} rupay transfer ho gaye hain. Meherbani karke wapas bhej dein {p}",
    "Aap ki SIM 24 ghantay mein block ho jayegi. Biometric verify karein {l}",
    "Aap ka {b} OTP code mujhe bhej dein warna account band ho jayega {p}",
    "Aap ka lucky draw nikla hai! {a} rupay aur motorcycle jeetne ke liye {l} par apni details dein",
    "Urgent: aap ka {b} PIN expire ho gaya hai. Naya PIN banane ke liye {l} click karein",
    "FIA notice: aap ke khilaf shikayat darj hui hai. Jurmana {a} rupay abhi {b} par bhejein {p}",
    "Congratulations! Aap ka number select hua hai. {a} rupay lene ke liye apna account number bhejein {p}",
    "Aap ka {b} card suspend kar diya gaya hai. Bahal karne ke liye abhi {l} par jayein",
    # scams WITHOUT any link or phone number (so the model cannot rely on <LINK>/<PHONE>)
    "Aap ka {b} account block ho jayega, apna PIN aur CNIC bhej dein",
    "Aap ka {b} account suspend ho gaya hai, abhi PIN verify karein",
    "Urgent: aap ka CNIC expire ho gaya hai, details update karein warna SIM block ho jayegi",
    "Aap ne {a} rupay ka inam jeeta hai, claim karne ke liye apna account number bhejein",
    "OTP share karein warna aap ka {b} wallet band kar diya jayega",
    "Aap ka {b} card block kar diya gaya hai, CVV aur card number bata dein",
    "{b} se bol raha hoon, aap ka OTP code abhi bata dein warna account band ho jayega",
    "Aap ka loan {a} rupay approve ho gaya hai, pehle processing fee jama karwayein",
    "Tax refund pending hai, claim karne ke liye apni bank details bhejein",
    "BISP payment jari ho gayi hai, CNIC aur PIN bhej kar registration karein",
    "Aap ka parcel customs mein ruk gaya hai, {a} rupay fee Easypaisa karein",
    "Aap ko {a} rupay ki job offer hai, pehle registration fee bhejein",
    "Mubarak ho, aap ka number lucky draw mein nikla hai, inam lene ke liye CNIC ki photo bhejein",
    "Aap ke {b} account mein suspicious activity hui hai, abhi apna PIN batayein warna account freeze",
]
safe_t = [
    "Assalam o alaikum, {d} shaam ko milte hain",
    "<NAME>, meeting {t} baje hai, time par aa jana please",
    "Aap ke {b} account se {a} rupay {s} par kharch hue. Agar ye aap ne nahi kiya to bank ki official helpline par call karein",
    "Aap ka parcel {d} tak pohnch jayega. Tracking ID {n}",
    "Ammi ne kaha hai ke ghar aate hue doodh aur anday le aana",
    "Aap ka {tc} ka bill {a} rupay hai. Last date 10 tareekh hai",
    "Happy birthday <NAME>! Allah aap ko hamesha khush rakhe",
    "Assignment {d} submit karna hai, deadline mat bhoolna",
    "Bhai khana kha liya? Main ghar late aaunga",
    "Aap ka OTP {o} hai. Ye code kisi ko share na karein.",
    "Aap ka {b} transaction kamyab raha. Raqam {a} rupay. Shukriya",
    "Kal cricket match dekhne chalna hai? Sab dost aa rahe hain",
    "Abu ne kaha hai ke {d} doctor ke paas jana hai, tayyar rehna",
    "Eid Mubarak! Aap aur aap ke ghar walon ko dheron dua",
    "Class {d} {t} baje shuru hogi, room change ho gaya hai",
    "Aap ka {tc} package activate ho gaya hai. Shukriya",
    "Please mujhe call karna jab free ho jao",
    # safe messages that DO contain a link, phone number or money words
    "Yaar notes yahan hain {l}, dekh lena",
    "Meeting ka link {l} hai, {t} baje join karna",
    "Ye {p} mera naya number hai, save kar lena",
    "Mujhe {p} par call kar lena jab free ho jao",
    "{b} app mein apna statement dekhne ke liye app kholein. Kisi link par click na karein.",
    "Aap ka {tc} balance {a} rupay hai",
    "Order {n} dispatch ho gaya hai, tracking {l}",
    "Class ka timetable {l} par hai",
    "Paper ka syllabus {l} par upload kar diya hai",
    "Salam, {a} rupay ka hisaab kal de dunga, tension mat lo",
    "Aap ka {b} account se {a} rupay kate hain. Ye aap ne kiya to koi action ki zaroorat nahi",
]

subs = {"aap": ["ap", "aap", "aap"], "hai": ["hai", "h", "hy"], "karein": ["karein", "karen", "kren", "krein"],
        "jayega": ["jayega", "jayga", "jaega"], "account": ["account", "acount", "acnt"], "abhi": ["abhi", "abi", "abhi"],
        "rupay": ["rupay", "rupaye", "rs", "rupees"], "kamayein": ["kamayein", "kamayen", "kmayein"],
        "meherbani": ["meherbani", "mehrbani", "meharbani"], "warna": ["warna", "warna", "varna"],
        "jaldi": ["jaldi", "jldi", "jaldee"], "nahi": ["nahi", "nhi", "nahin"], "bhej": ["bhej", "bhaij", "bhej"],
        "bhejein": ["bhejein", "bhejen", "bhjein"], "batayein": ["batayein", "batayen", "btayein"]}


def noise(text):
    out = []
    for w in text.split():
        lw = w.lower()
        out.append(random.choice(subs[lw]) if lw in subs and random.random() < 0.6 else w)
    return " ".join(out)


def fill(t):
    return t.format(b=random.choice(brands), a=random.choice(amounts), s=random.choice(shops), tc=random.choice(telcos),
                    t=random.choice(times), d=random.choice(days), l=link(), p=phone(), n=num(), o=otp())


rows = []
for _ in range(900):
    rows.append((noise(fill(random.choice(scam_t))), 1))
    rows.append((noise(fill(random.choice(safe_t))), 0))
tmpl = pd.DataFrame(rows, columns=["text", "label"])
tmpl["lang"], tmpl["source"] = "ur", "template"

# English templates (Pakistani context) so genuine OTP / bank notices are not mistaken for scams
scam_en = [
    "Dear customer, your {b} account has been locked. Verify your CNIC and PIN now to avoid permanent closure.",
    "Your {b} account will be suspended in 24 hours. Confirm your details at {l}",
    "Congratulations! You have won Rs {a} in the lucky draw. Claim your prize at {l}",
    "Your parcel is held at customs. Pay a Rs 200 clearance fee at {l} to release it.",
    "URGENT: unusual login detected on your {b} app. Share the OTP sent to your phone to secure your account.",
    "You are eligible for a BISP payment of Rs {a}. Send your CNIC and PIN to receive it.",
    "Earn Rs {a} daily working from home. Pay a registration fee and WhatsApp {p}",
    "Your loan of Rs {a} is approved. Pay the processing fee first to get the money. Call {p}",
    "FIA notice: a case has been registered against you. Pay the fine via {b} immediately {p}",
    "Your SIM will be blocked today. Verify your biometrics at {l}",
    "Dear {b} user, your card is blocked. Call {p} and provide the card number and CVV.",
    "Tax refund of Rs {a} is pending. Submit your bank details to claim it.",
]
safe_en = [
    "Your OTP for login is {o}. Do not share this code with anyone.",
    "Your {b} OTP is {o}. Never share it. {b} will never ask for your OTP.",
    "Rs {a} has been debited from your {b} account at {s}. If this was not you, call the helpline on the back of your card.",
    "Your order {n} has been dispatched and will arrive {d}.",
    "Meeting moved to {t} pm tomorrow, same room.",
    "Hey, are you free for lunch {d}? Let me know.",
    "Your {tc} bill of Rs {a} is due on the 10th.",
    "Reminder: your appointment is {d} at {t}:30. Reply YES to confirm.",
    "Happy birthday! Wishing you a wonderful year ahead.",
    "Thanks for your payment of Rs {a}. Your receipt number is {n}.",
    "Here are the lecture notes: {l}",
    "Call me back on {p} when you are free.",
    "Your {b} statement is ready. Open the {b} app to view it. Do not click links in messages.",
]
rows_en = []
for _ in range(400):
    rows_en.append((fill(random.choice(scam_en)), 1))
    rows_en.append((fill(random.choice(safe_en)), 0))
tmpl_en = pd.DataFrame(rows_en, columns=["text", "label"])
tmpl_en["lang"], tmpl_en["source"] = "en", "template_en"

# ---------- 3. Real Roman Urdu messages written by the team ----------
manual = "data/raw/roman_urdu_manual.csv"
real = pd.read_csv(manual) if os.path.exists(manual) else pd.DataFrame(columns=["text", "label"])
real["lang"], real["source"] = "ur", "real"

# ---------- 4. Clean + de-duplicate (real messages win over template/uci duplicates) ----------
df = pd.concat([real, tmpl, tmpl_en, eng], ignore_index=True)
df["text"] = df["text"].apply(clean)
df = df[df.text.str.len() > 2].drop_duplicates(subset="text", keep="first").reset_index(drop=True)
print(df.groupby(["source", "label"]).size().unstack(fill_value=0))

# ---------- 5. Split ----------
bulk = df[df.source != "real"]
strat = bulk.label.astype(str) + bulk.source
tr_b, tmp = train_test_split(bulk, test_size=0.30, stratify=strat, random_state=SEED)
va_b, te_b = train_test_split(tmp, test_size=0.50, stratify=tmp.label.astype(str) + tmp.source, random_state=SEED)

parts = [(tr_b, va_b, te_b)]
rl = df[df.source == "real"]
if len(rl):
    r_tr, r_tmp = train_test_split(rl, test_size=0.40, stratify=rl.label, random_state=SEED)       # 60% train
    r_va, r_te = train_test_split(r_tmp, test_size=0.625, stratify=r_tmp.label, random_state=SEED)  # 15% val, 25% test
    r_tr = pd.concat([r_tr] * 3, ignore_index=True)                                                  # real train x3
    parts.append((r_tr, r_va, r_te))

train = pd.concat([p[0] for p in parts], ignore_index=True).sample(frac=1, random_state=SEED)
val = pd.concat([p[1] for p in parts], ignore_index=True).sample(frac=1, random_state=SEED)
test = pd.concat([p[2] for p in parts], ignore_index=True).sample(frac=1, random_state=SEED)
cols = ["label", "text", "lang", "source"]
train[cols].to_csv("data/processed/train.csv", index=False)
val[cols].to_csv("data/processed/val.csv", index=False)
test[cols].to_csv("data/processed/test.csv", index=False)
print("Saved: train", len(train), "val", len(val), "test", len(test))
print("TEST by source:", test.source.value_counts().to_dict())
