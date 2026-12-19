import os, random, urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split
from preprocess import clean

random.seed(42)
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# ---------- 1. English data (UCI SMS Spam Collection) ----------
uci_path = "data/raw/sms.tsv"
if not os.path.exists(uci_path):
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    urllib.request.urlretrieve(url, uci_path)
eng = pd.read_csv(uci_path, sep="\t", header=None, names=["label", "text"])
eng["label"] = (eng["label"] == "spam").astype(int)
eng["lang"] = "en"

# ---------- 2. Roman Urdu data (template-generated) ----------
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
 "Yaar notes yahan hain {l}, dekh lena",
 "Kal cricket match dekhne chalna hai? Sab dost aa rahe hain",
 "Abu ne kaha hai ke {d} doctor ke paas jana hai, tayyar rehna",
 "Salam, aap ka order {s} se dispatch ho gaya hai. Delivery {d} tak hogi",
 "Eid Mubarak! Aap aur aap ke ghar walon ko dheron dua",
 "Class {d} {t} baje shuru hogi, room change ho gaya hai",
 "Aap ka {tc} package activate ho gaya hai. Shukriya",
 "Please mujhe call karna jab free ho jao",
]

subs = {"aap": ["ap", "aap", "aap"], "hai": ["hai", "h", "hy"], "karein": ["karein", "karen", "kren", "krein"],
        "jayega": ["jayega", "jayga", "jaega"], "account": ["account", "acount", "acnt"], "abhi": ["abhi", "abi", "abhi"],
        "rupay": ["rupay", "rupaye", "rs", "rupees"], "kamayein": ["kamayein", "kamayen", "kmayein"],
        "meherbani": ["meherbani", "mehrbani", "meharbani"], "warna": ["warna", "warna", "varna"],
        "jaldi": ["jaldi", "jldi", "jaldee"], "nahi": ["nahi", "nhi", "nahin"], "bhej": ["bhej", "bhaij", "bhej"]}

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
    rows.append((noise(fill(random.choice(scam_t))), 1, "ur"))
    rows.append((noise(fill(random.choice(safe_t))), 0, "ur"))
rom = pd.DataFrame(rows, columns=["text", "label", "lang"])

# Optional: add your own real messages (columns: text,label)
manual = "data/raw/roman_urdu_manual.csv"
if os.path.exists(manual):
    m = pd.read_csv(manual); m["lang"] = "ur"
    rom = pd.concat([rom, m, m, m], ignore_index=True)   # repeated so real data counts more

# ---------- 3. Combine, clean, split ----------
df = pd.concat([eng, rom], ignore_index=True)
df["text"] = df["text"].apply(clean)
df = df[df.text.str.len() > 2].drop_duplicates(subset="text").reset_index(drop=True)
print(df.groupby(["lang", "label"]).size())

train, temp = train_test_split(df, test_size=0.30, stratify=df.label, random_state=42)
val, test = train_test_split(temp, test_size=0.50, stratify=temp.label, random_state=42)
train.to_csv("data/processed/train.csv", index=False)
val.to_csv("data/processed/val.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)
print("Saved:", len(train), len(val), len(test))