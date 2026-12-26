# 🛡️ PakShield AI: English & Roman Urdu Scam SMS Detector

Paste an SMS or WhatsApp message and PakShield AI tells you whether it is a **scam or safe**, how confident it is,
which warning signs it noticed, and what to do next. A built-in **chat assistant** also answers safety questions
("I shared my OTP, what now?", "How do I report a scam?") in English or Roman Urdu.

Course project: *Programming for AI, Project 3: PyTorch + MLflow* (PyTorch model, Optuna tuning, MLflow tracking, web app).

**Live demo:** https://huggingface.co/spaces/YOUR-USERNAME/pakshield-ai  <!-- replace YOUR-USERNAME after deploying -->

## What it does

| Part | Description |
|---|---|
| 🔍 **Detector** | Paste a message, click **Check**, get **Scam / Safe**, a confidence percentage, a safety tip and keyword warning signs |
| 💬 **Chat assistant** | Paste a message to check it, ask *why?* for an explanation, or ask safety questions. Understands English and Roman Urdu |
| 📊 **Model & results** | Test metrics, per-group results, confusion matrix, loss curves and best Optuna settings |

## How it works

```
raw message -> clean (<LINK>, <PHONE>, <ACCOUNT> tags) -> characters -> integers (200 max)
            -> character-level CNN (PyTorch) -> softmax -> scam probability -> Scam / Safe + advice
```

* **Why character-level?** Roman Urdu has no fixed spelling (*jaldi, jldi, jaldee*). Reading characters instead of words keeps spelling variants close together.
* **Models compared:** character CNN and character BiLSTM. Optuna chose the **CNN**.
* **Imbalance:** scams are the minority class, so training uses **class weights** and we report **F1 on the scam class**, not just accuracy.
* **Privacy:** phone numbers, links and account numbers are replaced by tags before training. The app does not store pasted messages.

## Data

| Source | Messages | Language | Notes |
|---|---|---|---|
| `uci` | about 5,100 | English | UCI SMS Spam Collection (Almeida et al., 2011), `data/raw/sms.tsv` |
| `real` | 197 | Roman Urdu / mixed | Written by the team, `data/raw/roman_urdu_manual.csv`. **Split before training:** 60% train (repeated x3), 15% validation, 25% test |
| `template` | about 950 | Roman Urdu | Generated from scam/safe templates with random spelling noise (includes scams with no link and safe messages with links, so the model cannot rely on a link shortcut) |
| `template_en` | about 240 | English | Generated templates: genuine OTP and bank notices, plus phishing, so real OTP messages are not flagged |

Final split (stratified, seed 42): **train 4,782 / validation 978 / test 999**. The test set contains 50 real Roman Urdu messages the model never saw.
Rebuild with `python src/build_data.py`.

## Results (held-out test set, used once)

| Metric | Value |
|---|---|
| Accuracy | 99.3% |
| Precision (scam) | 98.7% |
| Recall (scam) | 98.2% |
| **F1 (scam)** | **98.4%** |

| Group | Messages | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| ALL | 999 | 0.993 | 0.987 | 0.982 | 0.984 |
| **real** Roman Urdu (team-written) | 50 | 0.980 | 0.962 | 1.000 | 0.980 |
| English (UCI) | 771 | 0.992 | 0.978 | 0.957 | 0.968 |
| Roman Urdu templates | 142 | 1.000 | 1.000 | 1.000 | 1.000 |
| English templates | 36 | 1.000 | 1.000 | 1.000 | 1.000 |

![Confusion matrix](artifacts/confusion_matrix.png)
![Loss curves](artifacts/loss_curves.png)

**Be careful reading these numbers.** Template groups are easy by construction. The honest Roman Urdu number is the 50-message *real* group,
which is small, so treat it as an indication, not a guarantee. An earlier version trained only on templates scored about 0.99 on templates but
caught only 11% of the team-written real scams; adding real messages and link-free templates fixed that. This is why real data matters.

## Optuna and MLflow

* `src/tune.py`: Optuna search over model type, embedding size, dropout, learning rate, batch size, filters, kernel sizes and hidden units.
  One MLflow **parent run** (`optuna_study`) and one **child run per trial**, logging parameters and per-epoch train/validation loss, accuracy, precision, recall and F1.
* `src/final_train.py`: trains the best settings, evaluates once on the test set, logs test metrics (overall and per group), the confusion matrix and loss curves,
  and registers the model as **`ScamSMSDetector`** in the MLflow Model Registry.
* Best settings: CNN, embedding 64, dropout 0.11, learning rate 0.00023, batch size 32, 256 filters, kernels 3-5-7.

Add your MLflow screenshots to `screenshots/` and link them here.

## Chat assistant

`src/chatbot.py` is a small rule-based assistant wrapped around the trained model (no external LLM, works offline):

* **Paste a message:** runs the PyTorch model, shows scam probability, lists warning signs (link, OTP/PIN request, urgency, prize/loan, fee, impersonation) and advice.
* **Ask why / what to do:** explains the last checked message.
* **Safety questions** in English or Roman Urdu: *I shared my OTP*, *I clicked a link*, *I lost money*, *how do I report a scam*, *what is phishing*, *how to spot a scam*, privacy, and more.
* Helplines used (verified on PTA / FIA pages): FIA Cyber Crime **1991**, PTA complaints **0800-55055**, report spam SMS to **9000**, SBP cpd.helpdesk@sbp.org.pk for banking fraud.

## Run locally

```bash
python -m venv venv
venv\Scripts\activate            # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

python src/build_data.py         # builds data/processed/*.csv
python src/tune.py               # Optuna + MLflow (30 trials, about 1.5 h; N_TRIALS=2 EPOCHS=1 for a quick test)
python src/final_train.py        # final model, plots, registry  (EPOCHS=5 for a quick test)
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000
streamlit run app/app.py                              # http://localhost:8501

python src/predict_live.py "Aap ka account block ho jayega, PIN bhej dein"   # load the MLflow-registered model and predict live
python src/trace_batch.py        # print tensor shapes of one batch through the model
python tests/test_chatbot.py     # chatbot routing tests
python tests/test_app.py         # end-to-end app requirement tests
```

## Deploy (Hugging Face Spaces, free)

```bash
python scripts/make_space_folder.py   # creates space_upload/ with exactly the files the Space needs
```
Create a Space (SDK: **Streamlit**) and upload the contents of `space_upload/`. Vercel cannot be used because PyTorch is too large for it.

## Project structure

```
app/app.py            Streamlit app (detector, chat assistant, results)
src/preprocess.py     text cleaning and privacy tags
src/build_data.py     builds train/val/test (UCI + templates + real messages)
src/dataset.py        character vocabulary, PyTorch Dataset, class weights
src/models.py         CharCNN and CharBiLSTM
src/train.py          training loop and evaluation
src/tune.py           Optuna + MLflow
src/final_train.py    final model, per-group results, plots, model registry
src/report.py         per-group metric tables
src/predict_live.py   loads the model logged in MLflow and predicts live
src/trace_batch.py    prints tensor shapes of one batch (viva)
src/chatbot.py        chat assistant
artifacts/            trained model, vocabulary, metrics, plots
tests/                chatbot and app tests
VIVA_NOTES.md         what to say and show for each viva rubric item
scripts/              Hugging Face bundle builder
index.html            landing page
```

## Limitations

* Most Roman Urdu training data is template-generated; only 197 messages are real and 50 of them form the real test group. Real-world accuracy will be lower than the headline numbers.
* The model reads text only. It cannot check whether a link is genuine, and new scam styles can fool it.
* The keyword warning signs and the chat assistant are simple rules, separate from the neural network.
* Messages should not contain real personal data; the app does not store them.

## Credits and licenses

* English data: UCI SMS Spam Collection, T. A. Almeida, J. M. Gómez Hidalgo, A. Yamakami (2011), *Contributions to the study of SMS spam filtering*, DocEng'11. Check the license on the dataset page and cite it.
* Built with PyTorch, Optuna, MLflow, scikit-learn and Streamlit.
* Team: HTN-GROUP.
