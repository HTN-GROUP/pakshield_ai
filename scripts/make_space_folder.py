"""Builds ./space_upload/ : exactly the files a Hugging Face Space (Streamlit SDK) needs.
Run from the project root:   python scripts/make_space_folder.py
Then upload the CONTENTS of space_upload/ to your Space (Files -> Add file -> Upload files).
Re-run it after every retraining so the Space gets the new model.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "space_upload"
if OUT.exists():
    shutil.rmtree(OUT)

FILES = [
    "app/app.py",
    "src/models.py", "src/dataset.py", "src/preprocess.py", "src/chatbot.py",
    "artifacts/model.pt", "artifacts/vocab.json", "artifacts/best_params.json",
    "artifacts/test_metrics.json", "artifacts/per_group_metrics.json",
    "artifacts/confusion_matrix.png", "artifacts/loss_curves.png",
    ".streamlit/config.toml",
]
for f in FILES:
    src = ROOT / f
    if not src.exists():
        print("MISSING:", f)
        continue
    dst = OUT / f
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

(OUT / "requirements.txt").write_text("torch\nstreamlit\npandas\n", encoding="utf-8")
(OUT / "README.md").write_text(
    "---\ntitle: PakShield AI\nsdk: streamlit\napp_file: app/app.py\npinned: false\n---\n\n"
    "# PakShield AI\n\nScam / fraud SMS detector and safety chat assistant for English and Roman Urdu.\n"
    "Code: https://github.com/HTN-GROUP/pakshield_ai\n", encoding="utf-8")
print("Done. Upload everything inside:", OUT)
for p in sorted(OUT.rglob("*")):
    if p.is_file():
        print("  ", p.relative_to(OUT))
