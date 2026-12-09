# Fake News Detector

A Streamlit text-classification demo. Upload a labelled CSV, train a TF-IDF + Logistic Regression model, and classify a news article.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Dataset format

Upload a CSV containing:

| Column | Description |
| --- | --- |
| `text` | News article or headline text |
| `label` | `FAKE` / `REAL`, or `0` / `1` respectively |

The app requires at least 10 usable rows and examples from both classes. The training dataset is not bundled with this repository.

## Important

This is an educational classifier, not a fact-checking service. A model prediction does not establish whether a claim is true. Verify important claims with reliable independent sources.
