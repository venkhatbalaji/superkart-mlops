# SuperKart — Automated MLOps Pipeline (Template)

This repo is structured to match the **Advanced ML & MLOps: SuperKart** rubric:
- HF Dataset: raw + cleaned train/test
- Model training + tuning + evaluation
- Model registration to HF Model Hub
- Streamlit deployment to HF Spaces (Docker-friendly)
- GitHub Actions workflow to automate everything

## 1) Local setup
```bash
python -m venv .venv
source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

## 2) Hugging Face auth
Create a **write** token on Hugging Face and set it as env var:
```bash
export HF_TOKEN=hf_xxx
```
Then login:
```bash
hf auth login --token $HF_TOKEN
```

## 3) Configure your HF repos
Edit `configs.json` with:
- hf_username
- dataset_repo (type=dataset)
- model_repo (type=model)
- space_repo (type=space)

## 4) One-command training + push
```bash
python src/training/pipeline.py --config configs.json
```

## 5) Deploy/update Space
```bash
python src/deployment/push_space.py --config configs.json
```

> In CI, set `HF_TOKEN` as a GitHub secret. See `.github/workflows/pipeline.yml`.
