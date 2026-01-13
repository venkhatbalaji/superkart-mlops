import argparse
import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, create_repo, hf_hub_download
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor
from dotenv import load_dotenv

RANDOM_STATE = 42
TARGET_COL = "Product_Store_Sales_Total"


def load_raw_from_hf(dataset_repo: str, token: str, filename: str) -> pd.DataFrame:
    raw_path = hf_hub_download(
        repo_id=dataset_repo,
        repo_type="dataset",
        filename=filename,
        token=token,
    )
    return pd.read_csv(raw_path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Drop identifier-like column (unique per row in provided dataset)
    if "Product_Id" in df.columns:
        df = df.drop(columns=["Product_Id"])
    return df


def split_and_save(df: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    return train_path, test_path


def build_model(X: pd.DataFrame):
    # Split columns for appropriate preprocessing by dtype.
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    model = GradientBoostingRegressor(random_state=RANDOM_STATE)

    pipe = Pipeline(
        steps=[
            ("preprocess", pre),
            ("model", model),
        ]
    )

    # Reasonable, fast-ish tuning space
    param_dist = {
        "model__n_estimators": [150, 250, 400, 600],
        "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
        "model__max_depth": [2, 3, 4],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__min_samples_leaf": [1, 2, 4],
    }

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_dist,
        n_iter=25,
        scoring="neg_root_mean_squared_error",
        cv=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    return search


def eval_and_report(model, X_test, y_test):
    # Return a compact metrics payload for logging and upload.
    preds = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def ensure_hf_repo(repo_id: str, repo_type: str):
    # Create repo if it doesn't exist (no-op otherwise).
    create_repo(repo_id=repo_id, repo_type=repo_type, exist_ok=True)


def upload_dataset_files(api: HfApi, repo_id: str, train_path: Path, test_path: Path):
    # Upload cleaned splits into the dataset repository.
    api.upload_file(
        path_or_fileobj=str(train_path),
        path_in_repo="clean/train.csv",
        repo_id=repo_id,
        repo_type="dataset",
    )
    api.upload_file(
        path_or_fileobj=str(test_path),
        path_in_repo="clean/test.csv",
        repo_id=repo_id,
        repo_type="dataset",
    )


def ensure_raw_in_hf(api: HfApi, repo_id: str, raw_csv_path: Path, filename: str):
    # Upload local raw CSV to the dataset repo if it's missing remotely.
    if not raw_csv_path.exists():
        raise FileNotFoundError(
            f"Raw CSV not found locally at {raw_csv_path}. "
            "Provide --raw_csv or ensure the file exists."
        )
    api.upload_file(
        path_or_fileobj=str(raw_csv_path),
        path_in_repo=filename,
        repo_id=repo_id,
        repo_type="dataset",
    )


def main():
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to configs.json")
    ap.add_argument(
        "--raw_csv",
        default="SuperKart.csv",
        help="Local raw CSV path (only for first run)",
    )
    ap.add_argument("--out_dir", default="data", help="Output dir for split files")
    args = ap.parse_args()
    HF_TOKEN = os.getenv("HF_TOKEN")
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN is missing. Add it to your .env file.")

    cfg = json.loads(Path(args.config).read_text())
    dataset_repo = cfg["dataset_repo"]
    model_repo = cfg["model_repo"]

    api = HfApi(token=os.environ["HF_TOKEN"])

    # 1) Data registration (raw)
    ensure_hf_repo(dataset_repo, "dataset")
    raw_filename = "raw/SuperKart.csv"
    try:
        # Prefer downloading raw data from HF to enforce the rubric requirement.
        raw_df = load_raw_from_hf(dataset_repo, HF_TOKEN, raw_filename)
    except Exception:
        ensure_raw_in_hf(api, dataset_repo, Path(args.raw_csv), raw_filename)
        raw_df = load_raw_from_hf(dataset_repo, HF_TOKEN, raw_filename)

    # 2) Data preparation
    clean_df = clean(raw_df)
    train_path, test_path = split_and_save(clean_df, Path(args.out_dir))
    upload_dataset_files(api, dataset_repo, train_path, test_path)

    # 3) Model training (load train/test from HF dataset repo)
    # Always read splits from HF to keep a single source of truth.
    train_local = hf_hub_download(
        repo_id=dataset_repo, repo_type="dataset", filename="clean/train.csv"
    )
    test_local = hf_hub_download(
        repo_id=dataset_repo, repo_type="dataset", filename="clean/test.csv"
    )
    train_df = pd.read_csv(train_local)
    test_df = pd.read_csv(test_local)

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL]

    search = build_model(X_train)
    search.fit(X_train, y_train)

    best = search.best_estimator_
    metrics = eval_and_report(best, X_test, y_test)

    # Save artifacts
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    model_path = artifacts_dir / "model.joblib"
    joblib.dump(best, model_path)

    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps({"best_params": search.best_params_, "metrics": metrics}, indent=2)
    )

    # 4) Model registration to HF Model Hub
    ensure_hf_repo(model_repo, "model")
    api.upload_file(
        path_or_fileobj=str(model_path),
        path_in_repo="model.joblib",
        repo_id=model_repo,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj=str(metrics_path),
        path_in_repo="metrics.json",
        repo_id=model_repo,
        repo_type="model",
    )

    print("DONE")
    print("Model repo:", f"https://huggingface.co/{model_repo}")
    print("Dataset repo:", f"https://huggingface.co/datasets/{dataset_repo}")
    print("Metrics:", metrics)


if __name__ == "__main__":
    main()
