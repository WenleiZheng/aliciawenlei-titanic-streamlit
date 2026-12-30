"""Data loading, model and cross-validated evaluation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "titanic.csv"
NUMERIC = ["Age", "SibSp", "Parch", "Fare"]
CATEGORICAL = ["Pclass", "Sex"]
FEATURES = CATEGORICAL + NUMERIC


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def build_pipeline(categorical=CATEGORICAL, numeric=NUMERIC) -> Pipeline:
    """Imputation and scaling live inside the pipeline, so cross-validation fits
    them on the training folds only."""
    transformers = [("categorical", OneHotEncoder(drop="if_binary"), categorical)]
    if numeric:
        transformers.append(
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric)
        )
    return make_pipeline(ColumnTransformer(transformers), LogisticRegression(max_iter=1000))


def train_model(df: pd.DataFrame) -> Pipeline:
    return build_pipeline().fit(df[FEATURES], df["Survived"])


def predict(model: Pipeline, passenger: dict) -> float:
    """Survival probability for one passenger given as {feature: value}."""
    return float(model.predict_proba(pd.DataFrame([passenger], columns=FEATURES))[0, 1])


def evaluate(df: pd.DataFrame) -> dict:
    """Accuracy and ROC AUC over 10 x 5-fold cross-validation, with two baselines."""
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
    candidates = {
        "majority_class": DummyClassifier(),
        "sex_only": build_pipeline(categorical=["Sex"], numeric=[]),
        "model": build_pipeline(),
    }
    results = {}
    for name, estimator in candidates.items():
        scores = cross_validate(
            estimator, df[FEATURES], df["Survived"], cv=folds, scoring=["accuracy", "roc_auc"]
        )
        results[name] = {
            metric: round(float(scores[f"test_{metric}"].mean()), 3)
            for metric in ["accuracy", "roc_auc"]
        }
    return results
