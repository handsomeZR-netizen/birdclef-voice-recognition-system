from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import Step3Config


def build_ml_models(config: Step3Config) -> dict[str, object]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    OneVsRestClassifier(
                        LogisticRegression(
                            max_iter=config.logistic_max_iter,
                            class_weight="balanced",
                            solver="liblinear",
                            random_state=config.random_seed,
                        )
                    ),
                ),
            ]
        ),
        "linear_svm": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    OneVsRestClassifier(
                        LinearSVC(
                            class_weight="balanced",
                            random_state=config.random_seed,
                            dual="auto",
                            max_iter=5000,
                        )
                    ),
                ),
            ]
        ),
        "random_forest": OneVsRestClassifier(
            RandomForestClassifier(
                n_estimators=config.rf_estimators,
                max_depth=config.rf_max_depth,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=config.random_seed,
                n_jobs=-1,
            )
        ),
        "knn": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    OneVsRestClassifier(
                        KNeighborsClassifier(
                            n_neighbors=config.knn_neighbors,
                            weights="distance",
                        )
                    ),
                ),
            ]
        ),
    }
