"""Treino local do classificador: o mesmo roteiro que depois vira o notebook do Colab.

Etapas: carga -> holdout -> comparação de KNN, Árvore, Naive Bayes e SVM com dados
originais, normalizados e padronizados (cross-validation) -> otimização de
hiperparâmetros com pipelines -> avaliação no conjunto de teste -> exportação.

Uso (na raiz do projeto):
    python ml/train.py
"""
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from features import FEATURES, TARGET, build_features

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "high_diamond_ranked_10min.csv"
MODEL_PATH = ROOT / "api" / "models" / "model.pkl"
MODEL_INFO_PATH = ROOT / "api" / "models" / "model.json"
GOLDEN_TEST_PATH = ROOT / "api" / "tests" / "data" / "golden_test.csv"

SEED = 7
TEST_SIZE = 0.20
CV_FOLDS = 10
SCORING = "accuracy"

log = logging.getLogger("train")

MODELS = {
    "KNN": KNeighborsClassifier(),
    "Árvore": DecisionTreeClassifier(random_state=SEED),
    "Naive Bayes": GaussianNB(),
    "SVM": SVC(random_state=SEED),
}

SCALERS = {
    "original": "passthrough",
    "normalizado": MinMaxScaler(),
    "padronizado": StandardScaler(),
}

# KNN e SVM dependem de distância/margem: sem escala o ouro (milhares) domina os
# demais atributos e o SVM linear quase não converge. Árvore e Naive Bayes não
# dependem de escala, então "passthrough" também entra na busca.
SCALED_ONLY = [MinMaxScaler(), StandardScaler()]
ANY_SCALING = [MinMaxScaler(), StandardScaler(), "passthrough"]

PARAM_GRIDS = {
    "KNN": [
        {
            "scaler": SCALED_ONLY,
            "model__n_neighbors": list(range(5, 52, 4)),
            "model__metric": ["euclidean", "manhattan"],
            "model__weights": ["uniform", "distance"],
        }
    ],
    "Árvore": [
        {
            "scaler": ANY_SCALING,
            "model__criterion": ["gini", "entropy"],
            "model__max_depth": [3, 4, 5, 6, 8, None],
            "model__min_samples_leaf": [1, 20, 50, 100],
        }
    ],
    "Naive Bayes": [
        {
            "scaler": ANY_SCALING,
            "model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1],
        }
    ],
    "SVM": [
        {"scaler": SCALED_ONLY, "model__kernel": ["linear"], "model__C": [0.1, 1, 10]},
        {"scaler": SCALED_ONLY, "model__kernel": ["rbf"], "model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]},
    ],
}


def load_dataset(source: Path | str = DATASET_PATH) -> pd.DataFrame:
    data = build_features(pd.read_csv(source))
    if data.isna().any().any():
        raise ValueError("O dataset contém valores ausentes.")
    return data


def make_pipeline(scaler, model) -> Pipeline:
    return Pipeline([("scaler", scaler), ("model", clone(model))])


def compare_baselines(X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold) -> pd.DataFrame:
    """Acurácia média em cross-validation de cada algoritmo com cada transformação."""
    rows = [
        {
            "modelo": name,
            "transformação": scaler_name,
            "acurácia": cross_val_score(make_pipeline(scaler, model), X, y, cv=cv, scoring=SCORING, n_jobs=-1).mean(),
        }
        for name, model in MODELS.items()
        for scaler_name, scaler in SCALERS.items()
    ]
    return pd.DataFrame(rows).pivot(index="modelo", columns="transformação", values="acurácia")


def tune_models(X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold) -> dict[str, GridSearchCV]:
    """Grid search de cada algoritmo; a transformação também é um hiperparâmetro."""
    searches = {}
    for name, model in MODELS.items():
        log.info("Otimizando %s...", name)
        search = GridSearchCV(make_pipeline("passthrough", model), PARAM_GRIDS[name], cv=cv, scoring=SCORING, n_jobs=-1)
        searches[name] = search.fit(X, y)
        log.info("%-12s CV=%.4f  %s", name, search.best_score_, search.best_params_)
    return searches


def with_probabilities(pipeline: Pipeline) -> Pipeline:
    """SVC só expõe predict_proba com probability=True; ligado só no modelo final por custo."""
    if isinstance(pipeline.named_steps["model"], SVC):
        return clone(pipeline).set_params(model__probability=True)
    return clone(pipeline)


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predicted = pipeline.predict(X_test)
    matrix = confusion_matrix(y_test, predicted)
    log.info("Matriz de confusão:\n%s", matrix)
    log.info("Relatório:\n%s", classification_report(y_test, predicted, target_names=["Vermelho", "Azul"]))
    return {
        "accuracy": accuracy_score(y_test, predicted),
        "f1": f1_score(y_test, predicted),
        "precision": precision_score(y_test, predicted),
        "recall": recall_score(y_test, predicted),
        "confusion_matrix": matrix.tolist(),
    }


def describe_params(params: dict) -> dict[str, str]:
    """Hiperparâmetros em texto legível (ex.: scaler=StandardScaler, C=10)."""
    readable = {}
    for key, value in params.items():
        name = key.removeprefix("model__")
        if name == "scaler":
            value = "nenhuma" if value == "passthrough" else type(value).__name__
        readable[name] = str(value)
    return readable


def build_model_info(
    best_name: str,
    searches: dict[str, GridSearchCV],
    metrics: dict,
    baseline: float,
    n_train: int,
    n_test: int,
) -> dict:
    """Metadados exibidos no painel "Sobre o modelo" da aplicação."""
    return {
        "algorithm": best_name,
        "params": describe_params(searches[best_name].best_params_),
        "features": list(FEATURES),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "n_train": n_train,
        "n_test": n_test,
        "cv_folds": CV_FOLDS,
        "test_metrics": {k: round(v, 4) for k, v in metrics.items() if k != "confusion_matrix"},
        "confusion_matrix": metrics["confusion_matrix"],
        "baseline_accuracy": round(baseline, 4),
        "comparison": [
            {
                "algorithm": name,
                "cv_accuracy": round(search.best_score_, 4),
                "params": describe_params(search.best_params_),
            }
            for name, search in searches.items()
        ],
    }


def export(pipeline: Pipeline, model_path: Path = MODEL_PATH) -> str:
    """Salva o Pipeline completo (transformação + modelo) e o SHA-256 ao lado."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model_path.with_name(model_path.name + ".sha256").write_text(digest)
    return digest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data = load_dataset()
    X, y = data[list(FEATURES)], data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    log.info("Comparação inicial (acurácia média, %d folds):\n%s", CV_FOLDS, compare_baselines(X_train, y_train, cv).round(4))

    searches = tune_models(X_train, y_train, cv)
    best_name = max(searches, key=lambda name: searches[name].best_score_)
    log.info("Melhor modelo: %s", best_name)

    final = with_probabilities(searches[best_name].best_estimator_).fit(X_train, y_train)
    metrics = evaluate(final, X_test, y_test)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train).score(X_test, y_test)
    log.info("Teste: acurácia=%.4f  F1=%.4f  (baseline=%.4f)", metrics["accuracy"], metrics["f1"], baseline)

    GOLDEN_TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    X_test.assign(**{TARGET: y_test}).to_csv(GOLDEN_TEST_PATH, index=False)
    digest = export(final)
    info = build_model_info(best_name, searches, metrics, baseline, len(X_train), len(X_test))
    MODEL_INFO_PATH.write_text(json.dumps(info, ensure_ascii=False, indent=2))
    log.info("Modelo salvo em %s (sha256=%s)", MODEL_PATH.relative_to(ROOT), digest[:12])


if __name__ == "__main__":
    main()
