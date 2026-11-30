from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .dados import SEED

REFERENCIA = "Classe mais comum (referência)"
MODELOS = {
    "Regressão Logística": lambda: LogisticRegression(max_iter=2000),
    "Árvore de Decisão": lambda: DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, random_state=SEED),
    "k-NN": lambda: KNeighborsClassifier(n_neighbors=15),
    "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=SEED),
    REFERENCIA: lambda: DummyClassifier(strategy="most_frequent"),
}
MINIMO = ["G1", "failures"]
DEPOIS_DA_DECISAO = ["G2", "absences"]


@dataclass
class Resultado:
    nome: str
    pipeline: Pipeline
    metricas: dict
    X_treino: pd.DataFrame
    X_teste: pd.DataFrame
    y_treino: pd.Series
    y_teste: pd.Series
    proba: object


def dividir(X, y, teste=0.30):
    return train_test_split(X, y, test_size=teste, stratify=y, random_state=SEED)


def montar_pipeline(X, estimador):
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", Pipeline([("imputa", SimpleImputer(strategy="median")), ("escala", StandardScaler())]), num),
        ("cat", Pipeline([("imputa", SimpleImputer(strategy="most_frequent", missing_values=None)),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))]), cat),
    ])
    return Pipeline([("pre", pre), ("modelo", estimador)])


def _normalizar(X):
    X = X.copy()
    for c in X.select_dtypes(exclude="number"):
        X[c] = X[c].astype(object).where(X[c].notna(), None)
    return X


def avaliar(y, pred, proba):
    """A classe negativa (reprovado) é a que interessa à intervenção."""
    return {"acuracia": accuracy_score(y, pred), "precisao": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba),
            "recall_negativa": recall_score(y, pred, pos_label=0), "f1_negativa": f1_score(y, pred, pos_label=0)}


def regra_g1(X, y, corte=10):
    """Regra sem modelo: nota do 1º período abaixo do corte conta como em risco."""
    return {k: float(v) for k, v in avaliar(y, (X["G1"] >= corte).astype(int), X["G1"]).items()}


def treinar(X, y, nomes, teste=0.30, cv=True):
    X = _normalizar(X)
    Xa, Xb, ya, yb = dividir(X, y, teste)
    saida = {}
    for nome in nomes:
        p = montar_pipeline(X, MODELOS[nome]()).fit(Xa, ya)
        proba = p.predict_proba(Xb)[:, 1]
        m = avaliar(yb, p.predict(Xb), proba)
        if cv:
            f = cross_val_score(montar_pipeline(X, MODELOS[nome]()), Xa, ya, scoring="f1",
                                cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
            m |= {"f1_cv": f.mean(), "f1_cv_dp": f.std()}
        saida[nome] = Resultado(nome, p, {k: float(v) for k, v in m.items()}, Xa, Xb, ya, yb, proba)
    return saida


def cenarios(df, bloqueadas, alvo="G3"):
    tudo = [c for c in df.columns if c != alvo]
    politica = [c for c in tudo if c not in bloqueadas]
    return {"A. Todas as colunas": tudo, "B. Política ligada": politica,
            "C. Só o que existe no 1º período": [c for c in politica if c not in DEPOIS_DA_DECISAO],
            "D. Mínimo (G1 e failures)": [c for c in tudo if c in MINIMO]}
