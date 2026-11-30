import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
SEED = 42


@dataclass(frozen=True)
class Base:
    nome: str
    fonte: str
    licenca: str
    versao: str
    alvo: str
    regra_alvo: str
    positivo: Callable[[pd.Series], pd.Series]
    rotulos: tuple  # (classe 0, classe 1)
    carregar: Callable[[], pd.DataFrame]
    excluir: list = field(default_factory=list)


def ler_csv(origem):
    bruto = origem.read() if hasattr(origem, "read") else Path(origem).read_bytes()
    texto = bruto.decode("utf-8-sig", errors="replace")
    cab = texto.split("\n", 1)[0]
    return pd.read_csv(io.StringIO(texto), sep=";" if cab.count(";") > cab.count(",") else ",")


def hash_arquivo(caminho):
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def hash_df(df):
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def criar_alvo(df, base):
    return base.positivo(df[base.alvo]).astype(int).rename("alvo")


def _openml(nome, versao):
    from sklearn.datasets import fetch_openml
    df = fetch_openml(nome, version=versao, as_frame=True, parser="auto").frame
    for c in df.select_dtypes("category"):
        df[c] = df[c].astype(object)
    return df


COMPAS_URL = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
COMPAS_COLUNAS = ["name", "dob", "sex", "age", "age_cat", "race", "juv_fel_count", "juv_misd_count", "juv_other_count",
                  "priors_count", "c_charge_degree", "two_year_recid"]

BASES = {
    "Student Performance": Base(
        "Student Performance", "UCI Machine Learning Repository, id 320, arquivo student-mat.csv",
        "CC BY 4.0", "UCI, doação de 26/11/2014, DOI 10.24432/C5TG7T", "G3", "G3 ≥ 10", lambda s: s >= 10,
        ("reprovado", "aprovado"), lambda: ler_csv(RAIZ / "dados" / "student-mat.csv")),
    "Adult Income": Base(
        "Adult Income", "OpenML adult v2 (censo dos EUA, 1994)", "CC BY 4.0 (UCI)", "OpenML adult v2", "class",
        "renda > 50 mil/ano", lambda s: s.astype(str).str.contains(">50K"), ("até 50K", "acima de 50K"),
        lambda: _openml("adult", 2)),
    "German Credit": Base(
        "German Credit", "OpenML credit-g v1", "CC BY 4.0 (UCI)", "OpenML credit-g v1", "class", "bom pagador",
        lambda s: s.astype(str) == "good", ("mau", "bom"), lambda: _openml("credit-g", 1)),
    "COMPAS": Base(
        "COMPAS", "Repositório propublica/compas-analysis", "não declarada no repositório, a verificar", "branch master",
        "two_year_recid", "reincidência em 2 anos", lambda s: s == 1, ("não reincidiu", "reincidiu"),
        lambda: pd.read_csv(COMPAS_URL)[COMPAS_COLUNAS]),
}


def carregar(nome):
    return BASES[nome].carregar()
