from dataclasses import dataclass
from typing import Callable

import pandas as pd


@dataclass(frozen=True)
class Regra:
    id: str
    descricao: str
    colunas: tuple
    valida: Callable[[pd.DataFrame], pd.Series]
    nova: bool = False


def _entre(*cols, lo, hi):
    return lambda d: d[list(cols)].apply(lambda s: s.between(lo, hi)).all(axis=1)


def _dominio(dominios):
    return lambda d: pd.concat([d[c].isin(v) for c, v in dominios.items()], axis=1).all(axis=1)


SIM_NAO = {c: ["yes", "no"] for c in ("schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic")}
TEXTO = {"school": ["GP", "MS"], "sex": ["F", "M"], "address": ["U", "R"], "famsize": ["LE3", "GT3"], "Pstatus": ["T", "A"],
         "Mjob": ["teacher", "health", "services", "at_home", "other"], "Fjob": ["teacher", "health", "services", "at_home", "other"],
         "reason": ["home", "reputation", "course", "other"], "guardian": ["mother", "father", "other"]} | SIM_NAO
ESCALA = ("famrel", "freetime", "goout", "Dalc", "Walc", "health")

REGRAS = {
    "Student Performance": [
        Regra("D1", "Idade entre 15 e 22", ("age",), _entre("age", lo=15, hi=22)),
        Regra("D2", "Notas G1, G2 e G3 entre 0 e 20", ("G1", "G2", "G3"), _entre("G1", "G2", "G3", lo=0, hi=20)),
        Regra("D3", "Escolaridade dos pais entre 0 e 4", ("Medu", "Fedu"), _entre("Medu", "Fedu", lo=0, hi=4)),
        Regra("D4", "Escalas de 1 a 5 dentro da faixa", ESCALA, _entre(*ESCALA, lo=1, hi=5)),
        Regra("D5", "Faixas de tempo entre 1 e 4", ("traveltime", "studytime"), _entre("traveltime", "studytime", lo=1, hi=4)),
        Regra("D6", "Textos dentro do domínio documentado", tuple(TEXTO), _dominio(TEXTO)),
        Regra("D7", "Faltas entre 0 e 93", ("absences",), _entre("absences", lo=0, hi=93)),
        Regra("N1", "Nota final zero só vale se o 1º período também foi zero", ("G3",),
              lambda d: ~((d.G3 == 0) & (d.G1 > 0)), True),
        Regra("N2", "Nota zero no 2º período só vale se o 1º também foi zero", ("G2",),
              lambda d: ~((d.G2 == 0) & (d.G1 > 0)), True),
        Regra("N3", "failures segue a codificação documentada (0, 1, 2 ou 4)", ("failures",),
              lambda d: d.failures.isin([0, 1, 2, 4]), True),
        Regra("N4", "Quem zerou a nota final tem alguma falta registrada", ("absences",),
              lambda d: ~((d.G3 == 0) & (d.absences == 0)), True),
        Regra("N5", "Álcool no fim de semana não é menor que em dia útil", ("Dalc", "Walc"), lambda d: d.Walc >= d.Dalc, True),
        Regra("N6", "Quem tem 2 ou mais reprovações tem 16 anos ou mais", ("failures", "age"),
              lambda d: ~((d.failures >= 2) & (d.age < 16)), True),
    ],
    "Adult Income": [Regra("D1", "Idade entre 17 e 90", ("age",), _entre("age", lo=17, hi=90)),
                     Regra("D2", "Horas semanais entre 1 e 99", ("hours-per-week",), _entre("hours-per-week", lo=1, hi=99))],
    "German Credit": [Regra("D1", "Valor do crédito maior que zero", ("credit_amount",), lambda d: d.credit_amount > 0),
                      Regra("D2", "Idade entre 18 e 100", ("age",), _entre("age", lo=18, hi=100))],
    "COMPAS": [Regra("D1", "Idade entre 18 e 100", ("age",), _entre("age", lo=18, hi=100)),
               Regra("D2", "Antecedentes não negativos", ("priors_count",), lambda d: d.priors_count >= 0)],
}


def completude(df):
    return float(1 - df.isna().mean().mean())


def unicidade(df):
    return float(1 - df.duplicated().mean())


def variantes(df):
    """Grafias que só diferem por maiúsculas ou espaços."""
    saida = {}
    for c in df.select_dtypes(exclude="number"):
        vals = pd.Series(df[c].dropna().astype(str).unique())
        grupos = [sorted(g) for _, g in vals.groupby(vals.str.strip().str.lower()) if len(g) > 1]
        if grupos:
            saida[c] = grupos
    return saida


def consistencia(df):
    texto = df.select_dtypes(exclude="number")
    if texto.empty:
        return 1.0
    v = variantes(df)
    ruins = sum(df[c].astype(str).isin([x for g in grupos for x in g]).sum() for c, grupos in v.items())
    return float(1 - ruins / texto.size)


def avaliar_regras(df, base):
    linhas = []
    for r in REGRAS.get(base, []):
        if not set(r.colunas) <= set(df.columns):
            continue
        ok = r.valida(df)
        linhas.append((r.id, r.descricao, ", ".join(r.colunas), "nova" if r.nova else "domínio", int((~ok).sum()), float(ok.mean())))
    return pd.DataFrame(linhas, columns=["id", "regra", "colunas", "tipo", "violacoes", "conformidade"])


def indice(df, base):
    r = avaliar_regras(df, base)
    d = {"completude": completude(df), "unicidade": unicidade(df),
         "validade": float(r["conformidade"].mean()) if len(r) else None, "consistencia": consistencia(df)}
    vals = [v for v in d.values() if v is not None]
    return d | {"indice": sum(vals) / len(vals)}


def por_coluna(df, base):
    regras = [r for r in REGRAS.get(base, []) if set(r.colunas) <= set(df.columns)]
    falhas = {r.id: ~r.valida(df) for r in regras}
    linhas = []
    for c in df.columns:
        ruim = pd.Series(False, index=df.index)
        for r in regras:
            if c in r.colunas:
                ruim |= falhas[r.id]
        linhas.append((c, int(df[c].isna().sum()), int(df[c].nunique()), int(ruim.sum()),
                       1 - float((ruim | df[c].isna()).mean())))
    return pd.DataFrame(linhas, columns=["coluna", "ausentes", "distintos", "violacoes", "qualidade"])
