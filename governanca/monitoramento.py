import numpy as np
import pandas as pd

LIMIAR_ATENCAO, LIMIAR_MUDANCA = 0.10, 0.25
FAIXAS = 5


def psi(esperado, atual, faixas=FAIXAS):
    e, a = pd.Series(esperado).dropna(), pd.Series(atual).dropna()
    if pd.api.types.is_numeric_dtype(e) and e.nunique() > 10:
        cortes = np.unique(np.quantile(e, np.linspace(0, 1, faixas + 1)))
        cortes[0], cortes[-1] = -np.inf, np.inf
        pe, pa = np.histogram(e, cortes)[0] / len(e), np.histogram(a, cortes)[0] / len(a)
    else:
        niveis = sorted(set(e) | set(a), key=str)
        pe = e.value_counts().reindex(niveis, fill_value=0).to_numpy() / len(e)
        pa = a.value_counts().reindex(niveis, fill_value=0).to_numpy() / len(a)
    # Meia observação no lugar do zero para o logaritmo existir
    pe, pa = np.where(pe == 0, 0.5 / len(e), pe), np.where(pa == 0, 0.5 / len(a), pa)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def psi_ruido(n_treino, n_producao, faixas):
    """PSI médio quando as duas amostras vêm da mesma população."""
    return (faixas - 1) * (1 / n_treino + 1 / n_producao)


def situacao(valor):
    if valor < LIMIAR_ATENCAO:
        return "estável"
    return "atenção" if valor <= LIMIAR_MUDANCA else "mudança significativa"


def deslocar(serie, intensidade, seed=42):
    """Numérica anda `intensidade` desvios-padrão; categórica migra para o valor mais raro."""
    if intensidade == 0:
        return serie.copy()
    if pd.api.types.is_numeric_dtype(serie):
        novo = (serie + intensidade * serie.std()).clip(serie.min(), serie.max())
        return novo.round().astype(serie.dtype) if pd.api.types.is_integer_dtype(serie) else novo
    raro = serie.value_counts().idxmin()
    sorteio = np.random.default_rng(seed).random(len(serie)) < min(abs(intensidade) / 3, 1)
    return serie.mask(sorteio, raro)
