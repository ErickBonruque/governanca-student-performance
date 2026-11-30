import numpy as np
import pandas as pd
import pytest
from governanca import dados, modelos as m


@pytest.fixture(scope="module")
def base():
    df = dados.carregar("Student Performance")
    return df.drop(columns="G3"), dados.criar_alvo(df, dados.BASES["Student Performance"])


def test_quatro_modelos_obrigatorios():
    assert {"Regressão Logística", "Árvore de Decisão", "Random Forest", "k-NN"} <= set(m.MODELOS)


def test_divisao_70_30_estratificada(base):
    a, b, ya, yb = m.dividir(*base)
    assert len(b) == 119
    assert abs(ya.mean() - yb.mean()) < 0.01


def test_todos_os_modelos_usam_a_mesma_divisao(base):
    X, y = base
    r = m.treinar(X, y, ["Regressão Logística", "k-NN"], cv=False)
    assert r["Regressão Logística"].y_teste.index.equals(r["k-NN"].y_teste.index)


def test_preprocessamento_e_ajustado_so_no_treino(base):
    X, y = base
    r = m.treinar(X[["G1", "failures"]], y, ["Regressão Logística"], cv=False)["Regressão Logística"]
    media = r.pipeline.named_steps["pre"].named_transformers_["num"].named_steps["escala"].mean_[0]
    a, *_ = m.dividir(X, y)
    assert media == pytest.approx(a["G1"].mean())


def test_baseline_mostra_que_a_acuracia_engana(base):
    X, y = base
    r = m.treinar(X, y, ["Classe mais comum (referência)"], cv=False)["Classe mais comum (referência)"]
    assert r.metricas["acuracia"] > 0.65
    assert r.metricas["recall_negativa"] == 0


def test_aceita_ausente_e_categoria_nova():
    X = pd.DataFrame({"n": [1.0, None, 3, 4] * 10, "c": ["a", "b", None, "a"] * 10})
    y = pd.Series([0, 1, 0, 1] * 10)
    p = m.treinar(X, y, ["Regressão Logística"], cv=False)["Regressão Logística"].pipeline
    assert p.predict(pd.DataFrame({"n": [2.0], "c": ["zzz"]})).shape == (1,)


def test_resultado_e_reprodutivel(base):
    X, y = base
    um = m.treinar(X, y, ["Random Forest"], cv=False)["Random Forest"].metricas
    dois = m.treinar(X, y, ["Random Forest"], cv=False)["Random Forest"].metricas
    assert um == dois


def test_cv_usa_so_o_treino(base):
    X, y = base
    r = m.treinar(X, y, ["Regressão Logística"], cv=True)["Regressão Logística"]
    assert 0 < r.metricas["f1_cv"] < 1 and r.metricas["f1_cv_dp"] > 0


def test_cenarios_de_minimizacao():
    df = dados.carregar("Student Performance")
    c = m.cenarios(df, ["health", "Dalc", "Walc", "romantic"])
    assert [len(v) for v in c.values()] == [32, 28, 26, 2]
    assert not any("G3" in v for v in c.values())


def test_regra_g1_marca_em_risco_abaixo_de_dez():
    X = pd.DataFrame({"G1": [9, 10, 5, 15]})
    r = m.regra_g1(X, pd.Series([0, 1, 1, 1]))
    assert r["recall_negativa"] == 1.0
    assert r["acuracia"] == 0.75


def test_cenario_minimo_segue_a_ordem_das_colunas_da_base():
    df = dados.carregar("Student Performance")
    d = list(m.cenarios(df, []).values())[-1]
    assert d == [c for c in df.columns if c in m.MINIMO]
