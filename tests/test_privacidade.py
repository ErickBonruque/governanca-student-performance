import pandas as pd
from governanca import dados, privacidade as p


def test_k_conta_o_menor_grupo():
    r = p.k_anonimato(pd.DataFrame({"a": [1, 1, 2]}), ["a"])
    assert r["k"] == 1 and r["unicos"] == 1 and r["pct_unicos"] == 1 / 3


def test_treze_atributos_deixam_98_por_cento_unicos():
    r = p.k_anonimato(dados.carregar("Student Performance"), p.CHAVE_UCI)
    assert r["unicos"] == 387


def test_duas_colunas_reduzem_a_unicidade():
    df = dados.carregar("Student Performance")
    assert p.k_anonimato(df, ["G1", "failures"])["pct_unicos"] < 0.10
