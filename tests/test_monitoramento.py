import numpy as np
import pandas as pd
import pytest
from governanca import monitoramento as mo


def test_psi_de_distribuicoes_iguais_e_zero():
    s = pd.Series(np.arange(100))
    assert mo.psi(s, s) == pytest.approx(0)


def test_psi_confere_com_a_conta_a_mao():
    e = pd.Series(["a"] * 50 + ["b"] * 50)
    a = pd.Series(["a"] * 25 + ["b"] * 75)
    esperado = (0.25 - 0.5) * np.log(0.25 / 0.5) + (0.75 - 0.5) * np.log(0.75 / 0.5)
    assert mo.psi(e, a) == pytest.approx(esperado)


def test_psi_categoria_nova_e_finito_e_alto():
    v = mo.psi(pd.Series(["a"] * 50), pd.Series(["b"] * 50))
    assert np.isfinite(v) and v > 0.25


def test_psi_valor_fora_da_faixa_de_treino_entra_na_conta():
    e = pd.Series(np.arange(100.0))
    assert mo.psi(e, e + 1000) > 0.25


@pytest.mark.parametrize("v,s", [(0.05, "estável"), (0.10, "atenção"), (0.25, "atenção"), (0.26, "mudança significativa")])
def test_limiares(v, s):
    assert mo.situacao(v) == s


def test_deslocar_respeita_a_faixa_observada():
    s = pd.Series([0, 10, 20])
    d = mo.deslocar(s, -3)
    assert d.min() == 0 and d.mean() < s.mean()


def test_deslocar_zero_nao_muda_nada():
    s = pd.Series([1, 2, 3])
    assert mo.deslocar(s, 0).equals(s)


def test_deslocar_categorica_leva_para_a_categoria_menos_comum():
    s = pd.Series(["a"] * 80 + ["b"] * 20)
    d = mo.deslocar(s, 1.5)
    assert (d == "b").mean() > 0.2


def test_ruido_esperado_do_psi():
    assert mo.psi_ruido(276, 119, 10) == pytest.approx(9 * (1 / 276 + 1 / 119))
