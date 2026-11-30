import pandas as pd
import pytest
from governanca import dados, qualidade as q


def test_completude():
    df = pd.DataFrame({"a": [1, None], "b": [1, 2]})
    assert q.completude(df) == pytest.approx(0.75)


def test_unicidade_conta_linha_repetida():
    assert q.unicidade(pd.DataFrame({"a": [1, 1, 2, 3]})) == pytest.approx(0.75)


def test_consistencia_encontra_variante_de_caixa_e_espaco():
    df = pd.DataFrame({"s": ["Male", " male", "Female", "Female"]})
    assert q.variantes(df) == {"s": [[" male", "Male"]]}
    assert q.consistencia(df) == pytest.approx(0.5)


def test_consistencia_sem_texto_e_total():
    assert q.consistencia(pd.DataFrame({"a": [1, 2]})) == 1.0


def test_regras_do_student_tem_pelo_menos_tres_novas():
    assert sum(r.nova for r in q.REGRAS["Student Performance"]) >= 3


def test_regra_da_nota_final_zero_pega_os_38_casos():
    r = q.avaliar_regras(dados.carregar("Student Performance"), "Student Performance").set_index("id")
    assert r.loc["N1", "violacoes"] == 38
    assert r.loc["N2", "violacoes"] == 13
    assert r.loc["N3", "violacoes"] == 16


def test_regra_de_dominio_reprova_idade_fora_da_faixa():
    df = dados.carregar("Student Performance").copy()
    df.loc[0, "age"] = 40
    r = q.avaliar_regras(df, "Student Performance").set_index("id")
    assert r.loc["D1", "violacoes"] == 1


def test_indice_e_a_media_das_quatro_dimensoes():
    df = dados.carregar("Student Performance")
    i = q.indice(df, "Student Performance")
    dims = [i[k] for k in ("completude", "unicidade", "validade", "consistencia")]
    assert i["indice"] == pytest.approx(sum(dims) / 4)


def test_sem_regras_a_validade_nao_entra_no_indice():
    i = q.indice(pd.DataFrame({"a": [1, 2]}), "CSV enviado")
    assert i["validade"] is None
    assert i["indice"] == 1.0


def test_qualidade_por_coluna_conta_violacoes():
    c = q.por_coluna(dados.carregar("Student Performance"), "Student Performance").set_index("coluna")
    assert c.loc["G3", "violacoes"] >= 38
    assert c.loc["age", "ausentes"] == 0
