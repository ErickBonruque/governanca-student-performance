from governanca import catalogo, dados


def dic():
    return catalogo.montar_dicionario(dados.carregar("Student Performance"), "Student Performance")


def test_toda_coluna_tem_descricao_classificacao_e_justificativa_com_artigo():
    d = dic()
    assert len(d) == 33
    assert d["descricao"].str.len().gt(5).all()
    assert d["classificacao"].isin(catalogo.NIVEIS).all()
    assert d["justificativa"].str.contains("art. 5").all()


def test_sugestao_automatica_usa_so_o_nome_da_coluna():
    assert catalogo.sugerir_classificacao("health") == "Pessoal sensível"
    assert catalogo.sugerir_classificacao("age") == "Pessoal"
    assert catalogo.sugerir_classificacao("cpf") == "Identificador"
    assert catalogo.sugerir_classificacao("Dalc") == "Interno"


def test_coluna_revista_fica_marcada_como_alterada():
    d = dic().set_index("coluna")
    assert d.loc["Dalc", "alterada"]
    assert not d.loc["health", "alterada"]


def test_politica_bloqueia_sensivel_e_identificador():
    d = dic()
    assert set(catalogo.bloqueadas(d, True)) == {"health", "Dalc", "Walc", "romantic"}
    assert catalogo.bloqueadas(d, False) == []


def test_politica_segue_a_classificacao_editada():
    d = dic()
    d.loc[d.coluna == "school", "classificacao"] = "Identificador"
    assert "school" in catalogo.bloqueadas(d, True)


def test_base_desconhecida_recebe_so_a_sugestao():
    import pandas as pd
    d = catalogo.montar_dicionario(pd.DataFrame({"cpf": ["1"], "valor": [2]}), "CSV enviado")
    assert d.set_index("coluna").loc["cpf", "classificacao"] == "Identificador"
    assert not d["alterada"].any()
