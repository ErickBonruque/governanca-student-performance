from governanca import catalogo, politicas as po


def test_matriz_cobre_toda_classificacao():
    assert set(po.MATRIZ_ACESSO["classificacao"]) == set(catalogo.NIVEIS)
    assert {"papel", "ler", "escrever", "excluir"} <= set(po.MATRIZ_ACESSO.columns)


def test_todo_incidente_tem_decisao_e_responsavel():
    assert (po.INCIDENTES[["decisao", "responsavel", "evidencia"]].apply(lambda s: s.str.len() > 3)).all().all()


def test_model_card_traz_parecer_e_condicoes():
    t = po.model_card(dict(base="B", versao="v1", hash="abc", modelo="k-NN", features=["G1"], removidas=["G2"],
                           metricas={"f1": 0.9}, base_legal="art. 7", retencao="1 ano", proprietario="P", curador="C",
                           parecer="Aprovar com condições", condicoes="1. Revisão humana", finalidade="x"))
    for trecho in ("Aprovar com condições", "Revisão humana", "abc", "k-NN", "G2"):
        assert trecho in t


def test_checklist_cita_artigo_em_todo_item():
    assert all("art." in i["referencia"] for i in po.CHECKLIST)


def test_cabecalho_do_model_card_e_lista():
    t = po.model_card(dict(base="B", versao="v1", hash="abc", modelo="k-NN", features=["G1"], removidas=[], metricas={},
                           base_legal="", retencao="", proprietario="P", curador="C", parecer="", condicoes="", finalidade=""))
    assert "\n- **Modelo.** k-NN\n" in t
