import pytest
from streamlit.testing.v1 import AppTest

ABAS = ["Catálogo & Metadados", "Qualidade de Dados", "Comparação de Modelos", "Linhagem & Versionamento",
        "Monitoramento (drift)", "Model Card & Políticas"]


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file("../streamlit_app.py", default_timeout=180).run()


def test_abre_sem_erro_com_a_base_do_erick(app):
    assert not app.exception
    assert app.sidebar.selectbox(key="base").value == "Student Performance"


def test_tem_as_seis_abas(app):
    assert [t.label for t in app.tabs] == ABAS


def test_topo_mostra_fonte_licenca_e_versao(app):
    texto = " ".join(m.value for m in app.markdown)
    for t in ("CC BY 4.0", "student-mat.csv", "sha256"):
        assert t in texto


def test_politica_desligada_devolve_as_colunas_sensiveis():
    a = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    assert "health" not in a.session_state["features"]
    a.sidebar.toggle(key="politica").set_value(False).run()
    assert not a.exception
    assert "health" in a.session_state["features"]


def test_remocao_manual_tira_a_coluna():
    a = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    a.sidebar.multiselect(key="remover").set_value(["G2", "absences"]).run()
    assert not a.exception
    assert not {"G2", "absences"} & set(a.session_state["features"])


def test_g3_nunca_e_feature(app):
    assert "G3" not in app.session_state["features"]


def test_drift_forte_dispara_alerta():
    a = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    a.selectbox(key="drift_var").set_value("G1").run()
    a.slider(key="drift_int").set_value(1.0).run()
    assert not a.exception
    assert any("mudança significativa" in e.value for e in a.error)


def test_enviar_csv_sem_arquivo_orienta_o_usuario():
    a = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    a.sidebar.selectbox(key="base").set_value("Enviar CSV").run()
    assert not a.exception
    assert any("CSV" in i.value for i in a.info)


def test_parecer_aparece_no_model_card():
    a = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    a.radio(key="parecer").set_value("Reprovar").run()
    assert "**Reprovar**" in a.session_state["model_card"]


def test_religar_a_politica_com_sensivel_na_remocao_manual():
    a = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    a.sidebar.toggle(key="politica").set_value(False).run()
    a.sidebar.multiselect(key="remover").set_value(["health", "G2"]).run()
    a.sidebar.toggle(key="politica").set_value(True).run()
    assert not a.exception
    assert not {"health", "G2"} & set(a.session_state["features"])


def test_trocar_de_base_limpa_a_remocao_manual():
    a = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    a.sidebar.multiselect(key="remover").set_value(["G2"]).run()
    a.sidebar.selectbox(key="base").set_value("Enviar CSV").run()
    a.sidebar.selectbox(key="base").set_value("Student Performance").run()
    assert not a.exception


def test_desselecionar_o_modelo_do_drift_nao_quebra():
    a = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    a.selectbox(key="drift_mod").set_value("k-NN").run()
    a.sidebar.multiselect(key="modelos").set_value(["Regressão Logística", "Random Forest"]).run()
    assert not a.exception


def test_remover_a_variavel_do_drift_nao_quebra():
    a = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    a.selectbox(key="drift_var").set_value("G1").run()
    a.sidebar.multiselect(key="remover").set_value(["G1"]).run()
    assert not a.exception


def test_botao_minimo_troca_o_modelo_do_card_para_o_melhor():
    a = AppTest.from_file("../streamlit_app.py", default_timeout=180).run()
    a.sidebar.button[0].click().run()
    assert a.session_state["features"] == ["failures", "G1"]
    assert a.selectbox(key="card_mod").value == "Regressão Logística"
    assert a.selectbox(key="drift_mod").value == "Regressão Logística"
