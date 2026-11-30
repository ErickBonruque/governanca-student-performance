import json
import pandas as pd
from governanca import linhagem as l


def exp(f1=0.9):
    return dict(base="Student Performance", hash_dados="abc", modelo="k-NN", features=["G1"], removidas=["G2"],
                parametros={"k": 15}, seed=42, teste=0.3, metricas={"f1": f1})


def test_registro_acrescenta_sem_apagar(tmp_path):
    l.registrar([exp()], tmp_path)
    l.registrar([exp(0.8) | {"parametros": {"k": 5}}], tmp_path)
    dados = json.loads((tmp_path / "registro_experimentos.json").read_text())
    assert [e["metricas"]["f1"] for e in dados] == [0.9, 0.8]


def test_mesma_configuracao_gera_o_mesmo_id_e_nao_duplica(tmp_path):
    l.registrar([exp()], tmp_path)
    l.registrar([exp()], tmp_path)
    assert len(l.ler(tmp_path)) == 1


def test_id_muda_com_o_hash_dos_dados():
    a, b = exp(), exp()
    b["hash_dados"] = "outro"
    assert l.identificador(a) != l.identificador(b)


def test_exporta_csv_e_parquet_iguais(tmp_path):
    l.registrar([exp()], tmp_path)
    l.exportar(tmp_path)
    c = pd.read_csv(tmp_path / "registro_experimentos.csv")
    p = pd.read_parquet(tmp_path / "registro_experimentos.parquet")
    assert len(c) == len(p) == 1
    assert c["f1"].iloc[0] == p["f1"].iloc[0] == 0.9


def test_registro_guarda_versoes_das_bibliotecas(tmp_path):
    l.registrar([exp()], tmp_path)
    assert "scikit-learn" in l.ler(tmp_path)[0]["ambiente"]


def test_ordem_das_colunas_nao_muda_o_id():
    a, b = exp() | {"features": ["G1", "failures"]}, exp() | {"features": ["failures", "G1"]}
    assert l.identificador(a) == l.identificador(b)
