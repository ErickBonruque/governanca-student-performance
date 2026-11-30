import io
import pandas as pd
from governanca import dados


def test_ler_csv_detecta_ponto_e_virgula():
    df = dados.ler_csv(io.BytesIO(b'a;b\n1;"2"\n'))
    assert list(df.columns) == ["a", "b"]
    assert df["b"].iloc[0] == 2


def test_ler_csv_detecta_virgula():
    df = dados.ler_csv(io.BytesIO(b"a,b\n1,2\n"))
    assert list(df.columns) == ["a", "b"]


def test_student_tem_o_formato_publicado_pela_uci():
    df = dados.carregar("Student Performance")
    assert df.shape == (395, 33)


def test_alvo_aprovado_inclui_nota_dez():
    df = pd.DataFrame({"G3": [0, 9, 10, 20]})
    assert dados.criar_alvo(df, dados.BASES["Student Performance"]).tolist() == [0, 0, 1, 1]


def test_hash_muda_quando_um_valor_muda():
    a = pd.DataFrame({"x": [1, 2]})
    b = pd.DataFrame({"x": [1, 3]})
    assert dados.hash_df(a) == dados.hash_df(a.copy())
    assert dados.hash_df(a) != dados.hash_df(b)
