import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sklearn

ARQUIVO = "registro_experimentos.json"


def ambiente():
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__}


def identificador(exp):
    chave = {k: exp[k] for k in ("base", "hash_dados", "modelo", "features", "parametros", "seed", "teste")}
    chave["features"] = sorted(chave["features"])
    return hashlib.sha256(json.dumps(chave, sort_keys=True, default=str).encode()).hexdigest()[:12]


def ler(pasta):
    arq = Path(pasta) / ARQUIVO
    return json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else []


def registrar(experimentos, pasta):
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    tudo = {e["id"]: e for e in ler(pasta)}
    for e in experimentos:
        i = identificador(e)
        # Mesma configuração mantém o registro original
        tudo.setdefault(i, {"id": i, "criado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            **e, "ambiente": ambiente()})
    (pasta / ARQUIVO).write_text(json.dumps(list(tudo.values()), ensure_ascii=False, indent=1, default=str),
                                 encoding="utf-8")
    return list(tudo.values())


def tabela(registros):
    linhas = []
    for r in registros:
        linha = {k: v for k, v in r.items() if k not in ("metricas", "parametros", "ambiente", "features", "removidas")}
        linha |= {"n_features": len(r["features"]), "features": ", ".join(r["features"]),
                  "removidas": ", ".join(r["removidas"]), "parametros": json.dumps(r["parametros"], sort_keys=True)}
        linhas.append(linha | r["metricas"] | r.get("ambiente", {}))
    return pd.DataFrame(linhas)


def exportar(pasta):
    t = tabela(ler(pasta))
    t.to_csv(Path(pasta) / "registro_experimentos.csv", index=False)
    t.to_parquet(Path(pasta) / "registro_experimentos.parquet", index=False)
    return t


def etapas(base, df, bloqueadas, removidas, features, n_treino, n_teste, hash_bruto):
    """Caminho dos dados, uma linha por transformação."""
    n, c = df.shape
    return pd.DataFrame([
        ("1. Fonte", base.fonte, n, c, f"sha256 {hash_bruto[:12]}"),
        ("2. Leitura", "separador detectado, notas entre aspas lidas como inteiro", n, c, "sem perda de linhas"),
        ("3. Alvo", f"{base.alvo} vira 0/1 pela regra {base.regra_alvo} e sai das features", n, c - 1, "evita vazamento"),
        ("4. Política", f"bloqueadas {', '.join(bloqueadas) or 'nenhuma'}", n, c - 1 - len(bloqueadas), "LGPD art. 6, III"),
        ("5. Minimização manual", f"removidas {', '.join(removidas) or 'nenhuma'}", n, len(features), "LGPD art. 6, III"),
        ("6. Divisão", f"treino {n_treino} e teste {n_teste}, estratificada, seed 42", n, len(features), "seed registrada"),
        ("7. Pipeline", "mediana ou moda, padronização e one-hot ajustados só no treino", n_treino, len(features), "sem vazamento"),
    ], columns=["etapa", "transformação", "linhas", "colunas", "controle"])
