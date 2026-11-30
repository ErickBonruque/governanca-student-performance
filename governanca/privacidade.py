# Atributos que o script student-merge.R da UCI usa para casar as bases de Matemática e Português
CHAVE_UCI = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason",
             "nursery", "internet"]


def k_anonimato(df, colunas):
    g = df.groupby(list(colunas), dropna=False).size()
    unicos = int((g == 1).sum())
    return {"k": int(g.min()), "grupos": len(g), "unicos": unicos, "pct_unicos": unicos / len(df),
            "abaixo_de_5": int(g[g < 5].sum())}
