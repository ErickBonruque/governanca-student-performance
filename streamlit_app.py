import io
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.metrics import roc_curve

from governanca import catalogo, dados, linhagem, modelos, monitoramento, politicas, privacidade, qualidade

st.set_page_config(page_title="Governança de Dados | Student Performance", page_icon="📗", layout="wide")

VERSAO = "v1.0"
PASTA = dados.RAIZ / "experimentos" / VERSAO
CORES = dict(zip([n for n in modelos.MODELOS if n != modelos.REFERENCIA],
                 ["#00855A", "#C98F00", "#2F6DB5", "#C22F48", "#7A4FA3"])) | {modelos.REFERENCIA: "#8A948F"}
NOMES = {"acuracia": "Acurácia", "precisao": "Precisão", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC",
         "recall_negativa": "Recall da classe 0", "f1_negativa": "F1 da classe 0", "f1_cv": "F1 (CV 5 folds)", "f1_cv_dp": "Desvio do F1 (CV)"}
ENVIAR = "Enviar CSV"


def br(v, casas=3):
    return f"{v:.{casas}f}".replace(".", ",")


def pct(v, casas=1):
    return br(100 * v, casas) + "%"


@st.cache_data(show_spinner="Carregando a base")
def carregar(nome):
    return dados.carregar(nome)


@st.cache_data(show_spinner="Lendo o CSV")
def ler_upload(conteudo):
    return dados.ler_csv(io.BytesIO(conteudo))


@st.cache_resource(show_spinner="Treinando os modelos")
def treinar(_X, _y, chave, nomes, teste, cv):
    return modelos.treinar(_X, _y, list(nomes), teste, cv)


pio.templates["br"] = go.layout.Template(layout=dict(separators=",.", font=dict(family="Nunito, sans-serif")))
pio.templates.default = "br"

st.markdown("""<style>
[data-testid="stSidebar"] [data-baseweb="tag"] * {color: #0E3B2D !important; fill: #0E3B2D !important;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {opacity: 1;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {color: #E3EFE9 !important;}
[data-testid="stTable"] td * {max-width: none !important;}
</style>""", unsafe_allow_html=True)

# Barra lateral
sb = st.sidebar
sb.title("Governança de dados")
nome_base = sb.selectbox("Base de dados", [*dados.BASES, ENVIAR], key="base",
                        on_change=lambda: st.session_state.pop("remover", None))

if nome_base == ENVIAR:
    arq = sb.file_uploader("Arquivo CSV", type="csv")
    if arq is None:
        st.title("Enviar CSV")
        st.info("Envie um CSV pela barra lateral. O alvo precisa ter duas classes.")
        st.stop()
    bruto = ler_upload(arq.getvalue())
    candidatas = [c for c in bruto.columns if bruto[c].nunique() == 2]
    if not candidatas:
        st.error("Nenhuma coluna do arquivo tem exatamente duas classes. Crie a coluna alvo e envie de novo.")
        st.stop()
    alvo = sb.selectbox("Coluna alvo", candidatas, index=len(candidatas) - 1)
    classes = sorted(bruto[alvo].dropna().unique(), key=str)
    positivo = sb.selectbox("Classe positiva", classes, index=1)
    base = dados.Base(arq.name, f"Arquivo enviado, {arq.name}", "a informar", "enviado nesta sessão", alvo,
                      f"{alvo} = {positivo}", lambda s: s == positivo, tuple(str(c) for c in classes), lambda: bruto)
else:
    base = dados.BASES[nome_base]
    try:
        bruto = carregar(nome_base)
    except Exception as e:
        st.error(f"Não foi possível baixar {nome_base}. Confira a conexão ou envie o CSV. Detalhe: {e}")
        st.stop()
bruto = bruto.dropna(subset=[base.alvo])
hash_dados = dados.hash_df(bruto)

minimo = min(100, len(bruto))
n = len(bruto)
if len(bruto) > minimo:
    padrao = len(bruto) if len(bruto) <= 5000 else 5000
    n = sb.slider("Tamanho da amostra", minimo, len(bruto), padrao, key="amostra")
df = bruto if n == len(bruto) else bruto.sample(n, random_state=dados.SEED)

politica = sb.toggle("Política: excluir sensíveis e identificadores", value=True, key="politica")

chave_dic = f"dic_{nome_base}_{hash_dados[:8]}"
if chave_dic not in st.session_state:
    st.session_state[chave_dic] = catalogo.montar_dicionario(bruto, nome_base)
dic = st.session_state[chave_dic]
bloqueadas = [c for c in catalogo.bloqueadas(dic, politica) if c != base.alvo]
livres = [c for c in df.columns if c != base.alvo and c not in bloqueadas]


def trocar_minimo():
    if st.session_state["minimo"]:
        st.session_state["remover_antes"] = st.session_state.get("remover", [])
        # Modelo da proposta, se estiver entre os selecionados
        if "Regressão Logística" in st.session_state["modelos"]:
            st.session_state["drift_mod"] = st.session_state["card_mod"] = "Regressão Logística"
    else:
        st.session_state["remover"] = st.session_state.pop("remover_antes", [])


minimo = nome_base == "Student Performance" and sb.toggle(
    "Usar só G1 e failures", key="minimo", on_change=trocar_minimo,
    help="Proposta ao comitê. Desligue para voltar às colunas que estavam antes.")
if minimo:
    # Recalculado a cada rodada, para a política não devolver colunas enquanto a chave estiver ligada
    st.session_state["remover"] = [c for c in livres if c not in modelos.MINIMO]
removidas = sb.multiselect("Remover colunas (minimização)", livres, key="remover", disabled=minimo)
if minimo:
    sb.caption("Desligue Usar só G1 e failures para editar a lista.")
features = [c for c in livres if c not in removidas]
st.session_state["features"] = features

opcoes = list(modelos.MODELOS)
escolhidos = sb.multiselect("Modelos", opcoes, opcoes[:5], key="modelos")
teste = sb.slider("Proporção de teste", 0.10, 0.50, 0.30, 0.05, key="teste")
usar_cv = sb.checkbox("Validação cruzada (5 folds)", True, key="cv")

# Topo
st.title(base.nome)
st.markdown(f"**Fonte.** {base.fonte}  \n**Licença.** {base.licenca} &nbsp; **Versão.** {base.versao}  \n"
            f"**Dados.** {len(df)} linhas, {df.shape[1]} colunas, sha256 `{hash_dados[:16]}`")

if not features or not escolhidos:
    st.warning("Deixe pelo menos uma coluna e um modelo selecionados.")
    st.stop()
y = dados.criar_alvo(df, base)
X = df[features]
chave = (nome_base, hash_dados, n, tuple(features), base.alvo, base.regra_alvo)
res = treinar(X, y, chave, tuple(escolhidos), teste, usar_cv)
tab_m = pd.DataFrame({k: r.metricas for k, r in res.items()}).T
criterio = "f1_cv" if usar_cv else "f1"
reais = tab_m.drop(index=modelos.REFERENCIA, errors="ignore")
melhor = (reais if len(reais) else tab_m)[criterio].idxmax()
tam = {"treino": len(next(iter(res.values())).X_treino), "teste": len(next(iter(res.values())).X_teste)}

a_cat, a_qua, a_mod, a_lin, a_mon, a_card = st.tabs([
    "Catálogo & Metadados", "Qualidade de Dados", "Comparação de Modelos", "Linhagem & Versionamento",
    "Monitoramento (drift)", "Model Card & Políticas"])

with a_cat:
    with st.expander("Como ler esta aba"):
        st.markdown(
            "1. **Proprietário e curador.** Quem decide o uso dos dados e quem cuida deles no dia a dia.\n"
            "2. **Ficha de proveniência.** De onde os dados vieram, para quê, sob qual licença e o que já foi filtrado antes.\n"
            "3. **Dicionário de dados.** Uma linha por coluna. A coluna sugestao é um palpite pelo nome. "
            "A coluna classificacao é a decisão revisada, e dá para trocar com dois cliques. "
            "O que estiver como Pessoal sensível ou Identificador é bloqueado no modelo quando a política está ligada.\n"
            "4. **Glossário.** O significado dos termos do negócio, como aprovado, G1 e failures.")
    c1, c2 = st.columns(2)
    proprietario = c1.text_input("Proprietário dos dados", "Direção pedagógica (papel simulado)", key="proprietario")
    curador = c2.text_input("Curador dos dados", "Erick Bonruque", key="curador")

    prov = catalogo.PROVENIENCIA.get(nome_base)
    st.subheader("Ficha de proveniência")
    if prov:
        st.table(pd.DataFrame(prov.items(), columns=["Pergunta", "Resposta"]).set_index("Pergunta"))
    else:
        st.info("Esta base ainda não tem ficha. Preencha origem, finalidade, licença e responsáveis antes de usar.")

    st.subheader("Dicionário de dados")
    mudou = int((dic["classificacao"] != dic["sugestao"]).sum())
    cont = dic["classificacao"].value_counts()
    cols = st.columns(len(catalogo.NIVEIS) + 1)
    for c, nivel in zip(cols, catalogo.NIVEIS):
        c.metric(nivel, int(cont.get(nivel, 0)))
    cols[-1].metric("Alteradas na revisão", mudou)
    st.caption("A coluna sugestao vem do nome da coluna. A classificação revisada define o que a política bloqueia.")
    editado = st.data_editor(
        dic, hide_index=True, key=f"ed_{chave_dic}", disabled=["coluna", "tipo", "sugestao", "alterada"], height=420,
        column_config={"classificacao": st.column_config.SelectboxColumn("classificacao", options=catalogo.NIVEIS, required=True)})
    editado["alterada"] = editado["classificacao"] != editado["sugestao"]
    if not editado.equals(dic):
        st.session_state[chave_dic] = editado
        st.rerun()
    st.download_button("Baixar dicionário (.csv)", editado.to_csv(index=False).encode("utf-8-sig"), "dicionario_dados.csv", "text/csv")

    if glossario := catalogo.GLOSSARIO.get(nome_base):
        st.subheader("Glossário de negócio")
        st.table(pd.DataFrame(glossario.items(), columns=["Termo", "Definição"]).set_index("Termo"))

with a_qua:
    with st.expander("Como ler esta aba"):
        st.markdown(
            "1. **Os cinco números do topo.** Completude (está preenchido?), unicidade (tem linha repetida?), "
            "validade (o valor respeita as regras?) e consistência (o mesmo valor é escrito sempre igual?). O índice é a média.\n"
            "2. **Regras de validade.** As de domínio conferem faixas, como nota de 0 a 20. As novas (N1 a N6) procuram combinações estranhas. "
            "A barra mostra quanto da base passa em cada regra.\n"
            "3. **Log de incidentes.** Cada problema achado, a decisão tomada e quem responde.")
    q = qualidade.indice(df, nome_base)
    cols = st.columns(5)
    cols[0].metric("Índice de qualidade", pct(q["indice"]))
    for c, d in zip(cols[1:], ["completude", "unicidade", "validade", "consistencia"]):
        c.metric(d.capitalize().replace("Consistencia", "Consistência"), "sem regras" if q[d] is None else pct(q[d]))
    st.caption("O índice é a média simples das dimensões medidas.")
    regras = qualidade.avaliar_regras(df, nome_base)
    if len(regras):
        novas = regras[regras["tipo"] == "nova"]
        if len(novas):
            pior = novas.sort_values("conformidade").iloc[0]
            st.warning(f"O índice alto não conta a história toda. As regras de domínio passam, mas a regra {pior['id']} "
                       f"({pior['regra'].lower()}) falha em {pior['violacoes']} linhas.")
        st.subheader("Regras de validade")
        st.dataframe(regras, hide_index=True, column_config={
            "conformidade": st.column_config.ProgressColumn("conformidade", min_value=0, max_value=1, format="percent")})
    else:
        st.info("Sem regras para esta base. Acrescente em governanca/qualidade.py, no dicionário REGRAS.")
    v = qualidade.variantes(df)
    st.subheader("Consistência")
    st.write("Nenhuma grafia duplicada encontrada." if not v else v)
    st.subheader("Qualidade por coluna")
    st.dataframe(qualidade.por_coluna(df, nome_base).sort_values("qualidade"), hide_index=True, height=300, column_config={
        "qualidade": st.column_config.ProgressColumn("qualidade", min_value=0, max_value=1, format="percent")})
    if nome_base == "Student Performance":
        st.subheader("Log de incidentes de qualidade")
        st.dataframe(politicas.INCIDENTES, hide_index=True, column_config={
            "decisao": st.column_config.TextColumn("decisao", width="large"),
            "problema": st.column_config.TextColumn("problema", width="large")})
        st.download_button("Baixar log de incidentes (.csv)", politicas.INCIDENTES.to_csv(index=False).encode("utf-8-sig"),
                           "log_incidentes.csv", "text/csv")

with a_mod:
    if len([m for m in escolhidos if m != modelos.REFERENCIA]) < 4:
        st.warning("O laboratório pede pelo menos quatro modelos.")
    pos, neg = base.rotulos[1], base.rotulos[0]
    maioria = max(y.mean(), 1 - y.mean())
    st.markdown(f"Alvo **{base.regra_alvo}**. Classe 1 é **{pos}** e classe 0 é **{neg}**. "
                f"Chutar sempre a classe mais comum já acerta **{pct(maioria)}**, por isso a acurácia sozinha engana.")
    with st.expander("Como ler esta aba"):
        st.markdown(
            f"1. **Qual modelo escolher.** Cada barra é o F1 médio em 5 rodadas feitas só com os dados de treino. "
            f"O tracinho preto mostra quanto ele variou entre as rodadas. Barras com tracinhos que se cruzam estão, na prática, empatadas.\n"
            f"2. **O que o escolhido faz com os alunos do teste.** Os mesmos números em pessoas. "
            f"Quantos {neg}s ele encontrou, quantos passaram batido e quantos alarmes falsos deu.\n"
            f"3. **Tabela completa.** Todas as métricas pedidas no enunciado, para conferir.\n"
            f"4. **Minimização × utilidade.** O mesmo modelo com cada vez menos colunas. Se o F1 não cai, as colunas tiradas não fazem falta.")

    reais = [m for m in res if m != modelos.REFERENCIA]
    st.subheader("1. Qual modelo escolher")
    if usar_cv and reais:
        esc = tab_m.loc[reais, ["f1_cv", "f1_cv_dp"]].sort_values("f1_cv").reset_index(names="Modelo")
        fig = go.Figure(go.Bar(
            x=esc["f1_cv"], y=esc["Modelo"] + "  " + esc["f1_cv"].map(br), orientation="h", marker_color=["#00855A" if m == melhor else "#B9C7C0" for m in esc["Modelo"]],
            error_x=dict(type="data", array=esc["f1_cv_dp"], color="#24302B", thickness=1.5, width=6),
            hovertemplate="%{y}<br>F1 médio %{x:.3f}<extra></extra>"))
        p1 = res[reais[0]].y_treino.mean()
        ref = 2 * p1 / (1 + p1)  # F1 de chutar a classe 1 para todos
        fig.add_vline(x=ref, line_dash="dot", line_color="#C22F48",
                      annotation_text=f"chutar {pos} para todos ({br(ref)})", annotation_position="top")
        lo = max(0, min(esc["f1_cv"].min() - esc["f1_cv_dp"].max(), ref) - 0.03)
        fig.update_layout(xaxis=dict(range=[lo, 1], title="F1 na validação cruzada"), yaxis=dict(title=None, tickfont=dict(size=15)),
                          height=110 + 48 * len(esc), margin=dict(t=40, b=40, l=10, r=10), showlegend=False)
        st.plotly_chart(fig, key="escolha")
        st.caption(f"Em verde, o escolhido: **{melhor}**. A escolha usa só o treino. O teste fica guardado para a conta final.")
    else:
        st.caption(f"Sem validação cruzada, a escolha usa o teste e fica otimista. Escolhido: **{melhor}**.")

    st.subheader(f"2. O que o modelo escolhido faz com os {tam['teste']} alunos do teste")
    r = res[melhor]
    pred = r.pipeline.predict(r.X_teste)
    yt = r.y_teste.to_numpy()
    achados, perdidos = int(((yt == 0) & (pred == 0)).sum()), int(((yt == 0) & (pred == 1)).sum())
    falsos, liberados = int(((yt == 1) & (pred == 0)).sum()), int(((yt == 1) & (pred == 1)).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{neg.capitalize()}s encontrados", f"{achados} de {achados + perdidos}",
              help=f"Recall da classe {neg}. É o número que mais importa para oferecer apoio.")
    c2.metric("Passaram batido", perdidos, help=f"Eram {neg}s e o modelo disse {pos}.")
    c3.metric("Alarmes falsos", falsos, help=f"Eram {pos}s e o modelo marcou como risco.")
    c4.metric(f"{pos.capitalize()}s liberados", f"{liberados} de {liberados + falsos}")
    if nome_base == "Student Performance" and "G1" in df.columns:
        g1 = df.loc[r.X_teste.index, "G1"].to_numpy()
        ra, rf = int(((yt == 0) & (g1 < 10)).sum()), int(((yt == 1) & (g1 < 10)).sum())
        comp = pd.DataFrame({"Reprovados encontrados": [achados, ra], "Alarmes falsos": [falsos, rf]},
                            index=[melhor, "Regra sem modelo (G1 < 10)"])
        st.markdown("**Comparação com a regra mais simples possível**, marcar quem tirou menos de 10 no 1º período.")
        st.table(comp)
        st.caption("Se a regra acha tantos reprovados quanto o modelo, o modelo precisa provar que vale a pena. "
                   "Por isso a comparação é condição do piloto.")
        if "G2" in features:
            st.warning("Este modelo usa G2, a nota do 2º período, que ainda não existe no fim do 1º. "
                       "Por isso ele parece melhor que a regra. Ligue Usar só G1 e failures na barra lateral para a comparação justa.")

    st.subheader("3. Tabela completa")
    tabela = tab_m.copy()
    if nome_base == "Student Performance":
        tabela.loc["Regra sem modelo (G1 ≥ 10)"] = modelos.regra_g1(df.loc[r.X_teste.index], r.y_teste)
    tabela = tabela.rename(columns=NOMES)
    st.dataframe(tabela.map(lambda v: "não se aplica" if pd.isna(v) else br(v)))
    if len(reais) > 1 and tab_m.loc[reais, "f1"].round(6).nunique() == 1:
        st.info("Todos os modelos tiveram o mesmo F1 no teste porque fizeram as mesmas previsões. "
                "Com poucas colunas isso é comum. A escolha fica pela validação cruzada, no gráfico 1.")
    with st.expander("O que é cada métrica"):
        st.markdown(
            f"- **Acurácia.** Proporção de acertos. Engana quando uma classe é bem maior que a outra.\n"
            f"- **Precisão, Recall e F1.** Calculados para a classe {pos}. Precisão é quanto do que o modelo chamou de {pos} estava certo. "
            f"Recall é quantos {pos}s ele reconheceu. F1 junta os dois num número só.\n"
            f"- **Recall da classe 0.** Dos {neg}s de verdade, quantos o modelo encontrou. É o que interessa para oferecer apoio.\n"
            f"- **ROC-AUC.** Chance de o modelo dar nota de risco maior a um {neg} do que a um {pos}. 0,5 é sorte e 1 é perfeito.\n"
            f"- **F1 (CV 5 folds) e Desvio.** O F1 médio nas 5 rodadas do treino e quanto ele variou. É o que decide o escolhido.")
    with st.expander("Curvas ROC"):
        st.caption("Quanto mais a curva encosta no canto de cima à esquerda, melhor o modelo separa as duas classes. "
                   "A linha pontilhada é o acaso. Curvas que se sobrepõem indicam modelos parecidos.")
        roc = go.Figure()
        for nome, rr in res.items():
            fpr, tpr, _ = roc_curve(rr.y_teste, rr.proba)
            roc.add_scatter(x=fpr, y=tpr, name=f"{nome} ({br(rr.metricas['roc_auc'])})", mode="lines",
                            line=dict(width=3 if nome == melhor else 1.5, color=CORES[nome]))
        roc.add_scatter(x=[0, 1], y=[0, 1], name="Acaso", mode="lines", line=dict(dash="dot", color="#8A948F", width=1))
        roc.update_layout(xaxis_title="Alarmes falsos (proporção)", yaxis_title="Acertos (proporção)",
                          legend=dict(orientation="h", y=-0.25), height=480)
        st.plotly_chart(roc, key="roc")

    st.subheader("Features usadas e removidas")
    k = privacidade.k_anonimato(df, features)
    c1, c2, c3 = st.columns(3)
    c1.metric("Colunas usadas", len(features))
    c2.metric("Registros únicos nessas colunas", pct(k["pct_unicos"]),
              help="Alunos que ficam sozinhos na combinação dessas colunas, ou seja, que daria para reconhecer.")
    c3.metric("k-anonimato", k["k"], help="Tamanho do menor grupo de alunos iguais nessas colunas. 1 quer dizer que há aluno único.")
    st.markdown(f"**Usadas.** {', '.join(features)}  \n**Bloqueadas pela política.** {', '.join(bloqueadas) or 'nenhuma'}  \n"
                f"**Removidas manualmente.** {', '.join(removidas) or 'nenhuma'}")

    if nome_base == "Student Performance":
        st.subheader("4. Minimização × utilidade")
        st.caption("Regressão Logística, mesma divisão. Cada linha usa menos colunas que a anterior. "
                   "O cenário C tira G2 e absences, que não existem ou não são confiáveis na hora da decisão. "
                   "Compare o F1 (CV) com a coluna Alunos únicos. Menos colunas quase não muda o F1 e derruba o risco.")
        linhas = []
        sensiveis = [c for c in catalogo.bloqueadas(dic, True) if c != base.alvo]
        for nome, cols_c in modelos.cenarios(df, sensiveis).items():
            m = treinar(df[cols_c], y, (nome_base, hash_dados, n, tuple(cols_c)), ("Regressão Logística",), teste, True)["Regressão Logística"].metricas
            linhas.append((nome, len(cols_c), m["f1_cv"], m["f1"], m["recall_negativa"], m["roc_auc"],
                           privacidade.k_anonimato(df, cols_c)["pct_unicos"]))
        cen = pd.DataFrame(linhas, columns=["Cenário", "Colunas", "F1 (CV)", "F1 teste", "Recall reprovados", "ROC-AUC", "Alunos únicos"]).set_index("Cenário")
        st.dataframe(cen.style.format({"F1 (CV)": br, "F1 teste": br, "Recall reprovados": br, "ROC-AUC": br, "Alunos únicos": pct}))

with a_lin:
    st.markdown("**Linhagem** é o caminho que os dados fazem do arquivo original até o modelo, passo a passo. "
                "**Versionamento** é guardar o suficiente para refazer exatamente o mesmo resultado depois.")
    with st.expander("Como ler esta aba"):
        st.markdown(
            "1. **O caminho dos dados.** O desenho mostra quantas linhas e colunas sobram depois de cada etapa. "
            "Mexa na barra lateral (política, remoção de colunas) e veja o desenho mudar.\n"
            "2. **Impressão digital.** O sha256 é um código calculado a partir dos dados. Se um único valor mudar, o código muda inteiro. "
            "É assim que se prova qual versão dos dados gerou um resultado.\n"
            "3. **Registro de experimentos.** Cada linha é um modelo treinado numa configuração. "
            "O botão grava a rodada atual. Se a configuração já existe, nada é duplicado.")
    origem = dados.RAIZ / "dados" / "student-mat.csv"
    h = dados.hash_arquivo(origem) if nome_base == "Student Performance" else hash_dados
    et = linhagem.etapas(base, df, bloqueadas, removidas, features, tam["treino"], tam["teste"], h)

    st.subheader("1. O caminho dos dados")
    _, c0 = df.shape
    passos = [("Arquivo original", f"{n} linhas, {c0} colunas"),
              ("Alvo separado", f"{base.regra_alvo}, sobram {c0 - 1}"),
              ("Política", f"tira {len(bloqueadas)}, sobram {c0 - 1 - len(bloqueadas)}"),
              ("Minimização", f"tira {len(removidas)}, sobram {len(features)}"),
              ("Divisão", f"{tam['treino']} treino, {tam['teste']} teste"),
              (f"{len(escolhidos)} modelos", "pipeline ajustado só no treino")]
    nos = [f'n{i} [label=<<b>{a}</b><br/><font point-size="12">{b}</font>>{", fillcolor=\"#14523F\", fontcolor=white" if i == len(passos) - 1 else ""}];'
           for i, (a, b) in enumerate(passos)]
    st.graphviz_chart(
        "digraph { rankdir=LR; bgcolor=transparent; nodesep=0.2; ranksep=0.25; "
        'node [shape=box, style="rounded,filled", fillcolor="#EEF3F0", color="#C9D6CF", fontname="Nunito", fontsize=15, margin="0.15,0.08"]; '
        'edge [color="#5B6A63", arrowsize=0.7]; ' + " ".join(nos) + " " + " -> ".join(f"n{i}" for i in range(len(passos))) + "; }")
    st.dataframe(et, hide_index=True, column_config={
        "transformação": st.column_config.TextColumn("o que acontece", width="large"),
        "controle": st.column_config.TextColumn("por que importa")})

    st.subheader("2. Versão dos dados e do ambiente")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Impressão digital dos dados", hash_dados[:10], help="sha256 da tabela usada, depois da leitura e da amostra.")
    c2.metric("Seed", dados.SEED, help="Número que fixa os sorteios. Com a mesma seed, a divisão treino e teste se repete.")
    c3.metric("Teste", pct(teste, 0))
    c4.metric("Amostra", n)
    amb = linhagem.ambiente()
    st.caption(f"Python {amb['python']}, scikit-learn {amb['scikit-learn']}, pandas {amb['pandas']}. "
               f"O sha256 do arquivo original é `{h[:16]}`. Com esses dados, a mesma seed e as mesmas versões, o resultado se repete.")
    with st.expander("Ver tudo em JSON"):
        st.json({"sha256_dados": hash_dados, "sha256_arquivo": h, "seed": dados.SEED, "teste": teste, "amostra": n, **amb})

    st.subheader("3. Registro de experimentos")
    exps = [dict(base=base.nome, hash_dados=dados.hash_df(df), amostra=n, modelo=k, features=features, removidas=bloqueadas + removidas,
                 politica=politica, parametros=rr.pipeline.named_steps["modelo"].get_params(), seed=dados.SEED,
                 teste=teste, metricas=rr.metricas) for k, rr in res.items()]
    if nome_base == ENVIAR:
        st.info("Rodadas de CSV enviado não são gravadas no registro. Ele é compartilhado e outros visitantes "
                "veriam o nome do arquivo e as colunas. Baixe a rodada para guardar.")
        st.download_button("Baixar esta rodada (.json)", json.dumps(exps, ensure_ascii=False, indent=1, default=str),
                           "rodada.json")
    elif st.button("Registrar esta rodada", type="primary"):
        antes = len(linhagem.ler(PASTA))
        gravou = len(linhagem.registrar(exps, PASTA)) > antes
        linhagem.exportar(PASTA)
        if gravou:
            st.success(f"Rodada registrada em experimentos/{VERSAO}.")
        else:
            st.info("Essa configuração já estava registrada. Nada foi duplicado.")
    regs = linhagem.ler(PASTA)
    if regs:
        t = linhagem.tabela(regs)
        st.write(f"{len(regs)} experimentos em `experimentos/{VERSAO}`. O id sai dos dados, das colunas, dos parâmetros, "
                 "da seed e do tamanho do teste. Mesma configuração gera o mesmo id, por isso não duplica.")
        vis = t[["id", "criado_em", "modelo", "n_features", "f1_cv", "f1", "recall_negativa", "roc_auc", "hash_dados", "seed"]].copy()
        vis["criado_em"] = vis["criado_em"].str[:16].str.replace("T", " ")
        vis["hash_dados"] = vis["hash_dados"].str[:10]
        num = st.column_config.NumberColumn
        st.dataframe(vis, hide_index=True, column_config={
            "criado_em": "quando (UTC)", "n_features": "colunas", "f1_cv": num("F1 (CV)", format="%.3f"),
            "f1": num("F1 teste", format="%.3f"), "recall_negativa": num("recall reprovados", format="%.3f"),
            "roc_auc": num("ROC-AUC", format="%.3f"), "hash_dados": "dados (sha256)"})
        c1, c2 = st.columns(2)
        c1.download_button("Baixar registro (.csv)", t.to_csv(index=False).encode("utf-8-sig"), "registro_experimentos.csv")
        arq_json = PASTA / linhagem.ARQUIVO
        c2.download_button("Baixar registro (.json)", arq_json.read_bytes(), linhagem.ARQUIVO)
    elif nome_base != ENVIAR:
        st.info("Nenhum experimento registrado ainda. Use o botão acima.")

with a_mon:
    st.write("Desloque uma variável para simular uma turma nova e veja o PSI e o desempenho.")
    with st.expander("Como ler esta aba"):
        st.markdown(
            "1. **Deslocamento.** Soma desvios-padrão à variável escolhida nos alunos do teste, como se chegasse uma turma diferente.\n"
            "2. **PSI.** Mede o quanto a distribuição mudou em relação ao treino. Abaixo de 0,10 está estável, "
            "de 0,10 a 0,25 pede atenção e acima de 0,25 é mudança significativa.\n"
            "3. **F1 e recall em produção.** Como o modelo se sai na turma deslocada. A setinha mostra a diferença para a turma original. "
            "Repare que o F1 pode quase não mudar enquanto o recall dos reprovados despenca.\n"
            "4. **Política de monitoramento.** O que acontece em cada faixa de PSI e quem é avisado.")
    c1, c2, c3 = st.columns(3)
    mod_d = c1.selectbox("Modelo", escolhidos, index=escolhidos.index(melhor), key="drift_mod")
    var = c2.selectbox("Variável", features, index=features.index("G1") if "G1" in features else 0, key="drift_var")
    inten = c3.slider("Deslocamento (desvios-padrão)", -2.0, 2.0, 0.0, 0.25, key="drift_int")
    r = res[mod_d]
    prod = r.X_teste.copy()
    prod[var] = monitoramento.deslocar(prod[var], inten)
    psis = pd.DataFrame({"feature": features,
                         "PSI sem deslocar": [monitoramento.psi(r.X_treino[c], r.X_teste[c]) for c in features],
                         "PSI em produção": [monitoramento.psi(r.X_treino[c], prod[c]) for c in features]})
    psis["situação"] = psis["PSI em produção"].map(monitoramento.situacao)
    m_d = modelos.avaliar(r.y_teste, r.pipeline.predict(prod), r.pipeline.predict_proba(prod)[:, 1])
    atual = psis.set_index("feature").loc[var]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"PSI de {var}", br(atual["PSI em produção"]))
    for col, rotulo, m in ((c2, "F1 em produção", "f1"), (c3, f"Recall de {base.rotulos[0]}", "recall_negativa")):
        dif = round(m_d[m] - r.metricas[m], 3)
        col.metric(rotulo, br(m_d[m]), br(dif) if dif else None)
    msg = f"{var} com PSI {br(atual['PSI em produção'])}, {atual['situação']}."
    {"estável": st.success, "atenção": st.warning}.get(atual["situação"], st.error)(msg)
    if r.metricas["recall_negativa"] - m_d["recall_negativa"] > 0.2 and r.metricas["f1"] - m_d["f1"] < 0.1:
        st.warning("O F1 quase não mudou, mas o modelo deixou de encontrar a classe que interessa. Monitore o recall junto com o PSI.")
    ordem = psis.sort_values("PSI em produção").tail(15)
    cor_s = {"estável": "#00855A", "atenção": "#C98F00", "mudança significativa": "#C22F48"}
    fig = px.bar(ordem, x="PSI em produção", y="feature", color="situação", orientation="h", color_discrete_map=cor_s,
                 text=ordem["PSI em produção"].map(br), category_orders={"feature": ordem["feature"].tolist()[::-1]})
    for x in (monitoramento.LIMIAR_ATENCAO, monitoramento.LIMIAR_MUDANCA):
        fig.add_vline(x=x, line_dash="dot", line_color="#24302B")
    fig.update_traces(textposition="outside", textfont_size=13, cliponaxis=False)
    fig.update_layout(xaxis_range=[0, max(0.3, ordem["PSI em produção"].max() * 1.08)], yaxis_title=None, legend=dict(orientation="h", y=-0.2, title=None), title="PSI por feature (linhas em 0,10 e 0,25)")
    st.plotly_chart(fig, key="psi")
    with st.expander("Tabela de PSI"):
        st.dataframe(psis, hide_index=True)
    st.caption(f"Com {tam['treino']} linhas de treino e {tam['teste']} de produção, duas amostras da mesma população já dão PSI médio de "
               f"{br(monitoramento.psi_ruido(tam['treino'], tam['teste'], 10))} com 10 faixas e "
               f"{br(monitoramento.psi_ruido(tam['treino'], tam['teste'], 5))} com 5. Por isso o app usa 5 faixas.")
    st.subheader("Política de monitoramento")
    st.write(politicas.FREQUENCIA)
    st.dataframe(politicas.MONITORAMENTO, hide_index=True)

with a_card:
    with st.expander("Como ler esta aba"):
        st.markdown(
            "1. **Finalidade, base legal, retenção e condições.** O texto que vai para o Model Card. Dá para editar aqui.\n"
            "2. **Parecer do comitê.** Aprovar, aprovar com condições ou reprovar. Vai para o card.\n"
            "3. **Matriz de acesso.** Quem pode ler, escrever e excluir cada nível de classificação.\n"
            "4. **Checklist.** Os itens da LGPD que já têm evidência. Os pendentes explicam por que o pedido é com condições.\n"
            "5. **Model Card.** A ficha do modelo, montada com tudo acima, pronta para baixar.")
    c1, c2 = st.columns(2)
    e_student = nome_base == "Student Performance"
    finalidade = c1.text_area("Finalidade", politicas.FINALIDADE if e_student else "", height=130)
    base_legal = c2.text_area("Base legal", politicas.BASE_LEGAL if e_student else "", height=130)
    retencao = c1.text_area("Retenção", politicas.RETENCAO if e_student else "", height=130)
    condicoes = c2.text_area("Condições", politicas.CONDICOES if e_student else "", height=130)
    parecer = st.radio("Parecer do comitê", ["Aprovar", "Aprovar com condições", "Reprovar"], index=1, horizontal=True, key="parecer")
    mod_card = st.selectbox("Modelo do card", escolhidos, index=escolhidos.index(melhor), key="card_mod")
    st.subheader("Matriz de acesso")
    st.dataframe(politicas.MATRIZ_ACESSO, hide_index=True)
    if e_student:
        st.subheader("Checklist de governança (LGPD)")
        feitos = 0
        for i, it in enumerate(politicas.CHECKLIST):
            feitos += st.checkbox(f"{it['item']} ({it['referencia']}). {it['evidencia']}", it["ok"], key=f"chk{i}")
        st.progress(feitos / len(politicas.CHECKLIST), f"{feitos} de {len(politicas.CHECKLIST)} itens atendidos")
    card = politicas.model_card(dict(
        base=base.nome, versao=base.versao, hash=hash_dados, modelo=mod_card, features=features, removidas=bloqueadas + removidas,
        metricas={NOMES[k]: v for k, v in res[mod_card].metricas.items()}, base_legal=base_legal, retencao=retencao,
        proprietario=proprietario, curador=curador, parecer=parecer, condicoes=condicoes, finalidade=finalidade))
    st.session_state["model_card"] = card
    st.subheader("Model Card")
    with st.container(border=True):
        st.markdown(card)
    st.download_button("Baixar Model Card (.md)", card.encode(), "MODEL_CARD.md")
