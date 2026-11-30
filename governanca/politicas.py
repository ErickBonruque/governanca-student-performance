import pandas as pd

_T = [
    ("Público", "Qualquer pessoa", "sim", "não", "não"),
    ("Interno", "Equipe da escola", "sim", "curador", "proprietário"),
    ("Pessoal", "Orientação pedagógica", "só alunos que acompanha", "não", "não"),
    ("Pessoal", "Curador", "sim", "sim, com registro", "não"),
    ("Pessoal", "Cientista de dados", "pseudonimizado", "não", "não"),
    ("Pessoal", "Proprietário", "sim", "não", "sim, ao fim da retenção"),
    ("Pessoal sensível", "Cientista de dados", "não", "não", "não"),
    ("Pessoal sensível", "Curador", "com aval do encarregado", "não", "não"),
    ("Pessoal sensível", "Encarregado", "sim, para auditoria", "não", "sim"),
    ("Identificador", "Secretaria escolar", "sim", "sim", "não"),
    ("Identificador", "Cientista de dados", "não", "não", "não"),
    ("Identificador", "Encarregado", "sim, para atender titular", "não", "sim"),
]
MATRIZ_ACESSO = pd.DataFrame(_T, columns=["classificacao", "papel", "ler", "escrever", "excluir"])

_I = [
    ("INC-01", "Validade", "alta", "38 alunos com G3 igual a 0, G1 maior que 0 e zero faltas", "regras N1 e N4, 38 linhas",
     "Manter como reprovado, pois vale o critério oficial. Métricas recalculadas sem eles para conferir.", "Curador"),
    ("INC-02", "Validade", "média", "13 alunos com G2 igual a 0 e G1 maior que 0", "regra N2, 13 linhas",
     "Manter as linhas. G2 não entra no modelo proposto.", "Curador"),
    ("INC-03", "Metadados", "média", "failures usa o código 3, que a documentação não prevê", "regra N3, 16 linhas",
     "Ler 3 como três ou mais e corrigir o dicionário.", "Curador"),
    ("INC-04", "Vazamento", "alta", "G2 só existe depois da decisão e absences não informa o período da contagem", "dicionário da UCI",
     "Fora das features da proposta.", "Cientista de dados"),
    ("INC-05", "Privacidade", "alta", "387 de 395 alunos são únicos em 13 atributos e casam com a base de Português", "teste de k-anonimato",
     "O app não exibe linhas individuais e o modelo usa 2 colunas.", "Encarregado"),
    ("INC-06", "Formato", "baixa", "Separador ponto e vírgula e G1 e G2 entre aspas", "leitura do CSV",
     "Leitor detecta o separador e converte as notas para inteiro.", "Curador"),
    ("INC-07", "Validade", "baixa", "Faltas acima de 40 em 3 alunos, dentro do domínio documentado", "distribuição de absences",
     "Manter. A coluna não entra no modelo.", "Curador"),
]
INCIDENTES = pd.DataFrame(_I, columns=["id", "dimensao", "gravidade", "problema", "evidencia", "decisao", "responsavel"])

MONITORAMENTO = pd.DataFrame([
    ("PSI abaixo de 0,10", "Estável", "Segue em uso", "Curador registra"),
    ("PSI de 0,10 a 0,25", "Atenção", "Segue em uso, com revisão da causa em 15 dias", "Curador avisa o proprietário"),
    ("PSI acima de 0,25", "Mudança", "Suspende as previsões até retreino aprovado", "Proprietário, encarregado e comitê"),
    ("Recall de reprovados abaixo de 0,60", "Queda", "Suspende e volta ao critério manual", "Proprietário e comitê"),
], columns=["gatilho", "estado", "o que acontece com o modelo", "quem é avisado"])
FREQUENCIA = ("PSI a cada fechamento de 1º período. Recall conferido uma vez por ano, quando sai a nota final. "
              "Retreino anual com a coorte nova.")

BASE_LEGAL = ("Neste laboratório, uso acadêmico (art. 4º, II, b), com os arts. 7º e 11 aplicáveis. Em uma escola pública, "
              "execução de política pública (art. 7º, III), com o melhor interesse do adolescente (art. 14).")
RETENCAO = ("Dados com aluno identificável ficam até o fim do ano letivo seguinte. Previsões ficam 12 meses. "
            "Registro de experimentos, que não tem dado pessoal, fica 5 anos (art. 16).")
FINALIDADE = ("Orientação pedagógica usa a previsão ao fim do 1º período para oferecer apoio em Matemática. "
              "A previsão nunca decide nota, matrícula, bolsa ou punição.")
CONDICOES = ("1. Usar só G1 e failures.\n2. Pessoa da orientação revisa cada caso e a família pode pedir explicação (art. 20).\n"
             "3. RIPD assinado antes do piloto.\n4. Piloto de um ano com dados novos, comparado com a regra G1 < 10. Sem ganho, o modelo sai.\n"
             "5. Suspender se PSI passar de 0,25 ou se o recall de reprovados cair abaixo de 0,60.")

CHECKLIST = [
    {"item": "Finalidade escrita e compatível com a coleta original", "referencia": "art. 6º, I", "evidencia": "Ficha de proveniência", "ok": True},
    {"item": "Só as colunas necessárias entram no modelo", "referencia": "art. 6º, III", "evidencia": "Aba Comparação, cenário D", "ok": True},
    {"item": "Base legal definida", "referencia": "art. 7º", "evidencia": "Aba Model Card", "ok": True},
    {"item": "Dados sensíveis fora do modelo", "referencia": "art. 11", "evidencia": "Política de bloqueio", "ok": True},
    {"item": "Melhor interesse do adolescente avaliado", "referencia": "art. 14", "evidencia": "docs/RIPD.md", "ok": True},
    {"item": "Prazo de retenção definido", "referencia": "art. 16", "evidencia": "Aba Model Card", "ok": True},
    {"item": "Revisão humana da previsão", "referencia": "art. 20", "evidencia": "Condição 2", "ok": True},
    {"item": "Registro das operações de tratamento", "referencia": "art. 37", "evidencia": "docs/RIPD.md, seção 2", "ok": True},
    {"item": "RIPD aprovado pelo controlador", "referencia": "art. 38", "evidencia": "Rascunho em docs/RIPD.md", "ok": False},
    {"item": "Encarregado nomeado e com contato público", "referencia": "art. 41", "evidencia": "Depende da escola", "ok": False},
    {"item": "Acesso restrito por papel", "referencia": "art. 46", "evidencia": "Matriz de acesso definida, falta implantar login", "ok": False},
    {"item": "Auditoria de viés por sexo e escola", "referencia": "art. 6º, IX", "evidencia": "Notebook, seção 9", "ok": True},
]


def _br(v):
    return f"{v:.3f}".replace(".", ",")


def model_card(c):
    metricas = "\n".join(f"| {k} | {_br(v)} |" for k, v in c["metricas"].items())
    return f"""# Model Card

- **Base.** {c['base']}, {c['versao']}
- **Hash dos dados (sha256).** `{c['hash']}`
- **Modelo.** {c['modelo']}
- **Proprietário.** {c['proprietario']}
- **Curador.** {c['curador']}

## Finalidade
{c['finalidade']}

## Dados usados
- **Features.** {', '.join(c['features'])}
- **Removidas.** {', '.join(c['removidas']) or 'nenhuma'}

## Desempenho no teste
| Métrica | Valor |
|---|---|
{metricas}

## Base legal
{c['base_legal']}

## Retenção
{c['retencao']}

## Parecer do comitê
**{c['parecer']}**

{c['condicoes']}

## Limites
Dados de 2005-2006 de duas escolas portuguesas e 395 alunos, sendo 119 no teste. Não usar fora desse contexto sem validar de novo.
"""
