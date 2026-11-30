import pandas as pd

NIVEIS = ["Público", "Interno", "Pessoal", "Pessoal sensível", "Identificador"]
BLOQUEADOS = ("Pessoal sensível", "Identificador")

_NOMES = {
    "Identificador": {"name", "nome", "first", "last", "cpf", "rg", "email", "telefone", "phone", "id", "dob", "matricula"},
    "Pessoal sensível": {"health", "saude", "race", "raca", "religion", "religiao"},
    "Pessoal": {"age", "idade", "sex", "sexo", "gender", "address", "endereco", "personal_status", "marital-status",
                "marital", "relationship", "native-country", "foreign_worker", "guardian", "age_cat"},
}


def sugerir_classificacao(coluna):
    """Palpite só pelo nome da coluna. Serve de ponto de partida, a decisão é da revisão."""
    c = coluna.strip().lower()
    return next((nivel for nivel, nomes in _NOMES.items() if c in nomes), "Interno")


P, S = "Pessoal", "Pessoal sensível"
_REG = "art. 5º, I. Registro escolar de aluno identificável"
_FAM = "art. 5º, I. Dado da família que ajuda a identificar o aluno"
_HAB = "art. 5º, I. Hábito declarado por aluno identificável"

# coluna: (descrição, domínio, classificação, justificativa)
STUDENT = {
    "school": ("Escola do aluno", "GP, MS", P, "art. 5º, I. Só duas escolas, reduz o universo na reidentificação"),
    "sex": ("Sexo do aluno", "F, M", P, "art. 5º, I. Não está na lista do inciso II, mas exige auditoria de viés (art. 6º, IX)"),
    "age": ("Idade em anos", "15 a 22", P, "art. 5º, I. Quase-identificador e revela menor de idade (art. 14)"),
    "address": ("Moradia urbana ou rural", "U, R", P, "art. 5º, I. Localização aproximada, quase-identificador"),
    "famsize": ("Tamanho da família", "LE3, GT3", P, _FAM),
    "Pstatus": ("Pais moram juntos ou separados", "T, A", P, "art. 5º, I. Intimidade familiar, fora da lista do inciso II"),
    "Medu": ("Escolaridade da mãe", "0 a 4", P, _FAM),
    "Fedu": ("Escolaridade do pai", "0 a 4", P, _FAM),
    "Mjob": ("Profissão da mãe", "5 categorias", P, _FAM),
    "Fjob": ("Profissão do pai", "5 categorias", P, _FAM),
    "reason": ("Motivo da escolha da escola", "4 categorias", P, "art. 5º, I. Opinião declarada por aluno identificável"),
    "guardian": ("Responsável pelo aluno", "mother, father, other", P, "art. 5º, I. Terceiro ligado ao aluno"),
    "traveltime": ("Tempo de casa até a escola", "1 a 4", P, "art. 5º, I. Localização indireta"),
    "studytime": ("Horas de estudo por semana", "1 a 4", P, _HAB),
    "failures": ("Reprovações anteriores", "0 a 3 no arquivo, 0, 1, 2 ou 4 na documentação", P, _REG),
    "schoolsup": ("Apoio extra da escola", "yes, no", P, "art. 5º, I. Pode sugerir necessidade especial, tratar com cautela"),
    "famsup": ("Apoio da família nos estudos", "yes, no", P, _FAM),
    "paid": ("Aulas pagas de Matemática", "yes, no", P, "art. 5º, I. Indica condição econômica"),
    "activities": ("Atividades extracurriculares", "yes, no", P, _HAB),
    "nursery": ("Frequentou a pré-escola", "yes, no", P, "art. 5º, I. Histórico do aluno, entra na chave de junção da UCI"),
    "higher": ("Quer cursar ensino superior", "yes, no", P, "art. 5º, I. Plano pessoal do aluno"),
    "internet": ("Internet em casa", "yes, no", P, "art. 5º, I. Indica condição econômica"),
    "romantic": ("Está em um relacionamento", "yes, no", S,
                 "art. 5º, II, por precaução. Pode revelar a vida afetiva e sexual de adolescente (art. 11, § 1º)"),
    "famrel": ("Qualidade das relações familiares", "1 a 5", P, "art. 5º, I. Intimidade familiar, fora da lista do inciso II"),
    "freetime": ("Tempo livre após a escola", "1 a 5", P, _HAB),
    "goout": ("Frequência com que sai com amigos", "1 a 5", P, _HAB),
    "Dalc": ("Consumo de álcool em dia útil", "1 a 5", S,
             "art. 5º, II. Consumo de álcool por menor revela dado de saúde (art. 11, § 1º)"),
    "Walc": ("Consumo de álcool no fim de semana", "1 a 5", S,
             "art. 5º, II. Consumo de álcool por menor revela dado de saúde (art. 11, § 1º)"),
    "health": ("Estado de saúde declarado", "1 a 5", S, "art. 5º, II. Dado referente à saúde"),
    "absences": ("Número de faltas", "0 a 93", P, _REG),
    "G1": ("Nota do 1º período", "0 a 20", P, _REG),
    "G2": ("Nota do 2º período", "0 a 20", P, _REG),
    "G3": ("Nota final, origem do alvo", "0 a 20", P, _REG),
}
DICIONARIOS = {"Student Performance": STUDENT}


def montar_dicionario(df, base):
    conhecido = DICIONARIOS.get(base, {})
    linhas = []
    for c in df.columns:
        sug = sugerir_classificacao(c)
        desc, dom, clas, just = conhecido.get(c, ("A descrever", "A descrever", sug, "Sugestão automática, revisar pelo art. 5º da LGPD"))
        linhas.append((c, str(df[c].dtype), desc, dom, sug, clas, just, clas != sug))
    return pd.DataFrame(linhas, columns=["coluna", "tipo", "descricao", "dominio", "sugestao", "classificacao", "justificativa", "alterada"])


def bloqueadas(dic, politica):
    return dic.loc[dic["classificacao"].isin(BLOQUEADOS), "coluna"].tolist() if politica else []


PROVENIENCIA = {"Student Performance": {
    "Origem": "Paulo Cortez e Alice Silva (Universidade do Minho) coletaram em duas escolas públicas do Alentejo, Portugal, no ano "
              "letivo 2005-2006. Notas e faltas vieram de boletins em papel. O resto veio de um questionário de 37 perguntas aplicado em aula.",
    "Finalidade original": "Pesquisa sobre o que explica o desempenho escolar. Prever reprovação para oferecer apoio é compatível com o art. 6º, I. "
                           "Usar para punir, selecionar ou classificar alunos não é.",
    "Licença": "CC BY 4.0. Permite uso educacional e comercial com atribuição. A licença trata de direito autoral e não dispensa a LGPD.",
    "Transformações prévias": "788 alunos responderam e 111 respostas saíram por falta de identificação. Renda familiar e outros atributos foram descartados. "
                              "Está descrito no artigo, mas o arquivo publicado não registra essas etapas.",
    "Dados pessoais": "Não há nome nem matrícula. Mesmo assim, 13 atributos comuns tornam 387 dos 395 alunos únicos. A própria UCI publica um script "
                      "que casa esta base com a de Português e encontra 382 linhas em comum.",
    "Atualidade": "Dados de 2005-2006, com 20 anos. Servem para estudo. Uso real exige coleta nova na escola de destino.",
    "Responsáveis": "Dúvidas sobre o arquivo vão para os autores via UCI. Neste projeto, o proprietário decide o uso, o curador corrige "
                    "e o encarregado atende os titulares (art. 41).",
}}

GLOSSARIO = {"Student Performance": {
    "Aprovado": "Aluno com nota final (G3) maior ou igual a 10 na escala de 0 a 20.",
    "Em risco": "Aluno que o modelo prevê como reprovado ao fim do 1º período. É convite para apoio, não veredito.",
    "Período": "Uma das três etapas do ano letivo português. G1 e G2 são as notas das duas primeiras e G3 é a final.",
    "Reprovação anterior": "Número de vezes que o aluno já reprovou (failures). O código 3 é lido como três ou mais.",
    "Zero de exame": "G3 igual a 0 com G1 maior que 0. Provável abandono ou ausência na prova, não nota medida.",
    "Encarregado": "Canal entre a escola, os titulares e a ANPD (LGPD art. 41).",
    "Quase-identificador": "Coluna que não identifica sozinha, mas identifica em combinação com outras.",
    "Coorte": "Turma de um ano letivo, unidade de comparação no monitoramento.",
}}
