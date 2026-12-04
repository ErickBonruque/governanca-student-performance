# Governança de dados e modelos, Student Performance

Laboratório 7 de Tópicos em Ciência de Dados (UTFPR), profa. Arlete Teresinha Beuren. Autor Erick Bonruque.

App Streamlit que cataloga a base Student Performance (UCI), mede a qualidade, compara cinco modelos, rastreia a linhagem, simula drift e gera o Model Card.

**App publicado em [governanca-student.streamlit.app](https://governanca-student.streamlit.app/)**

## Como rodar
```bash
git clone https://github.com/ErickBonruque/governanca-student-performance.git
cd governanca-student-performance
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Testes com `pip install pytest` e `pytest`.

## Publicar no Streamlit Community Cloud
O app já está publicado em https://governanca-student.streamlit.app/. Para publicar uma cópia, siga os passos abaixo.

1. Em share.streamlit.io, entre com a conta do GitHub e escolha **Create app**.
2. Use o repositório `ErickBonruque/governanca-student-performance`, a branch `main` e o arquivo `streamlit_app.py`.
3. Em **Advanced settings**, escolha Python 3.12 e publique.

O disco do Community Cloud é temporário. Depois de registrar uma rodada no app publicado, baixe o CSV ou o JSON na aba Linhagem.

Rodadas de um CSV enviado não são gravadas no registro, porque ele é compartilhado entre os visitantes. Elas podem ser baixadas em JSON.

## Estrutura
| Caminho | Conteúdo |
|---|---|
| `streamlit_app.py` | App com as seis abas |
| `governanca/` | Catálogo, qualidade, modelos, linhagem, monitoramento, privacidade e políticas |
| `experimentos/v1.0/` | Registro de experimentos em JSON, CSV e Parquet |
| `docs/` | Dicionário, ficha de proveniência, log de incidentes, Model Card e RIPD |
| `dados/` | `student-mat.csv` e o dicionário original `student.txt` |
| `tests/` | Testes automatizados |
| `Lab7_Governanca_Erick_Bonruque.ipynb` | Notebook executado com as análises |
| `relatorio/` | Relatório em LaTeX e PDF |
| `apresentacao/` | Slides do pedido ao comitê |
| `evidencias/` | Capturas das telas do app |
| `static/` | Fonte Nunito servida pelo app (SIL Open Font License) |

## Dados
Cortez, P. e Silva, A. (2008). Using Data Mining to Predict Secondary School Student Performance. FUBUTEC 2008, p. 5 a 12. UCI Machine Learning Repository, DOI 10.24432/C5TG7T, licença CC BY 4.0.

## Dicionário de dados
A sugestão vem só do nome da coluna. A classificação é a decisão revisada, com o artigo da LGPD.

| Coluna | Descrição | Domínio | Sugestão | Classificação | Justificativa |
|---|---|---|---|---|---|
| school | Escola do aluno | GP, MS | Interno | Pessoal | art. 5º, I. Só duas escolas, reduz o universo na reidentificação |
| sex | Sexo do aluno | F, M | Pessoal | Pessoal | art. 5º, I. Não está na lista do inciso II, mas exige auditoria de viés (art. 6º, IX) |
| age | Idade em anos | 15 a 22 | Pessoal | Pessoal | art. 5º, I. Quase-identificador e revela menor de idade (art. 14) |
| address | Moradia urbana ou rural | U, R | Pessoal | Pessoal | art. 5º, I. Localização aproximada, quase-identificador |
| famsize | Tamanho da família | LE3, GT3 | Interno | Pessoal | art. 5º, I. Dado da família que ajuda a identificar o aluno |
| Pstatus | Pais moram juntos ou separados | T, A | Interno | Pessoal | art. 5º, I. Intimidade familiar, fora da lista do inciso II |
| Medu | Escolaridade da mãe | 0 a 4 | Interno | Pessoal | art. 5º, I. Dado da família que ajuda a identificar o aluno |
| Fedu | Escolaridade do pai | 0 a 4 | Interno | Pessoal | art. 5º, I. Dado da família que ajuda a identificar o aluno |
| Mjob | Profissão da mãe | 5 categorias | Interno | Pessoal | art. 5º, I. Dado da família que ajuda a identificar o aluno |
| Fjob | Profissão do pai | 5 categorias | Interno | Pessoal | art. 5º, I. Dado da família que ajuda a identificar o aluno |
| reason | Motivo da escolha da escola | 4 categorias | Interno | Pessoal | art. 5º, I. Opinião declarada por aluno identificável |
| guardian | Responsável pelo aluno | mother, father, other | Pessoal | Pessoal | art. 5º, I. Terceiro ligado ao aluno |
| traveltime | Tempo de casa até a escola | 1 a 4 | Interno | Pessoal | art. 5º, I. Localização indireta |
| studytime | Horas de estudo por semana | 1 a 4 | Interno | Pessoal | art. 5º, I. Hábito declarado por aluno identificável |
| failures | Reprovações anteriores | 0 a 3 no arquivo, 0, 1, 2 ou 4 na documentação | Interno | Pessoal | art. 5º, I. Registro escolar de aluno identificável |
| schoolsup | Apoio extra da escola | yes, no | Interno | Pessoal | art. 5º, I. Pode sugerir necessidade especial, tratar com cautela |
| famsup | Apoio da família nos estudos | yes, no | Interno | Pessoal | art. 5º, I. Dado da família que ajuda a identificar o aluno |
| paid | Aulas pagas de Matemática | yes, no | Interno | Pessoal | art. 5º, I. Indica condição econômica |
| activities | Atividades extracurriculares | yes, no | Interno | Pessoal | art. 5º, I. Hábito declarado por aluno identificável |
| nursery | Frequentou a pré-escola | yes, no | Interno | Pessoal | art. 5º, I. Histórico do aluno, entra na chave de junção da UCI |
| higher | Quer cursar ensino superior | yes, no | Interno | Pessoal | art. 5º, I. Plano pessoal do aluno |
| internet | Internet em casa | yes, no | Interno | Pessoal | art. 5º, I. Indica condição econômica |
| romantic | Está em um relacionamento | yes, no | Interno | Pessoal sensível | art. 5º, II, por precaução. Pode revelar a vida afetiva e sexual de adolescente (art. 11, § 1º) |
| famrel | Qualidade das relações familiares | 1 a 5 | Interno | Pessoal | art. 5º, I. Intimidade familiar, fora da lista do inciso II |
| freetime | Tempo livre após a escola | 1 a 5 | Interno | Pessoal | art. 5º, I. Hábito declarado por aluno identificável |
| goout | Frequência com que sai com amigos | 1 a 5 | Interno | Pessoal | art. 5º, I. Hábito declarado por aluno identificável |
| Dalc | Consumo de álcool em dia útil | 1 a 5 | Interno | Pessoal sensível | art. 5º, II. Consumo de álcool por menor revela dado de saúde (art. 11, § 1º) |
| Walc | Consumo de álcool no fim de semana | 1 a 5 | Interno | Pessoal sensível | art. 5º, II. Consumo de álcool por menor revela dado de saúde (art. 11, § 1º) |
| health | Estado de saúde declarado | 1 a 5 | Pessoal sensível | Pessoal sensível | art. 5º, II. Dado referente à saúde |
| absences | Número de faltas | 0 a 93 | Interno | Pessoal | art. 5º, I. Registro escolar de aluno identificável |
| G1 | Nota do 1º período | 0 a 20 | Interno | Pessoal | art. 5º, I. Registro escolar de aluno identificável |
| G2 | Nota do 2º período | 0 a 20 | Interno | Pessoal | art. 5º, I. Registro escolar de aluno identificável |
| G3 | Nota final, origem do alvo | 0 a 20 | Interno | Pessoal | art. 5º, I. Registro escolar de aluno identificável |
