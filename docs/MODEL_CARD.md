# Model Card

- **Base.** Student Performance, UCI, doação de 26/11/2014, DOI 10.24432/C5TG7T
- **Hash dos dados (sha256).** `659f3984643c2def53ba5e49f551c6ce3657039f9c25306cacb8f43b818a5190`
- **Modelo.** Regressão Logística
- **Proprietário.** Direção pedagógica (papel simulado)
- **Curador.** Erick Bonruque

## Finalidade
Orientação pedagógica usa a previsão ao fim do 1º período para oferecer apoio em Matemática. A previsão nunca decide nota, matrícula, bolsa ou punição.

## Dados usados
- **Features.** G1, failures
- **Removidas.** school, sex, age, address, famsize, Pstatus, Medu, Fedu, Mjob, Fjob, reason, guardian, traveltime, studytime, schoolsup, famsup, paid, activities, nursery, higher, internet, romantic, famrel, freetime, goout, Dalc, Walc, health, absences, G2

## Desempenho no teste
| Métrica | Valor |
|---|---|
| Acurácia | 0,807 |
| Precisão | 0,870 |
| Recall | 0,838 |
| F1 | 0,854 |
| ROC-AUC | 0,893 |
| Recall dos reprovados | 0,744 |
| F1 (CV 5 folds) | 0,898 |

## Base legal
Neste laboratório, uso acadêmico (art. 4º, II, b), com os arts. 7º e 11 aplicáveis. Em uma escola pública, execução de política pública (art. 7º, III), com o melhor interesse do adolescente (art. 14).

## Retenção
Dados com aluno identificável ficam até o fim do ano letivo seguinte. Previsões ficam 12 meses. Registro de experimentos, que não tem dado pessoal, fica 5 anos (art. 16).

## Parecer do comitê
**Aprovar com condições (pedido do autor)**

1. Usar só G1 e failures.
2. Pessoa da orientação revisa cada caso e a família pode pedir explicação (art. 20).
3. RIPD assinado antes do piloto.
4. Piloto de um ano com dados novos, comparado com a regra G1 < 10. Sem ganho, o modelo sai.
5. Suspender se PSI passar de 0,25 ou se o recall de reprovados cair abaixo de 0,60.

## Limites
Dados de 2005-2006 de duas escolas portuguesas e 395 alunos, sendo 119 no teste. Não usar fora desse contexto sem validar de novo.
