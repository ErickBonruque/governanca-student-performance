# Relatório de Impacto à Proteção de Dados Pessoais (rascunho)

Documento de apoio ao pedido de aprovação. Vira RIPD definitivo (art. 5º, XVII, e art. 38 da LGPD) quando o controlador, a escola que adotar o modelo, revisar e assinar.

## 1. Agentes
- **Controlador.** Escola que adotar o modelo (papel simulado neste laboratório).
- **Operador e curador.** Erick Bonruque.
- **Encarregado.** A nomear pela escola (art. 41).

## 2. Operações de tratamento
| Operação | Dados | Quem | Base legal |
|---|---|---|---|
| Leitura da base da UCI | 33 colunas, 395 alunos | Curador | Uso acadêmico, art. 4º, II, b, com arts. 7º e 11 |
| Treino e avaliação | G1, failures e G3 | Curador | Uso acadêmico, art. 4º, II, b, com arts. 7º e 11 |
| Previsão ao fim do 1º período (piloto) | G1 e failures | Orientação pedagógica | Política pública, art. 7º, III |
| Monitoramento | Distribuições agregadas e G3 | Curador | Política pública, art. 7º, III |

## 3. Necessidade e proporcionalidade
Duas colunas bastam (F1 de validação 0,898, contra 0,869 com 26 colunas). Saúde, álcool e relacionamento não melhoram o modelo e ficam fora. A regra G1 < 10 é a alternativa sem modelo e acha mais reprovados no teste (33 de 39, contra 29).

## 4. Riscos
| Risco | Probabilidade | Impacto | Medida | Risco residual |
|---|---|---|---|---|
| Reidentificar aluno pela combinação de colunas | Alta com a base inteira (387 de 395 únicos) | Alto | Só 2 colunas no modelo (2,3% únicos), acesso por papel, app sem linhas individuais | Médio |
| Rótulo de "em risco" virar estigma | Média | Alto | Só a orientação vê, previsão some em 12 meses, uso proibido em nota, vaga ou punição | Médio |
| Aluno em risco não ser achado (10 de 39 no teste) | Média | Alto | Regra G1 < 10 como referência obrigatória e revisão humana | Médio |
| Decisão automática sem revisão | Baixa | Alto | Revisão caso a caso e explicação à família (art. 20) | Baixo |
| Mudança de perfil das turmas | Alta, dados de 2005-2006 | Médio | PSI, piloto com dados novos e suspensão acima de 0,25 | Médio |
| Viés por sexo ou escola | Incerta, amostra pequena | Alto | Auditoria anual por grupo | Médio |

## 5. Crianças e adolescentes
Dos 395 alunos, 284 (72%) tinham menos de 18 anos. O tratamento precisa atender ao melhor interesse deles (art. 14). O Enunciado CD/ANPD nº 1/2023 admite as bases dos arts. 7º e 11 desde que esse interesse prevaleça, o que aqui significa que a previsão só pode gerar oferta de apoio.

## 6. Pendências
Nomear encarregado, implantar login por papel, ouvir famílias e alunos, assinar este relatório.
