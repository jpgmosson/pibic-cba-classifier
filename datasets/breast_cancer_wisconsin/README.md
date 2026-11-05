# Breast Cancer Wisconsin (Original) — UCI Machine Learning Repository

- **Origem:** https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original — criador: William H. Wolberg
  (University of Wisconsin Hospitals, Madison). DOI: 10.24432/C5HP4Z. Baixado de
  https://archive.ics.uci.edu/static/public/15/breast+cancer+wisconsin+original.zip em 2026-11-05.
- **Licença:** **CC BY 4.0** (atribuição obrigatória: citar a fonte acima). Informada pelo usuário e conferida na
  página do UCI em 2026-11-05, que diz: "This dataset is licensed under a Creative Commons Attribution 4.0
  International (CC BY 4.0) license."
- **Conteúdo:** 699 instâncias, código da amostra + 9 atributos citológicos em escala de 1 a 10 e a classe
  `diagnosis` (2 = benigno, 458; 4 = maligno, 241). 16 instâncias têm `bare_nuclei` ausente ("?").
- **Uso:** validação SEMIC (linha "breast-w" da Tabela 1 de Liu, Hsu & Ma, 1998). Resultados em
  `docs/VALIDACAO_SEMIC_5_Datasets.md`.

## Arquivos

| Arquivo | O que é |
|---|---|
| `breast-cancer-wisconsin.data` | dados brutos da UCI (vírgula, sem cabeçalho, código na 1ª coluna, classe na 11ª) — inalterado |
| `breast-cancer-wisconsin.names` | documentação original — inalterada |
| `Index_UCI.txt` | `Index` original do zip — inalterado |
| `breast_cancer_wisconsin.csv` | dados com cabeçalho, sem o código e sem as 16 linhas com ausente, lido pelo runner |
| `preparar_csv.py` | gera o CSV a partir do `.data` |

O zip da UCI também traz as versões *Diagnostic* (`wdbc.*`) e *Prognostic* (`wpbc.*`), que são outros datasets e
não foram copiadas.

## Decisões de tratamento

1. **Código da amostra removido:** é um identificador, sem significado clínico.
2. **Ausentes:** as 16 linhas com `bare_nuclei` = "?" são descartadas (699 → 683: 444 benignas, 239 malignas).
   Nenhum valor é imputado. Todas as ausências estão nesse único atributo.
3. **Tipos:** os 9 atributos são escalas numéricas de 1 a 10, tratados como contínuos e discretizados por igual
   frequência (3 faixas, só no treino de cada dobra). Muitos valores se concentram em 1; o discretizador colapsa
   faixas vazias (A07).
4. **Linhas repetidas:** depois de remover o código, 234 linhas repetem exatamente outra (atributos e classe iguais),
   sobretudo casos benignos com todos os atributos em 1. No arquivo bruto, 46 códigos de amostra aparecem mais de uma vez.
   As linhas foram mantidas, e a CV é por linha, como no paper: uma linha pode cair no treino e sua cópia no teste, o
   que tende a facilitar a tarefa. Não há linhas iguais com classes diferentes.
5. **Classe:** mantida com os códigos originais 2/4.
