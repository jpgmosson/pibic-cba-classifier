# Statlog (Vehicle Silhouettes) — UCI Machine Learning Repository

- **Origem:** https://archive.ics.uci.edu/dataset/149/statlog+vehicle+silhouettes — criadores: Pete Mowforth e
  Barry Shepherd (Turing Institute, Glasgow). DOI: 10.24432/C5HG6N. Baixado de
  https://archive.ics.uci.edu/static/public/149/statlog+vehicle+silhouettes.zip em 2026-11-05.
- **Licença:** **CC BY 4.0** (atribuição obrigatória: citar a fonte acima). Informada pelo usuário e conferida na
  página do UCI em 2026-11-05, que diz: "This dataset is licensed under a Creative Commons Attribution 4.0
  International (CC BY 4.0) license."
- **Conteúdo:** **846 instâncias**, 18 atributos numéricos de forma da silhueta e a classe `vehicle_class`
  (bus 218, saab 217, opel 212, van 199). Não há valores ausentes.
- **Uso:** validação SEMIC (linha "vehicle" da Tabela 1 de Liu, Hsu & Ma, 1998). Resultados em
  `docs/VALIDACAO_SEMIC_5_Datasets.md`.

## 946 ou 846 instâncias?

A página da UCI informa 946 instâncias, mas os arquivos distribuídos têm 846 linhas. O próprio `vehicle.doc` (seção
NUMBER OF EXAMPLES) explica a diferença: "Total no. = 946 [...] 100 examples are being kept by Strathclyde for
validation. So StatLog partners will receive 846 examples." Ou seja, 946 é o total coletado e só 846 foram
distribuídos, que é também o número do paper do CBA. Não há divergência nos dados: só o metadado da página conta os
100 exemplos que nunca foram publicados.

## Arquivos

| Arquivo | O que é |
|---|---|
| `xaa.dat` a `xai.dat` | dados brutos da UCI, em 9 partes (espaço, sem cabeçalho, classe na 19ª coluna) — inalterados |
| `vehicle.doc` | documentação original — inalterada |
| `Index_UCI.txt` | `Index` original do zip — inalterado |
| `vehicle.csv` | as 9 partes concatenadas, com cabeçalho, lido pelo runner |
| `preparar_csv.py` | gera `vehicle.csv` a partir das partes |

## Decisões de tratamento

1. **Sem limpeza:** não há ausentes nem linhas repetidas. Nada é removido.
2. **Tipos:** os 18 atributos são contínuos e discretizados por igual frequência (3 faixas, só no treino de cada
   dobra). Os nomes seguem a seção ATTRIBUTES do `vehicle.doc`, em minúsculas e com `_`.
3. **Classe:** mantida como no arquivo (bus, opel, saab, van).
