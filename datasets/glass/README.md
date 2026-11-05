# Glass Identification — UCI Machine Learning Repository

- **Origem:** https://archive.ics.uci.edu/dataset/42/glass+identification — criador: B. German (Central Research
  Establishment, Home Office Forensic Science Service); doador: Vina Spiehler. DOI: 10.24432/C5WW2P. Baixado de
  https://archive.ics.uci.edu/static/public/42/glass+identification.zip em 2026-11-05.
- **Licença:** **CC BY 4.0** (atribuição obrigatória: citar a fonte acima). Informada pelo usuário e conferida na
  página do UCI em 2026-11-05, que diz: "This dataset is licensed under a Creative Commons Attribution 4.0
  International (CC BY 4.0) license."
- **Conteúdo:** 214 instâncias, Id + 9 atributos numéricos (índice de refração `RI` e os óxidos `Na`, `Mg`, `Al`,
  `Si`, `K`, `Ca`, `Ba`, `Fe`, em % de peso) e a classe `glass_type`, com 6 tipos presentes: 1 (70), 2 (76), 3 (17),
  5 (13), 6 (9), 7 (29). O tipo 4 (vidro de janela de veículo, não *float*) não aparece no dataset. Não há ausentes.
- **Uso:** validação SEMIC (linha "glass" da Tabela 1 de Liu, Hsu & Ma, 1998). Resultados em
  `docs/VALIDACAO_SEMIC_5_Datasets.md`.

## Arquivos

| Arquivo | O que é |
|---|---|
| `glass.data` | dados brutos da UCI (vírgula, sem cabeçalho, Id na 1ª coluna, classe na 11ª) — inalterado |
| `glass.names` | documentação original — inalterada |
| `Index_UCI.txt` | `Index` original do zip — inalterado |
| `glass.csv` | os mesmos dados com cabeçalho e sem o Id, lido pelo runner |
| `preparar_csv.py` | gera `glass.csv` a partir do `.data` |

O zip também traz `glass.tag` (metadados antigos do repositório), que não foi copiado.

## Decisões de tratamento

1. **Id removido (vazamento):** o Id é o número da linha (1 a 214), e as linhas estão ordenadas por classe. Mantê-lo
   deixaria o classificador "adivinhar" o tipo de vidro pela posição.
2. **Sem outra limpeza:** não há ausentes. Há 1 par de linhas idênticas (mesmos atributos e mesma classe), mantido.
3. **Tipos:** os 9 atributos são contínuos e discretizados por igual frequência (3 faixas, só no treino de cada dobra).
   `Ba` e `Fe` são zero na maioria das linhas; o discretizador colapsa faixas vazias (A07).
4. **Classe:** mantida com os códigos originais (1, 2, 3, 5, 6, 7).
