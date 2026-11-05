# Heart Disease (Cleveland) — UCI Machine Learning Repository

- **Origem:** https://archive.ics.uci.edu/dataset/45/heart+disease — criadores: Andras Janosi, William Steinbrunn,
  Matthias Pfisterer, Robert Detrano (dados de Cleveland: Cleveland Clinic Foundation). DOI: 10.24432/C52P4X.
  Baixado de https://archive.ics.uci.edu/static/public/45/heart+disease.zip em 2026-11-05.
- **Licença:** **CC BY 4.0** (atribuição obrigatória: citar a fonte acima). Informada pelo usuário e conferida na
  página do UCI em 2026-11-05, que diz: "This dataset is licensed under a Creative Commons Attribution 4.0
  International (CC BY 4.0) license."
- **Conteúdo usado:** `processed.cleveland.data`, com 303 instâncias e os 14 atributos que a literatura usa (13
  preditores + o diagnóstico `num`, de 0 a 4). 6 instâncias têm ausente ("?"): 4 em `ca` e 2 em `thal`.
- **Uso:** validação SEMIC. Corresponde à linha **"cleve"** da Tabela 1 de Liu, Hsu & Ma (1998), e **não** à linha
  "heart", que é o *Statlog Heart* (outro dataset). Resultados em `docs/VALIDACAO_SEMIC_5_Datasets.md`.

## Arquivos

| Arquivo | O que é |
|---|---|
| `processed.cleveland.data` | dados brutos da UCI (vírgula, sem cabeçalho, `num` na 14ª coluna) — inalterado |
| `heart-disease.names` | documentação original (inclui a lista "Only 14 used") — inalterada |
| `Index_UCI.txt` | `Index` original do zip — inalterado |
| `heart_cleveland.csv` | dados com cabeçalho, sem as 6 linhas com ausente e com o alvo binário, lido pelo runner |
| `preparar_csv.py` | gera o CSV a partir do `.data` |

O zip também traz os dados de Hungria, Suíça e Long Beach e as versões com 76 atributos, que não foram copiados.

## Decisões de tratamento

1. **Ausentes:** as 6 linhas com `ca` ou `thal` = "?" são descartadas (303 → 297). Nenhum valor é imputado.
2. **Alvo binário:** `num` = 0 vira `ausente` (160) e `num` = 1 a 4 vira `presente` (137). É o uso descrito no
   `heart-disease.names` ("distinguish presence (values 1,2,3,4) from absence (value 0)") e o da linha "cleve" do
   paper, que tem 2 classes.
3. **Tipos:** `age`, `trestbps`, `chol`, `thalach`, `oldpeak` e `ca` (número de vasos, 0 a 3) são contínuos e
   discretizados por igual frequência (3 faixas, só no treino de cada dobra). `sex`, `cp`, `fbs`, `restecg`,
   `exang`, `slope` e `thal` são códigos e entram como categorias nativas.
4. **Formato dos códigos:** o arquivo bruto escreve os códigos categóricos como reais ("1.0"); o CSV os escreve como
   inteiros ("1"), só para o rótulo do item ficar legível. Nenhum valor muda.
5. **Sem vazamento:** nenhum dos 13 preditores é derivado do diagnóstico.
