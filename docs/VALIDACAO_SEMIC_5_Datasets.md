# Validação da baseline CBA M1 em 5 datasets do paper original (SEMIC)

Consolidação da leva de validação para o Relatório Parcial do PIBIC: German Credit, Glass Identification, Breast
Cancer Wisconsin (Original), Heart Disease (Cleveland) e Statlog Vehicle. Os cinco estão na Tabela 1 de Liu, Hsu & Ma
(1998), *Integrating Classification and Association Rule Mining* (KDD-98), o que permite comparar diretamente com
os números publicados. Todas as execuções são de 05/11/2026, na branch `Baseline`, com árvore limpa e auditoria
`verify` APROVADA.

## 1. Resumo

| Dataset (linha do paper) | Instâncias | Atributos (contínuos + categóricos) | Classes | Acurácia OOF | Acur. balanceada | Macro-F1 | MCC | Majoritária | Erro (nosso) | Erro do paper | Diferença (pp) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| German Credit (`german`) | 1000 | 20 (7 + 13) | 2 | 72,0% | 61,9% | 0,627 | 0,273 | 70,0% | 28,0% | 26,5% | **+1,5** |
| Glass (`glass`) | 214 | 9 (9 + 0) | 6 | 64,0% | 44,0% | 0,421 | 0,496 | 35,5% | 36,0% | 27,4% | **+8,6** |
| Breast Cancer W. (`breast-w`) | 683 | 9 (9 + 0) | 2 | 95,9% | 96,1% | 0,955 | 0,912 | 65,0% | 4,1% | 4,2% | **−0,1** |
| Heart Cleveland (`cleve`) | 297 | 13 (6 + 7) | 2 | 83,8% | 83,9% | 0,838 | 0,676 | 53,9% | 16,2% | 16,7% | **−0,5** |
| Vehicle (`vehicle`) | 846 | 18 (18 + 0) | 4 | 65,5% | 65,7% | 0,633 | 0,546 | 25,8% | 34,5% | 31,3% | **+3,2** |

- **Erro do paper:** coluna "CBA (CARs), pru." da Tabela 1 (só regras frequentes, com poda na geração), a mesma em
  que a linha `cleve` dá 16,7%. Diferença = nosso erro − erro do paper; positivo quer dizer que erramos mais.
- **Parâmetros comuns:** CBA-RG com `min_support` 0,05, `min_confidence` 0,5 e antecedente de até 3 itens; CBA-CB
  M1; discretização por igual frequência em 3 faixas, ajustada só no treino de cada dobra; validação cruzada
  estratificada de 5 dobras por linha, seed 42. Métricas sobre as predições fora da amostra (OOF) das 5 dobras.
- **German Credit com o parâmetro anterior:** com `min_support` 0,02 (a config original), a reexecução reproduziu
  exatamente o resultado de 22/10: acurácia 72,5%, erro 27,5% (+1,0 pp do paper). Ver a seção 3.1.

**Leitura geral.** Em 3 dos 5 datasets (Breast Cancer, Heart, German Credit) o erro fica a até 1,5 pp do paper, e o
erro publicado está dentro do nosso intervalo de confiança de 95%. Nos outros 2 (Glass e Vehicle), nosso erro é
maior e o número do paper fica fora (Glass) ou no limite (Vehicle) do intervalo. São justamente os datasets
multiclasse e só numéricos, em que as diferenças de protocolo da seção 2 pesam mais. O CBA supera a classe
majoritária com folga em todos, exceto o German Credit (+2,0 pp, MCC 0,27).

| Dataset | IC 95% da acurácia (bootstrap) | Erro correspondente | Erro do paper dentro? |
|---|---|---|---|
| German Credit (0,05) | [69,3%; 74,7%] | [25,3%; 30,7%] | sim |
| Glass | [57,5%; 70,1%] | [29,9%; 42,5%] | **não** |
| Breast Cancer W. | [94,3%; 97,4%] | [2,6%; 5,7%] | sim |
| Heart Cleveland | [79,5%; 87,9%] | [12,1%; 20,5%] | sim |
| Vehicle | [62,4%; 68,4%] | [31,6%; 37,6%] | **não** (por 0,3 pp) |

## 2. Diferenças de protocolo em relação ao paper

A comparação é direta nos datasets, mas não no protocolo. Estas diferenças valem para os 5 e devem constar do
relatório ao citar a Tabela 1:

| | Paper (Liu, Hsu & Ma, 1998) | Esta leva |
|---|---|---|
| Validação | 10 dobras | 5 dobras estratificadas, seed 42 |
| `minsup` | 1% | 5% |
| `minconf` | 50% | 50% |
| Discretização | entropia (Fayyad & Irani), supervisionada, código do MLC++ | igual frequência, 3 faixas, não supervisionada |
| Tamanho das regras | sem limite explícito (teto de 80 000 regras candidatas) | antecedente de até 3 itens |
| Construção do classificador | M1 e M2 (a tabela não separa o erro por variante) | M1 |
| Ausentes | não descrito | linhas descartadas (seções 3.3 e 3.4) |

O `minsup` mais alto e a discretização não supervisionada são as diferenças mais prováveis para explicar Glass e
Vehicle: com 5%, classes pequenas quase não geram regras, e 3 faixas fixas podem não cair nos limites que separam as
classes.

## 3. Resultados por dataset

Matrizes de confusão OOF com linhas = classe real e colunas = classe prevista, na ordem indicada.

### 3.1 German Credit (UCI 144, linha `german`)

- **Dados:** 1000 instâncias, 20 atributos (7 numéricos discretizados + 13 categóricos nativos), 2 classes (`1` bom
  pagador 700, `2` mau pagador 300). Sem ausentes.
- **Pré-processamento:** o mesmo de outubro (`datasets/german_credit/README.md`): nenhum valor removido ou alterado.
  `existing_credits` e `people_liable` têm poucos valores distintos e ficam com menos de 3 faixas efetivas.
- **Licença:** CC BY 4.0, conferida em 22/10/2026.
- **Decisão:** a config original usa `min_support` 0,02, não 0,05. Para a leva ficar uniforme, criei
  `german_credit_semic.yaml`, idêntica exceto `min_support` 0,05, e rodei também a original para conferir a
  reprodutibilidade.

| Métrica | `min_support` 0,05 (leva) | `min_support` 0,02 (original) |
|---|---:|---:|
| Acurácia OOF | 0,7200 | 0,7250 |
| Acurácia balanceada | 0,6190 | 0,6264 |
| Macro-F1 | 0,6267 | 0,6348 |
| MCC | 0,2728 | 0,2881 |
| Recall de `2` (mau pagador) | 0,367 | 0,380 |
| Regras finais (média por dobra) | 77,2 | 124,8 |
| Erro / diferença do paper (26,5%) | 28,0% / +1,5 pp | 27,5% / +1,0 pp |

Matriz (`1`, `2`), `min_support` 0,05: `[[610, 90], [190, 110]]`. Com 0,02: `[[611, 89], [186, 114]]`, idêntica à de
22/10.

**Leitura:** perto do paper, mas o ganho sobre a majoritária é pequeno (+2,0 pp) e o recall da classe minoritária é
baixo (37%). O dataset tem sobreposição real entre as classes.

### 3.2 Glass Identification (UCI 42, linha `glass`)

- **Dados:** 214 instâncias, 9 atributos numéricos (índice de refração e 8 óxidos), 6 classes: `1` (70), `2` (76),
  `3` (17), `5` (13), `6` (9), `7` (29). O tipo 4 não existe no dataset. Sem ausentes.
- **Pré-processamento:** o Id foi **removido por vazamento**: é o número da linha, e as linhas estão ordenadas por
  classe. Há 1 par de linhas idênticas, mantido. `Ba` e `Fe` são zero na maioria das linhas e ficam com menos de 3
  faixas efetivas.
- **Licença:** CC BY 4.0, conferida na página da UCI em 05/11/2026.

| Acurácia | Acur. balanceada | Macro-F1 | MCC | IC 95% acurácia | Majoritária | Regras finais (média) |
|---:|---:|---:|---:|---|---:|---:|
| 0,6402 | 0,4401 | 0,4209 | 0,4960 | [0,575; 0,701] | 0,3551 | 33,2 |

Matriz (`1`, `2`, `3`, `5`, `6`, `7`):
```
[[56, 12, 0, 0, 2,  0],
 [15, 53, 2, 0, 3,  3],
 [ 9,  7, 1, 0, 0,  0],
 [ 3,  8, 0, 0, 0,  2],
 [ 0,  2, 1, 0, 2,  4],
 [ 0,  4, 0, 0, 0, 25]]
```

| Classe | Precisão | Recall | F1 |
|---|---:|---:|---:|
| 1 | 0,675 | 0,800 | 0,732 |
| 2 | 0,616 | 0,697 | 0,654 |
| 3 | 0,250 | 0,059 | 0,095 |
| 5 | — (nunca prevista) | 0,000 | 0,000 |
| 6 | 0,286 | 0,222 | 0,250 |
| 7 | 0,735 | 0,862 | 0,794 |

**Leitura:** é o maior desvio da leva (+8,6 pp). O CBA acerta bem as classes grandes (1, 2 e 7) e praticamente não
reconhece as pequenas: a classe 5 nunca é prevista e a 3 só uma vez. Com `min_support` 0,05 e ~171 linhas de treino,
uma regra precisa cobrir 9 casos da sua classe. A classe 6 tem ~7 casos por treino, então não pode gerar nenhuma
regra, e as classes 3 e 5 ficam no limite. O paper usou `minsup` 1% (~2 casos). A acurácia balanceada (44%) mostra
esse problema melhor que a acurácia.

### 3.3 Breast Cancer Wisconsin, Original (UCI 15, linha `breast-w`)

- **Dados:** 683 instâncias (de 699), 9 atributos citológicos em escala de 1 a 10, tratados como contínuos e
  discretizados. 2 classes: `2` benigno (444), `4` maligno (239).
- **Pré-processamento:** código da amostra removido (identificador). **16 linhas com `bare_nuclei` ausente
  descartadas**, sem imputação. Todas as ausências estão nesse atributo. `mitoses` e `normal_nucleoli` se concentram em
  1 e ficam com menos de 3 faixas efetivas.
- **Licença:** CC BY 4.0, conferida na página da UCI em 05/11/2026.
- **Dificuldade:** sem o código, 234 linhas repetem exatamente outra (sobretudo benignas com todos os atributos em 1),
  e 46 códigos de amostra aparecem mais de uma vez no arquivo bruto. As linhas foram mantidas e a CV é por linha,
  como no paper. Uma cópia pode cair no treino e outra no teste, o que tende a facilitar a tarefa. Não há linhas
  iguais com classes diferentes.

| Acurácia | Acur. balanceada | Macro-F1 | MCC | IC 95% acurácia | Majoritária | Recall de `4` | Regras finais (média) |
|---:|---:|---:|---:|---|---:|---:|---:|
| 0,9590 | 0,9607 | 0,9554 | 0,9116 | [0,943; 0,974] | 0,6501 | 0,967 | 15,4 |

Matriz (`2`, `4`): `[[424, 20], [8, 231]]`.

**Leitura:** praticamente igual ao paper (−0,1 pp). Erra mais para o lado seguro: 20 benignos previstos como
malignos contra 8 malignos previstos como benignos. A classe padrão foi `4` nas 5 dobras e decidiu 37% das predições
de teste, então o classificador funciona como "benigno se alguma regra confirmar, senão maligno".

### 3.4 Heart Disease, Cleveland (UCI 45, linha `cleve`)

- **Dados:** 297 instâncias (de 303), 13 atributos: 6 numéricos discretizados (`age`, `trestbps`, `chol`, `thalach`,
  `oldpeak`, `ca`) e 7 categóricos nativos (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `thal`). 2 classes:
  `ausente` (160) e `presente` (137).
- **Pré-processamento:** **6 linhas com `ca` ou `thal` ausente descartadas**, sem imputação. Alvo binário: `num` = 0
  vira `ausente` e `num` = 1 a 4 vira `presente`, como recomenda o `heart-disease.names` e como na linha `cleve` do
  paper (2 classes). Os códigos categóricos foram reescritos de "1.0" para "1", só no formato. `ca` fica com menos de
  3 faixas efetivas.
- **Licença:** CC BY 4.0, conferida na página da UCI em 05/11/2026.
- **Referência:** comparado com a linha **`cleve`** (16,7%), e não com a linha `heart` (18,5%), que é o Statlog Heart,
  outro dataset.

| Acurácia | Acur. balanceada | Macro-F1 | MCC | IC 95% acurácia | Majoritária | Recall de `presente` | Regras finais (média) |
|---:|---:|---:|---:|---|---:|---:|---:|
| 0,8384 | 0,8385 | 0,8377 | 0,6757 | [0,795; 0,879] | 0,5387 | 0,839 | 54,2 |

Matriz (`ausente`, `presente`): `[[134, 26], [22, 115]]`.

**Leitura:** ligeiramente melhor que o paper (−0,5 pp), dentro da incerteza. Os erros se dividem de forma equilibrada
entre as duas classes, e a classe padrão quase não é usada (3% das predições).

### 3.5 Statlog Vehicle Silhouettes (UCI 149, linha `vehicle`)

- **Dados:** 846 instâncias, 18 atributos numéricos de forma, discretizados. 4 classes equilibradas: `bus` (218),
  `opel` (212), `saab` (217), `van` (199). Sem ausentes nem linhas repetidas.
- **Pré-processamento:** nenhum valor removido. As 9 partes do arquivo bruto foram só concatenadas.
- **Licença:** CC BY 4.0, conferida na página da UCI em 05/11/2026.
- **946 contra 846 (investigado):** a página da UCI diz 946 instâncias, mas os arquivos têm 846. O próprio
  `vehicle.doc` explica: "Total no. = 946 [...] 100 examples are being kept by Strathclyde for validation. So StatLog
  partners will receive 846 examples." Os 100 exemplos nunca foram distribuídos, e o paper também usa 846. A
  diferença está só no metadado da página, não nos dados.

| Acurácia | Acur. balanceada | Macro-F1 | MCC | IC 95% acurácia | Majoritária | Regras finais (média) |
|---:|---:|---:|---:|---|---:|---:|
| 0,6548 | 0,6574 | 0,6328 | 0,5464 | [0,624; 0,684] | 0,2577 | 40,8 |

Matriz (`bus`, `opel`, `saab`, `van`):
```
[[214,  1,  0,   3],
 [ 22, 92, 61,  37],
 [ 22, 79, 77,  39],
 [ 14, 10,  4, 171]]
```

| Classe | Precisão | Recall | F1 |
|---|---:|---:|---:|
| bus | 0,787 | 0,982 | 0,873 |
| opel | 0,505 | 0,434 | 0,467 |
| saab | 0,542 | 0,355 | 0,429 |
| van | 0,684 | 0,859 | 0,762 |

**Leitura:** +3,2 pp do paper. Ônibus e vans são bem reconhecidos. A maior parte do erro está na confusão entre
`opel` e `saab` (61 + 79 casos), dois sedãs de silhueta parecida, que é a dificuldade conhecida desse dataset. Com
3 faixas fixas por atributo, diferenças finas de forma se perdem. A classe padrão decidiu 23% das predições.

## 4. Dificuldades e decisões relevantes

1. **`min_support` do German Credit:** o pedido falava em "mesmos parâmetros (0,05)", mas o German Credit tinha sido
   rodado com 0,02. Mantive a config original intacta e criei uma config da leva com 0,05; reporto as duas.
2. **Vazamento no Glass:** o Id está ordenado por classe e foi removido. Nos demais, os identificadores (código da
   amostra no Breast Cancer) também saíram.
3. **Ausentes:** descartados, nunca imputados: 16 linhas no Breast Cancer e 6 no Heart. O paper não informa como
   tratou ausentes, então nossas bases podem diferir das dele em algumas linhas.
4. **Heart: `cleve`, não `heart`:** a linha certa da tabela é `cleve`. O alvo foi binarizado (0 contra 1 a 4).
5. **Vehicle: 946 contra 846:** diferença explicada pela documentação original (seção 3.5).
6. **Classes raras com `minsup` 5%:** é o principal limite da leva (Glass). Um estudo com `min_support` menor, mais
   perto do 1% do paper, é o próximo passo natural, mas fica para a Fase 2 (estudo controlado de limiares) e não foi
   feito aqui, para manter a leva com um único conjunto de parâmetros escolhido a priori.
7. **Linhas repetidas no Breast Cancer:** mantidas, por fidelidade ao dataset e ao paper. Isso pode inflar um pouco
   a acurácia (seção 3.3).

## 5. Reprodutibilidade

| Dataset | Execução (`experimentos/resultados/`) | Commit base | SHA-256 do CSV |
|---|---|---|---|
| German Credit (0,05) | `german_credit_discretizado_row_m1_20261105T115015848191Z_d9be4f` | `c5af120` | `8f09f11a…a3b69b` |
| German Credit (0,02) | `german_credit_discretizado_row_m1_20261105T115032052079Z_a5ff17` | `6e799c9` | `8f09f11a…a3b69b` |
| Glass | `glass_discretizado_row_m1_20261105T114754287007Z_006dae` | `36dda6d` | `930d7ff1…410d2c` |
| Breast Cancer W. | `breast_cancer_wisconsin_discretizado_row_m1_20261105T114929084783Z_9794ab` | `bd73adc` | `756fe407…a1720f` |
| Heart Cleveland | `heart_cleveland_discretizado_row_m1_20261105T114940187807Z_aec6bc` | `7cc5be9` | `79f0f94a…d1e982` |
| Vehicle | `vehicle_discretizado_row_m1_20261105T114958636640Z_e48131` | `3ca546c` | `f87543f6…34a44f` |

Todas com árvore limpa e auditoria `verify` APROVADA. O commit base é o anterior ao commit que adiciona o dataset: os
arquivos do dataset ainda não estavam versionados no momento da execução, e o SHA-256 do CSV garante qual versão foi
usada. As pastas de execução não são versionadas; as linhas correspondentes estão em
`experimentos/resultados/resumo.csv`.

Comandos (da raiz do projeto):
```
python -m experimentos.runner --config experimentos/configs/german_credit_semic.yaml
python -m experimentos.runner --config experimentos/configs/german_credit.yaml
python -m experimentos.runner --config experimentos/configs/glass.yaml
python -m experimentos.runner --config experimentos/configs/breast_cancer_wisconsin.yaml
python -m experimentos.runner --config experimentos/configs/heart_cleveland.yaml
python -m experimentos.runner --config experimentos/configs/vehicle.yaml
python -m experimentos.auditoria verify --run experimentos/resultados/<run_id>
```

Proveniência e decisões de cada dataset: `datasets/<dataset>/README.md`. Os 4 novos são da UCI, com licença CC BY 4.0
(atribuição obrigatória), DOIs: Glass 10.24432/C5WW2P; Breast Cancer 10.24432/C5HP4Z; Heart Disease 10.24432/C52P4X;
Vehicle 10.24432/C5HG6N.

**Referência:** LIU, B.; HSU, W.; MA, Y. Integrating Classification and Association Rule Mining. In: *Proceedings of
the Fourth International Conference on Knowledge Discovery and Data Mining (KDD-98)*. AAAI Press, 1998. p. 80–86.
Tabela 1 (cópia em `docs/00-Integrating Classification and Association Rule Mining.pdf`).
