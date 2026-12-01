# Explicação do código do projeto (todos os arquivos `.py` versionados)

Documentação técnica de apoio ao Relatório Parcial do PIBIC, item "2) Detalhes do código implementado (Explicar cada
arquivo .py do GitHub)". Cobre **todos** os 43 arquivos `.py` rastreados pelo git na branch `Baseline` (conferido com
`git ls-files '*.py'`):

| Parte | Pasta | Arquivos | Papel |
|---|---|---:|---|
| 1 | `fase2_implementacao/` | 9 | o motor: implementação própria do CBA, feita do zero |
| 2 | `experimentos/` | 9 | execução, validação, auditoria e reprodutibilidade dos experimentos |
| 3 | `tests/` e `tests/_reference/` | 19 + 3 | suíte de testes automatizados (`pytest`) |
| 4 | `datasets/*/preparar_csv.py` | 6 | conversão dos arquivos brutos da UCI para os CSVs lidos pelo runner |

A Parte 4 não estava na lista inicial, mas são arquivos `.py` versionados e entram para a cobertura ficar completa.
Ficam fora do git, e portanto deste documento, `.venv/`, `__pycache__/`, `.idea/` e os artefatos de execução em
`experimentos/resultados/<run_id>/`.

Convenções usadas no texto: "CAR" é *Class Association Rule* (regra cujo consequente é uma classe); "OOF"
(*out-of-fold*) é a predição de cada linha feita pelo modelo da dobra em que ela estava no teste; "A01" a "A12" são os
achados do Relatório 02 (revisão técnica do orientador), que o código cita nos comentários.

---

# Parte 1 — `fase2_implementacao/` (o motor)

## Visão geral

O motor implementa o CBA de Liu, Hsu e Ma (1998) em duas etapas: **CBA-RG** (geração das CARs a partir de itemsets
frequentes minerados pelo Apriori) e **CBA-CB** na variante **M1** (ordenação das CARs por precedência, seleção por
cobertura do banco de dados e corte no prefixo de menor erro total). Os módulos não leem arquivos, não fazem validação
cruzada e não conhecem nenhum dataset: recebem `DataFrame`s ou listas de transações e devolvem estruturas Python. Toda
a parte de experimento fica em `experimentos/`.

Fluxo de dados dentro do motor, para uma dobra de treino:

```
 DataFrame de treino (valores brutos)
        │
        ▼
 discretization.py ── EqualFrequencyDiscretizer.fit_transform      (usado hoje: quantis, 3 faixas)
 discretization_mdl.py ── MDLDiscretizer.fit_transform(X, y)       (alternativa: entropia/MDL, opcional)
        │  colunas contínuas viram "bin0", "bin1", ...
        ▼
 association_rules.py ── dataframe_to_transactions                  (cada linha → frozenset de itens (coluna, valor))
        │
        ▼
 cba.py ── generate_cars  (CBA-RG)
        │    ├── apriori.py ── apriori_frequent_itemset_counts       (itemsets frequentes, contagens inteiras)
        │    └── pruning.py ── pessimistic_error_rate                (só se prune=True; desligado na baseline)
        ▼
 lista de CARs (Rule)
        │
        ▼
 cba.py ── build_classifier_m1  (CBA-CB M1)
        │    └── sort_fn = sort_cars_by_precedence                   (critério clássico)
        │        ou cba_qs.sort_cars_by_score                        (extensão CBA-QS, congelada)
        ▼
 Classifier (lista de decisão + classe padrão)  ──►  predict / predict_with_rule no teste
```

`fp_growth.py` não aparece no fluxo: é um minerador alternativo, usado só em testes e no benchmark (ver 1.5).

Ordem de dependência dos módulos (quem importa quem): `association_rules` não depende de ninguém; `apriori` e
`fp_growth` dependem de `association_rules`; `pruning` é independente; `cba` depende de `apriori`,
`association_rules` e `pruning`; `cba_qs` depende de `cba` e `association_rules`; os dois discretizadores dependem só
de `numpy`.

---

## 1.1 `fase2_implementacao/__init__.py`

**Para que serve.** Marca a pasta como pacote Python, o que permite `from fase2_implementacao.cba import ...`. Contém
só uma docstring descrevendo o pacote; não exporta nada.

**Observação.** A docstring menciona as variantes "M1/M2" do CBA-CB, mas só a **M1** está implementada. A M2 é
trabalho futuro (ver `cba.py`).

---

## 1.2 `fase2_implementacao/association_rules.py`

**Para que serve.** Define a representação de dados de todo o motor e as métricas básicas de regras de associação.

**Representação.** Um *item* é uma tupla `(atributo, valor)`; uma *transação* e um *itemset* são `frozenset`s de
itens. Com isso, "a transação satisfaz o itemset" é simplesmente `itemset <= transação` (subconjunto). A classe é um
item como outro qualquer (por exemplo `("Species", "Iris-setosa")`); só o `cba.py` a trata de forma especial.

**Funções públicas.**

- `to_fraction(value, name)`: converte um limiar de configuração (`0.05`) numa `Fraction` exata com semântica decimal
  (`0.05` vira 5/100, não o `float` binário mais próximo). Rejeita booleanos, NaN e infinitos.
- `min_count_for(min_support, n)`: menor contagem inteira `c` com `c/n >= min_support`, calculada em aritmética
  racional (um teto exato). É o que transforma "suporte mínimo de 5%" em "pelo menos 12 transações" sem erro de
  arredondamento.
- `support(itemset, transactions)`: fração das transações que contêm o itemset. O itemset vazio tem suporte 1.
- `confidence(antecedente, consequente, transactions)`: `sup(X ∪ Y) / sup(X)`; devolve 0 se o antecedente não ocorre.
- `lift(antecedente, consequente, transactions)`: `conf(X ⇒ Y) / sup(Y)`; devolve 0 se o consequente não ocorre.
- `dataframe_to_transactions(df, class_column)`: codificação transacional **do treino**, com a coluna de classe.
- `dataframe_to_feature_transactions(df, class_column=None)`: codificação **do teste**, só com os preditores.

**Conexões.** `apriori.py`, `fp_growth.py` e `cba.py` importam os tipos e `min_count_for`/`to_fraction`;
`cba_qs.py` usa `support`; o runner usa as duas funções de codificação. `support`, `confidence` e `lift` (em `float`)
são usadas pelos testes e pelo CBA-QS, mas não pelo caminho principal: o CBA-RG trabalha com contagens inteiras.

**Decisões de design não óbvias.**

1. **Separação treino/teste na codificação** (achados A04/A11): a transação de teste nunca contém a classe verdadeira.
   Por construção, embaralhar ou trocar os rótulos de teste não muda nenhuma predição (há um teste para isso em
   `test_runner.py`).
2. **Ausentes são rejeitados** (A09): um `NaN` levanta `ValueError` em vez de virar o item textual `"nan"`.
3. **Tipos misturados são rejeitados** (A09): uma coluna com o inteiro `1` e a string `"1"` geraria o mesmo item
   `"1"` para valores diferentes.
4. **Conversão coluna a coluna**, não linha a linha: com `iterrows`, o pandas promove inteiros a `float` em bases de
   tipos mistos, e o mesmo valor viraria `"45"` no treino e `"45.0"` no teste.
5. Os valores viram `str` para serem hasheáveis e comparáveis de forma estável, o que garante uma ordem canônica dos
   itens no Apriori.

---

## 1.3 `fase2_implementacao/apriori.py`

**Para que serve.** Minera os itemsets frequentes, a primeira metade do CBA-RG. É o minerador **usado pelo pipeline
principal hoje** (`cba.generate_cars` chama `apriori_frequent_itemset_counts`). O módulo não sabe o que é classe:
minera itemsets genéricos.

**Funções públicas.**

- `apriori_frequent_itemset_counts(transactions, min_support, max_length=None)`: o núcleo. Devolve três coisas:
  `counts` (itemset → número de transações que o contêm, para **todos** os itemsets frequentes de todos os tamanhos),
  `order` (itemset → ordem de geração) e `n` (número de transações).
- `apriori_frequent_itemsets(...)`: invólucro que devolve suportes relativos (`contagem/n`) em vez de contagens; é a
  interface usada nos testes e no benchmark.

**Lógica.**

1. **Nível 1:** percorre as transações uma vez e monta, para cada item, uma máscara de bits (*tidset* vertical): o
   bit `i` vale 1 se a transação `i` contém o item. A contagem é o número de bits ligados (`bit_count()`). Itens com
   contagem `>= min_count` são frequentes.
2. **Nível k:** `_generate_candidates` faz a **junção** clássica (dois itemsets de tamanho k−1 que compartilham os
   primeiros k−2 itens, em ordem canônica, geram um candidato de tamanho k) e a **poda por *downward closure***
   (`_all_subsets_frequent`: se algum subconjunto de tamanho k−1 não é frequente, o candidato é descartado sem
   contagem).
3. **Contagem vertical:** a máscara do candidato é o `AND` da máscara do subconjunto de tamanho k−1 (já calculada no
   nível anterior) com a máscara do item restante. Não há nova varredura das transações.
4. Para quando nenhum candidato passa no suporte ou quando `max_length` é atingido.

**Conexões.** Chamado por `cba.generate_cars`; também por `experimentos/comparar_pyarc.py` (para listar todos os
*ruleitems*) e por `experimentos/benchmark_mineracao.py`.

**Decisões de design não óbvias.**

1. **Contagens inteiras e limiar exato** (A10): o limiar vira uma contagem mínima por `min_count_for`, e a comparação
   é entre inteiros. Assim, um itemset com suporte exatamente igual ao limiar nunca é perdido por erro de `float`.
2. **Ordem de geração:** cada itemset recebe um índice crescente na ordem em que foi confirmado frequente (todos os de
   tamanho 1 em ordem canônica, depois os de tamanho 2, e assim por diante). O CBA usa essa ordem como último critério
   de desempate na precedência das regras, como no artigo. É por isso que o Apriori, e não o FP-Growth, alimenta o
   CBA-RG.
3. **Atalho de atributos conflitantes:** dois itens do mesmo atributo (por exemplo `cor=azul` e `cor=verde`) nunca
   coexistem numa transação, então o candidato que os contém é descartado sem contagem. O resultado é idêntico; só
   economiza tempo.
4. **Todos os itemsets frequentes são devolvidos**, não só os maximais: o CBA-RG precisa da contagem do antecedente
   sozinho para calcular a confiança, e ela sempre está no dicionário por *downward closure*.
5. A versão anterior às otimizações (contagem por varredura, sem máscaras) está congelada em
   `tests/_reference/apriori_reference.py`; `tests/test_optimizations.py` garante que as duas produzem exatamente os
   mesmos itemsets, suportes e ordem de geração.

---

## 1.4 `fase2_implementacao/fp_growth.py`

**Para que serve.** Implementação própria do FP-Growth (Han, Pei e Yin, 2000), alternativa ao Apriori que não gera
candidatos: comprime as transações numa árvore de prefixos (FP-Tree) e extrai os itemsets frequentes recursivamente.

**Situação no pipeline: não é usado.** Conferido no código: `cba.generate_cars` importa só `apriori`; o runner não
importa `fp_growth`. O FP-Growth aparece apenas em `tests/test_fp_growth.py`, em `tests/test_optimizations.py` e em
`experimentos/benchmark_mineracao.py`.

**Por que existe.** Para comparar o custo computacional dos dois mineradores sobre as mesmas transações (as duas
funções têm a mesma interface, itemset → suporte) e como **verificação cruzada**: dois algoritmos diferentes para o
mesmo problema precisam encontrar exatamente os mesmos itemsets com os mesmos suportes.

**Por que não substitui o Apriori no CBA-RG.** A mineração é recursiva por sufixo, não nível a nível, então o módulo
**não produz a ordem de geração** que o CBA usa como desempate final da precedência. Trocar o minerador exigiria
definir outro critério de desempate.

**Estrutura.**

- `_FPNode`: nó da árvore (item, contagem, pai, filhos e `node_link`, a lista encadeada de nós do mesmo item).
- `fp_growth_frequent_itemsets(transactions, min_support, max_length=None)`: função pública.
- `_count_items`, `_build_tree`, `_mine`: contagem de itens, construção da árvore (itens ordenados por frequência
  decrescente, para maximizar prefixos compartilhados) e o passo recursivo sobre as bases de padrões condicionais.

**Decisões de design.** Os caminhos condicionais entram uma vez, com peso igual à contagem do nó, em vez de serem
replicados (mesmas contagens, menos memória). Empates de frequência são resolvidos pelo próprio item, para a
mineração ser determinística. A versão anterior está congelada em `tests/_reference/fp_growth_reference.py`.

---

## 1.5 `fase2_implementacao/cba.py` (o arquivo central do motor)

**Para que serve.** Implementa as duas etapas do CBA: **CBA-RG** (`generate_cars`) e **CBA-CB M1**
(`build_classifier_m1`), mais as estruturas de dados da regra e do classificador.

**Estruturas de dados.**

- `Rule` (dataclass imutável): uma CAR. Guarda as **contagens inteiras** de origem (`joint_count`: transações com
  antecedente e classe; `antecedent_count`: transações com o antecedente; `n_transactions`) e a `generation_order`.
  Suporte e confiança são propriedades derivadas, em duas formas: `float` (`support`, `confidence`, para exibição) e
  `Fraction` exata (`support_fraction`, `confidence_fraction`, para comparação). `matches(t)` testa se a transação
  satisfaz o antecedente; `len(rule)` é o número de condições.
- `PrefixRecord`: uma linha do histórico de erro do M1 (após a k-ésima regra selecionada: erros acumulados das
  regras, casos não cobertos, classe padrão desses casos, erros da classe padrão e erro total).
- `Classifier`: o classificador final. Contém a lista ordenada de regras, a classe padrão, o histórico do M1
  (`m1_history`) e o tamanho do prefixo escolhido. `predict_with_rule(t)` devolve a classe e o índice da regra
  acionada (`None` quando decide a classe padrão); `predict` e `predict_many` são atalhos.

**CBA-RG: `generate_cars(transactions, class_attribute, min_support, min_confidence, max_antecedent_length=None,
prune=False, prune_cf=0.25)`.**

1. Valida os parâmetros e converte os limiares para frações exatas.
2. Chama `apriori_frequent_itemset_counts` com tamanho máximo `max_antecedent_length + 1` (o item de classe ocupa uma
   posição).
3. Percorre os itemsets frequentes e considera *ruleitems* os que têm **exatamente um item de classe** e pelo menos
   uma condição.
4. **Um consequente por antecedente** (A02): entre os *ruleitems* com o mesmo antecedente, fica só o de maior
   contagem conjunta (equivale à maior confiança, porque o denominador é o mesmo). É a "regra possível" (PR) do
   artigo.
5. A PR só vira CAR se sua confiança, como fração exata, for `>= min_confidence`.
6. Ordena as CARs pela ordem de geração e, se `prune=True`, aplica a poda pessimista.

**Poda: `prune_cars_pessimistic(cars, counts, n, cf)`.** Implementa o `pruneRules` do artigo (opcional e **desligado
na baseline**). Uma regra é podada se sua taxa de erro pessimista for estritamente maior que a de alguma versão com
uma condição a menos (mesmo consequente). Para regras de uma condição, a comparação é com a regra de antecedente
vazio (prevalência da classe no treino). Empates não podam. As contagens necessárias existem por *downward closure*.

**Precedência: `sort_cars_by_precedence(cars)`.** Critério clássico do artigo: maior confiança; empate, maior suporte;
empate, gerada antes. Usa as frações exatas: 2/6 e 3/9 empatam em confiança (os `float`s diferem), e a segunda vence
pelo suporte maior.

**`majority_class(labels)`.** Classe mais frequente; empate resolvido por ordem alfabética, para ser determinístico.

**CBA-CB M1: `build_classifier_m1(cars, transactions, labels, class_attribute, sort_fn=sort_cars_by_precedence)`.**
Implementa a Figura 2 do artigo:

1. Ordena as CARs com `sort_fn`.
2. Para cada regra, em ordem, pega os casos de treino **ainda não cobertos** que satisfazem o antecedente. Se a regra
   não acerta nenhum deles, é ignorada. Se acerta pelo menos um, entra na lista e **todos** esses casos (certos e
   errados) saem do conjunto não coberto.
3. Após cada regra selecionada registra um `PrefixRecord`: erros acumulados das regras, classe padrão (maioria dos
   casos restantes), erros dessa classe padrão e o **erro total** (soma dos dois).
4. Ao final, escolhe o **primeiro prefixo de menor erro total** (A01), descarta as regras seguintes e usa a classe
   padrão registrada nesse prefixo (e não a do último).

**Conexões.** Chamado pelo runner (`run_fold`), por `comparar_pyarc.py` e pelos testes. `cba_qs.py` reaproveita
`build_classifier_m1` trocando só o `sort_fn`.

**Decisões de design não óbvias (todas documentadas no docstring do módulo).**

1. **Frações exatas em vez de `float`** em limiares e precedência (A10), para empates matemáticos não serem quebrados
   por arredondamento.
2. **Desempate determinístico** entre consequentes do mesmo antecedente com a mesma confiança: o artigo sorteia;
   aqui vence o rótulo alfabeticamente menor.
3. Se as regras cobrem todo o treino, não há casos residuais para escolher a classe padrão; usa-se a majoritária de
   todo o treino.
4. O prefixo vazio não concorre ao corte; sem nenhuma regra selecionada, o classificador é só a classe majoritária.
5. `sort_fn` é parâmetro para manter CBA-RG e CBA-CB desacoplados e permitir outros critérios de ordenação (CBA-QS)
   sem duplicar a lógica de cobertura.
6. O histórico completo do M1 fica guardado no classificador para o corte ser **auditável**: o runner o grava em
   `m1_history.json` e `experimentos/auditoria.py` o confere.
7. A **variante M2** do artigo (que poda e cobre ao mesmo tempo, mais eficiente) **não está implementada**.

---

## 1.6 `fase2_implementacao/pruning.py`

**Para que serve.** Calcula a **taxa de erro pessimista** usada pela poda opcional de condições do CBA-RG
(`cba.prune_cars_pessimistic`).

**Funções.**

- `pessimistic_error_rate(errors, n, cf=0.25)`: para uma regra que cobre `n` casos e erra `errors`, devolve o limite
  superior da probabilidade de erro ao nível de confiança `cf`, ou seja, o `p` tal que `P(Binomial(n, p) <= errors) =
  cf` (limite de Clopper–Pearson). Casos fechados: `errors = n` dá 1; `errors = 0` dá `1 − cf^(1/n)`. Nos demais,
  resolve por bisseção. O resultado é guardado em cache (`lru_cache`).
- `_binomial_cdf(e, n, p)`: função de distribuição binomial somada em escala logarítmica (via `lgamma`), para não
  estourar com `n` grande.

**Decisão de design.** O artigo do CBA cita o método do C4.5, mas **não dá a fórmula nem o nível de confiança**. A
escolha (limite exato de Clopper–Pearson com `cf = 0,25`, o padrão do C4.5) é do projeto e está documentada no
módulo. O C4.5 usa uma aproximação numérica do mesmo limite, então podem existir diferenças em poucos casos de
fronteira.

**Uso.** A poda é ligada por `prune: true` no YAML ou `--prune` no runner. Na baseline e na validação SEMIC ela está
**desligada**; foi usada no estudo de fidelidade ao artigo (`experimentos/fidelidade_paper.py`).

---

## 1.7 `fase2_implementacao/discretization.py` (discretização usada hoje)

**Para que serve.** Transforma atributos contínuos em faixas categóricas (`bin0`, `bin1`, ...), porque o CBA só
trabalha com pares atributo=valor. É a discretização **usada em todos os experimentos da baseline e da validação
SEMIC**: **igual frequência (quantis)**, com `n_bins = 3` (tercis) nas configurações atuais. Não usa a classe.

**Classe `EqualFrequencyDiscretizer(n_bins, columns)`.**

- `fit(df)`: calcula, só com o treino, os cortes internos de cada coluna listada (`edges_`) e o número efetivo de
  faixas (`n_effective_bins_`).
- `transform(df)`: aplica os cortes congelados e devolve uma cópia com as colunas contínuas trocadas por rótulos de
  faixa. As demais colunas passam inalteradas. Não precisa da coluna de classe.
- `fit_transform(df)`: as duas coisas em sequência.
- `describe(df=None)`: relatório para auditoria (cortes, convenção de fronteira, política de ausentes e, se `df` for
  dado, quantos exemplos caem em cada faixa). O runner grava isso em `discretization.json`.

**Lógica dos cortes (`_cut_points`).** Calcula os quantis com `np.quantile` (para 3 faixas, em 1/3 e 2/3) e reposiciona
cada corte num "vão" entre dois valores **distintos** observados no treino; cortes que caem no mesmo vão se fundem.

**Decisões de design não óbvias.**

1. **Cortes degenerados** (A07): com muitos valores repetidos, dois quantis podem coincidir ou cair no mínimo e criar
   faixas vazias. Com o reposicionamento, valores iguais ficam sempre na mesma faixa, uma coluna constante tem uma
   faixa só, e toda faixa efetiva tem pelo menos um exemplo de treino. O número efetivo de faixas pode ser menor que
   `n_bins` (por exemplo `ca` no Heart, `Ba`/`Fe` no Glass, `mitoses` no Breast Cancer).
2. **Convenção de fronteira:** `bin_i = [corte_{i−1}, corte_i)`; um valor igual a um corte vai para a faixa de cima.
   Valores de teste fora do intervalo do treino caem na faixa extrema mais próxima.
3. **Ausentes rejeitados** (A03): `NaN` e `±inf` levantam `ValueError` com o nome da coluna, para uma ausência nunca
   ser confundida com um valor alto. Imputação, se houver, é feita fora da classe e só com o treino.
4. **Sem vazamento:** o `fit` é chamado uma vez por dobra, só com o treino. O docstring também registra por que **não**
   foi adotada uma discretização "separada por classe" (A04): ela precisaria conhecer a classe verdadeira do caso de
   teste antes de prever.

---

## 1.8 `fase2_implementacao/discretization_mdl.py` (alternativa supervisionada)

**Para que serve.** Discretização **supervisionada** por entropia com critério MDL (Fayyad e Irani, 1993), o método
usado pelo artigo original do CBA. É uma **alternativa opcional**: só é usada quando o YAML define
`discretization_method: mdl` (por exemplo `experimentos/configs/iris_paper.yaml`) ou com `--discretization mdl`. A
baseline e a validação SEMIC usam quantis.

**O que oferece a mais.** Escolhe os cortes olhando a classe, para separar o melhor possível as classes, e decide
sozinha quantas faixas cada atributo terá (o número não é parâmetro). Um atributo sem corte aceito vira uma faixa só,
o que significa que ele não discrimina as classes pelo critério MDL.

**Funções e classe.**

- `mdl_cut_points(values, labels)`: para um atributo, ordena os valores e, recursivamente (com uma pilha):
  1. avalia como candidatos os pontos médios entre valores distintos consecutivos;
  2. escolhe o corte que minimiza a entropia de classe ponderada das duas metades (empate: o menor corte);
  3. aceita o corte só se o ganho de informação superar o limiar MDL `(log2(N−1) + Δ) / N`;
  4. se aceito, repete em cada metade.
  Usa somas acumuladas por classe para avaliar todos os cortes de um intervalo de uma vez.
- `MDLDiscretizer(columns)`: mesma interface do discretizador por quantis, exceto que `fit(df, y)` recebe também os
  rótulos do treino. `transform` não usa o alvo.

**Decisões de design.** Os cortes são aprendidos com `X` e `y` do **treino** e congelados; a transformação é igual
para qualquer linha, sem acesso à classe. É a forma legítima de discretização supervisionada descrita no achado A04.
Convenções de fronteira e de ausentes são idênticas às do discretizador por quantis.

---

## 1.9 `fase2_implementacao/cba_qs.py` (extensão futura, congelada)

**Para que serve.** Implementa o **CBA-QS**, extensão própria do projeto prevista no plano de trabalho
(`docs/PIBIC___João_e_Fábio.pdf`, seção 5.3): troca o critério de precedência do CBA-CB por um escore multicritério

```
S(r) = w1·Q̃(r) + w2·Ĩ(r) + w3·C̃(r) − w4·L̃(r)
```

**Situação: congelado e fora da validação.** O código existe e roda (`cb_variant: cba_qs` no YAML ou `--cb-variant
cba_qs`), mas não foi validado e **não faz parte do classificador CBA clássico avaliado nos 5 datasets**. Deve ser
tratado como extensão futura (Fase 3 do plano).

**Termos do escore (escolhas documentadas no módulo, decididas com o autor).**

- `Q` (qualidade): **fator de certeza**, a confiança corrigida pela prevalência da classe (`certainty_factor`).
- `I` (interesse): **lift**, confiança dividida pela prevalência da classe.
- `C` (cobertura): suporte do antecedente.
- `L` (comprimento): número de condições, que entra com sinal negativo (favorece regras simples).
- Cada termo é **normalizado por min-max** entre as CARs do próprio treino; se todas têm o mesmo valor, recebem 0,5.
- Pesos padrão iguais, `(0,25; 0,25; 0,25; 0,25)` (`DEFAULT_WEIGHTS`), configuráveis por `cba_qs_weights` no YAML.

**Funções.** `certainty_factor`, `_min_max_normalize`, `score_cars` (calcula `S(r)` para cada CAR e devolve
`ScoredRule`), `sort_cars_by_score` (ordena por `S(r)` decrescente, desempate pela ordem de geração) e
`build_classifier_cba_qs` (chama `cba.build_classifier_m1` passando `sort_cars_by_score` como `sort_fn`).

**Decisão de design.** O CBA-QS **não duplica** nada do CBA: o CBA-RG é o mesmo e a cobertura/corte do M1 é a mesma
função. Só muda a ordem em que as regras são consideradas. Prevalências e normalização usam só o treino.

---

# Parte 2 — `experimentos/` (validação e reprodutibilidade)

## Visão geral

`experimentos/` contém tudo o que **usa** o motor: a leitura dos dados, a validação cruzada, as métricas, a gravação
dos artefatos, a auditoria e os estudos comparativos. O motor (`fase2_implementacao/`) nunca importa nada daqui.

Fluxo de uma execução, do CSV ao relatório de métricas:

```
 experimentos/configs/<dataset>.yaml
        │
        ▼
 runner.py ── main ── load_config / validate_config
        │
        ▼
 runner.run_experiment
   ├── lê o CSV (pandas)
   ├── particiona: stratified_kfold_indices (por linha)  ou  stratified_group_kfold_indices (por grupo)
   ├── para cada dobra: run_fold
   │      ├── discretiza (fase2: discretization / discretization_mdl), ajuste só no treino
   │      ├── codifica (fase2: association_rules)
   │      ├── CBA-RG (fase2: cba.generate_cars)
   │      ├── CBA-CB (fase2: cba.build_classifier_m1  ou  cba_qs.build_classifier_cba_qs)
   │      └── prediz o teste e calcula métricas da dobra (metricas.compute_metrics)
   ├── junta as predições OOF  ──►  metricas.compute_metrics (OOF e classe majoritária)
   └── incerteza: dispersão entre dobras + metricas.bootstrap_ci
        │
        ▼
 runner.write_results ──►  experimentos/resultados/<run_id>/  (9 artefatos)  +  linha em resumo.csv
        │
        ▼
 auditoria.py verify / history / trace   (relê só os artefatos e confere tudo)
 metricas.py --oof                       (recalcula as métricas a partir das predições)
```

Os estudos agregados usam o runner como biblioteca, rodando em memória, sem gravar em `resultados/`:

```
 gerar_relatorio.py ── run_experiment (Iris/Pokémon, 6 configurações × 11 seeds)
        ├── lê fidelidade_paper.json  ◄── fidelidade_paper.py ── run_experiment (variantes próximas ao artigo)
        └── lê comparacao_pyarc.json  ◄── comparar_pyarc.py ── motor + Docker ── pyarc_side.py (pyARC)
        ▼
 docs/relatorio_baseline/dados_baseline.json  +  relatorio_baseline.tex

 benchmark_mineracao.py ── apriori/fp_growth atuais × tests/_reference (versões congeladas)
```

---

## 2.1 `experimentos/__init__.py`

**Para que serve.** Marca a pasta como pacote, o que permite `python -m experimentos.runner`. Contém só a docstring,
que explica a separação entre `experimentos/` (execução), `tests/` (testes unitários) e `fase2_implementacao/`
(implementação pura).

---

## 2.2 `experimentos/runner.py` (o orquestrador)

**Para que serve.** É o ponto de entrada dos experimentos: lê um YAML, roda a validação cruzada completa do CBA sobre
o dataset e grava artefatos auditáveis. Todos os números da validação SEMIC saíram dele.

```
python -m experimentos.runner --config experimentos/configs/glass.yaml
```

### Configuração

- `load_config(path)`: lê o YAML, exige as chaves obrigatórias (`dataset_path`, `class_column`,
  `continuous_columns`, `min_support`, `min_confidence`, `k_folds`, `seed`) e preenche os padrões das opcionais:
  `discretizar` (true), `discretization_method` ("quantile"), `n_bins` (3), `prune` (false), `prune_cf` (0,25),
  `feature_columns` (todas, menos alvo, id e grupo), `positive_class`, `id_column`, `group_column`,
  `max_antecedent_length`, `cb_variant` ("m1"), `cba_qs_weights`.
- `validate_config(config)`: valida tipos e faixas **antes de qualquer treino** (por exemplo, `min_support` em
  (0, 1], `k_folds >= 2`, `seed` inteiro, `cb_variant` em {m1, cba_qs}). Também impede que o alvo, o id ou o grupo
  sejam usados como preditores, e normaliza `positive_class` para `str`, como o alvo (A09). Com isso o `true` do YAML
  vira `"True"`, igual ao rótulo de uma coluna booleana.

### Particionamento (implementação própria, sem scikit-learn)

- `stratified_kfold_indices(labels, k, seed)`: validação cruzada estratificada **por linha**. Agrupa os índices por
  classe, embaralha cada grupo com a semente e distribui em rodízio com um **ponteiro contínuo entre classes** (o
  resto de uma classe continua de onde a anterior parou). Cada classe fica equilibrada entre as dobras (±1) e o
  tamanho total também (±1), sem acumular sobras nas primeiras dobras (A06). Rejeita `k` maior que a menor classe.
- `stratified_group_kfold_indices(labels, groups, k, seed)`: validação cruzada **por grupo** (A05): nenhum grupo
  aparece em treino e teste da mesma dobra. Algoritmo guloso: grupos maiores primeiro, cada um vai para a dobra cuja
  distribuição de classes menos se afasta da distribuição alvo. Usada no Pokémon (`group_column: "#"`, a espécie);
  os datasets da validação SEMIC usam divisão por linha.

### Execução de uma dobra: `run_fold(train_df, test_df, config)`

1. **Discretização**, se ligada: cria `EqualFrequencyDiscretizer` (padrão) ou `MDLDiscretizer`, faz `fit_transform`
   **só no treino** e `transform` no teste. Sem discretização, cada valor bruto vira um item.
2. **Codificação:** treino com a classe (`dataframe_to_transactions`); teste **sem** a classe
   (`dataframe_to_feature_transactions`).
3. **CBA-RG:** `generate_cars` com os limiares do config.
4. **CBA-CB:** `build_classifier_m1` (padrão) ou `build_classifier_cba_qs`.
5. **Inferência:** para cada caso de teste, `predict_with_rule` (classe e regra acionada).
6. **Medidas da dobra:** métricas (`compute_metrics`), tempo de cada etapa, nº de CARs candidatas e de regras finais,
   comprimento médio do antecedente, uso da classe padrão, classe majoritária do treino (para a baseline trivial) e
   recall da classe positiva.

### Execução completa: `run_experiment(config)`

1. Lê o CSV e confere colunas, alvo sem ausentes e `positive_class` existente.
2. Gera as dobras (por linha ou por grupo).
3. Roda `run_fold` em cada dobra e monta as **predições OOF**: uma linha por caso, com dobra, classe real, prevista,
   regra acionada e se a classe padrão foi usada.
4. Confere que **cada linha aparece exatamente uma vez** num teste (senão, `RuntimeError`).
5. Calcula as métricas OOF e as da **baseline da classe majoritária** (prever a majoritária do treino de cada dobra).
6. Calcula a incerteza em duas formas separadas (A11): a **dispersão entre dobras** (média, desvio, mínimo, máximo) e
   o **intervalo de confiança de 95% por bootstrap** das métricas OOF (1000 reamostragens, por grupo quando houver).
7. Devolve `summary` (resumo) e `artifacts` (partições, cortes, regras, histórico do M1, OOF, métricas).

Funções auxiliares de artefatos: `_rules_artifact` (cada CAR candidata da dobra com posição na precedência e
**status**: `final`, `selected_then_cut_by_m1` ou `not_selected_by_coverage`) e `_history_artifact` (o histórico de
erro de cada prefixo do M1, marcando o escolhido).

### Gravação e proveniência: `write_results(run, dataset_name)`

Cria `experimentos/resultados/<run_id>/` (o `run_id` junta dataset, discretização, divisão, variante, data/hora com
microssegundos e um sufixo aleatório; o diretório **nunca** é sobrescrito) e grava:

| Arquivo | Conteúdo |
|---|---|
| `config.json` | configuração normalizada, seed, commit do git, branch, se a árvore estava suja, **SHA-256 do CSV**, versões, linha de comando |
| `environment.txt` | todos os pacotes instalados (equivalente ao `pip freeze`) |
| `partitions.json` | linhas de teste de cada dobra e contagem de classes |
| `discretization.json` | cortes e ocupação das faixas por dobra |
| `rules.json` | todas as CARs candidatas por dobra, com status e posições |
| `m1_history.json` | histórico de erro do M1 por dobra |
| `oof_predictions.csv` | uma predição por linha do dataset |
| `metrics.json` | métricas OOF, da majoritária e por dobra |
| `summary.json` | resumo completo |

Também acrescenta uma linha em `experimentos/resultados/resumo.csv`, o único arquivo de resultados versionado.
`migrate_summary_header` atualiza o cabeçalho de arquivos antigos, acrescentando colunas novas no fim sem deslocar as
antigas. Funções de proveniência: `dependency_versions`, `environment_snapshot`, `_git` e `file_sha256`.

### Linha de comando: `main(argv)`

Opções que sobrescrevem o YAML: `--sem-discretizar`, `--discretization {quantile,mdl}`, `--prune`,
`--cb-variant {m1,cba_qs}` e `--split {group,row}`. Imprime o resumo no terminal (acurácia, métricas OOF, majoritária,
intervalos, regras, uso da classe padrão, matriz de confusão, tempo e pasta dos artefatos). Força UTF-8 no terminal
para acentos não saírem corrompidos no Windows.

### Decisões de design não óbvias

1. **Nada do teste entra no treino:** discretização ajustada por dobra, classe ausente das transações de teste,
   identificador e grupo proibidos como preditores.
2. **Métricas OOF** em vez de só a média das acurácias por dobra: todas as predições são juntadas e as métricas são
   calculadas uma vez sobre o dataset inteiro, o que permite recalcular tudo a partir do `oof_predictions.csv`.
3. **Baseline trivial sempre reportada:** a classe majoritária, para mostrar se o CBA aprendeu algo.
4. **Reprodutibilidade:** commit e hash do CSV gravados; se a árvore do git tinha mudanças não commitadas em arquivos
   rastreados, isso fica registrado (`git_dirty`).

---

## 2.3 `experimentos/metricas.py`

**Para que serve.** Calcula as métricas de classificação a partir só de `(y_true, y_pred)`, sem scikit-learn. Por
depender só das predições, permite recalcular as métricas de uma execução a partir do `oof_predictions.csv` (A11).

**Funções.**

- `confusion_matrix(y_true, y_pred, labels)`: `m[i][j]` = casos da classe real `i` previstos como `j`.
- `compute_metrics(y_true, y_pred, labels=None)`: devolve
  - **acurácia** (acertos/N);
  - **acurácia balanceada** (média do recall das classes presentes);
  - **macro-F1** (média simples do F1 por classe; F1 = 0 quando precisão e recall são nulos ou indefinidos);
  - **MCC** multiclasse (forma de Gorodkin; 0 quando o denominador é nulo, como num classificador que prevê uma
    classe só);
  - precisão, recall, F1 e suporte **por classe**;
  - a matriz de confusão com os rótulos.
- `METRIC_KEYS`: as quatro métricas resumidas.
- `bootstrap_ci(y_true, y_pred, units, labels, reps=1000, seed=0, level=0.95)`: intervalo de confiança percentílico.
  Reamostra **unidades** com reposição: linhas ou, quando existem, grupos inteiros, para não tratar como independentes
  linhas da mesma espécie.
- `read_oof(path)` e `main`: uso pela linha de comando,
  `python -m experimentos.metricas --oof experimentos/resultados/<run_id>/oof_predictions.csv`.

**Conexões.** Usado pelo runner, pela auditoria, por `comparar_pyarc.py` e pelos testes.

---

## 2.4 `experimentos/auditoria.py`

**Para que serve.** Audita uma execução **usando só os artefatos gravados** e o CSV original, sem chamar o CBA, o
Apriori nem o discretizador. É o critério de aceite do Relatório 02: explicar uma predição do registro bruto até a
classe, mostrar o corte do M1 e reproduzir as métricas.

```
python -m experimentos.auditoria verify  --run experimentos/resultados/<run_id>
python -m experimentos.auditoria history --run <dir> --fold 0
python -m experimentos.auditoria trace   --run <dir> --row 17
```

**Estrutura.**

- Classe `Run`: carrega `config.json`, `summary.json`, `rules.json`, `m1_history.json`, `discretization.json`,
  `partitions.json`, `oof_predictions.csv` e o CSV do dataset. Métodos: `items_for_row` (refaz os itens que o
  classificador viu para uma linha, aplicando os cortes salvos da dobra), `final_rules` (as regras finais da dobra em
  ordem) e `reconstruct` (refaz a predição: primeira regra final cujo antecedente está contido nos itens; senão, a
  classe padrão).
- `verify(run)`: confere que (1) cada linha tem exatamente uma predição OOF; (2) **todas** as predições reconstruídas
  dos artefatos coincidem com as gravadas, inclusive a regra acionada; (3) as quatro métricas e a matriz de confusão
  recalculadas batem com o resumo; (4) em cada dobra, o prefixo escolhido pelo M1 é o primeiro de erro total mínimo.
  Imprime `APROVADO` ou `REPROVADO` e devolve o código de saída correspondente.
- `show_history(run, fold)`: tabela do histórico de erro do M1 de uma dobra, marcando o prefixo escolhido.
- `trace(run, row_id)`: rastreia uma linha: valores brutos → itens (com os cortes da dobra) → regras candidatas
  compatíveis em ordem de precedência → regra acionada ou classe padrão. Mostra também se alguma regra compatível foi
  cortada pelo M1 e o que ela teria decidido.

**Decisão de design.** A auditoria é independente do motor de propósito: se o motor tivesse um defeito, refazer a
predição com o próprio motor reproduziria o defeito. Ela usa só `metricas.compute_metrics`, que também é verificável à
mão.

---

## 2.5 `experimentos/gerar_relatorio.py`

**Para que serve.** Gera os dados e o arquivo LaTeX do relatório da baseline (`docs/relatorio_baseline/`) a partir de
execuções em memória sobre **Iris e Pokémon**. Não grava nada em `resultados/` nem no `resumo.csv`.

```
python -m experimentos.gerar_relatorio              # baseline atual
python -m experimentos.gerar_relatorio --com-antigo # + o código anterior (commit fdc8cb6)
```

**Protocolo.** Seis configurações (`CONFIGS`): Iris com e sem discretização; Pokémon com e sem discretização, cada um
com divisão por espécie e por linha. Para cada uma, roda a seed principal 42 (com detalhes: dobras, partições, cortes,
histórico do M1, regras finais) e uma varredura de 10 seeds (0 a 9) para medir a variabilidade.

**Funções.**

- `build_config`, `compact` (reduz um resultado aos números que vão para o relatório) e `run_all` (roda tudo).
- `run_old`: cria um `git worktree` temporário no commit `fdc8cb6` (antes das correções do Relatório 02), roda o
  código antigo nas mesmas configurações e remove o worktree. Serve para a tabela "código anterior versus baseline
  corrigida".
- Formatação LaTeX: `esc` (escapa caracteres especiais), `pct`/`num`/`ms` (números com vírgula decimal e
  arredondamento convencional, meio para cima) e `table` (monta um ambiente `table`).
- `build_tables`: gera as tabelas principais (resultado de cada configuração, matrizes de confusão, varredura de
  seeds, espécie contra linha pareado por seed, código antigo contra novo, dobras do Pokémon, cortes de
  discretização, histórico do M1 e regras finais). No fim, acrescenta as tabelas de `build_pyarc_tables` e
  `build_fidelidade_tables`.
- `build_fidelidade_tables` e `build_pyarc_tables`: **não rodam nada**; leem `fidelidade_paper.json` e
  `comparacao_pyarc.json`, que precisam ter sido gerados antes pelos scripts das seções 2.7 e 2.8 (se faltarem, o
  script avisa qual rodar).
- `montar_relatorio(tables)`: lê o modelo `experimentos/relatorio_template.tex`, troca cada marcador
  `\input{tabelas/<rótulo>}` pela tabela correspondente e grava `relatorio_baseline.tex` como um arquivo único,
  pronto para o Overleaf. Falha se o modelo pedir uma tabela inexistente.
- `main`: roda tudo e grava `dados_baseline.json` e o `.tex`.

**Observação.** Este gerador cobre o relatório da baseline (Iris e Pokémon). A validação SEMIC dos 5 datasets
(`docs/VALIDACAO_SEMIC_5_Datasets.md`) foi feita com o runner diretamente, sem passar por ele.

---

## 2.6 `experimentos/benchmark_mineracao.py`

**Para que serve.** Mede se as otimizações do Apriori e do FP-Growth (Estágio 5, achado A12) realmente aceleraram a
mineração, **sem mudar o resultado**.

**Como.** Para Pokémon (discretizado e bruto) e Iris (discretizado), monta as transações e compara a versão
**congelada anterior** (`tests/_reference/`) com a atual, para cada minerador. `compare` roda as duas 5 vezes
alternadas (para dividir igualmente efeitos de cache e CPU), **verifica que os resultados são idênticos** antes de
reportar qualquer tempo e imprime as medianas e o fator de aceleração. A saída foi registrada em
`docs/relatorio_baseline/benchmark_mineracao.txt`.

---

## 2.7 `experimentos/fidelidade_paper.py`

**Para que serve.** Mede quanto cada diferença entre a baseline e as condições do artigo do CBA afeta o resultado,
**uma diferença de cada vez**. Grava `docs/relatorio_baseline/fidelidade_paper.json`.

**Referência.** Linha `iris` da Tabela 1 do artigo (`PAPER_IRIS`): erro 7,1%, 72 CARs sem poda, 23 com poda, 5 regras
no classificador, com `minsup` 1%, `minconf` 50%, discretização por entropia e 10 dobras.

**Variantes comparadas** (Iris, 10 dobras, seeds 0 a 9): baseline atual (quantis, `minsup` 5%, antecedente até 3);
troca só a discretização (MDL); MDL + `minsup` 1%; condições do artigo (MDL, 1%, sem limite de antecedente); artigo +
poda pessimista (prCARs); quantis com 1% e sem limite (isola o efeito da discretização). No **Pokémon** roda as mesmas
variantes como checagem de **sensibilidade**, porque não há número publicado para comparar.

**Funções.** `stats` (média, desvio, mínimo, máximo entre seeds), `run_variants` (aplica os *overrides* ao YAML e
chama `run_experiment` para cada seed) e `main`, que também calcula os cortes MDL do Iris completo **apenas para
exibição** numa tabela (não entram na validação cruzada).

**Diferença em relação a `comparar_pyarc.py`.** Aqui a referência é o **número publicado** no artigo; lá é **outra
implementação** (pyARC) rodando sobre as mesmas dobras.

---

## 2.8 `experimentos/comparar_pyarc.py`

**Para que serve.** Compara a nossa baseline com o **pyARC** (Filip e Kliegr, 2018; MIT), uma implementação externa
do CBA, **nas mesmas dobras e com os mesmos dados discretizados**, para separar onde as duas concordam e onde
divergem. Grava `docs/relatorio_baseline/comparacao_pyarc.json`.

```
python -m experimentos.comparar_pyarc --seeds 42 0 1 2 3 4
```

**Por que usa Docker.** O pyARC depende do `pyfim`, uma extensão em C que exige compilador. Ele roda num container
(`experimentos/pyarc_docker/Dockerfile`, imagem `pyarc-compare`); nada do pyARC é instalado no ambiente do projeto
nem copiado para o código.

**Etapas.**

1. `build_cases(seeds)`: no host, para Iris (por linha) e Pokémon (por espécie e por linha) e para cada seed e dobra:
   discretiza com os nossos cortes, gera as nossas CARs e o nosso classificador, e lista **todos** os *ruleitems* que
   passam em `minsup`/`minconf` antes da escolha de um consequente por antecedente. Tudo vira JSON.
2. `run_container(cases)`: constrói a imagem se necessário, monta uma pasta temporária com o JSON e o
   `pyarc_side.py`, roda o container e lê a resposta.
3. `compare_case(case, py)`: compara em **quatro níveis**:
   1. **Mineração:** os *ruleitems* e as contagens são os mesmos no nosso Apriori e no `fim.apriori` do pyARC?
   2. **Regra possível:** aplicando ao pyARC a escolha de um consequente por antecedente, obtêm-se as nossas CARs?
   3. **CBA-CB isolado (v3):** com as nossas CARs alimentando o M1 do pyARC, o classificador e as predições são
      iguais?
   4. **Ponta a ponta (v0)**, mais as intermediárias **v1** (sem regras de antecedente vazio) e **v2** (v1 + regra
      possível), para atribuir cada diferença a uma causa.
   Também diagnostica **empates**: grupos de regras com a mesma confiança exata que o pyARC representa com `float`s
   diferentes (o achado A10 aparecendo em dados reais) e se a única diferença entre os classificadores é a ordem de
   regras empatadas.
4. `aggregate`: soma por configuração (dobras idênticas em cada nível, concordância de predições, acurácia e MCC de
   cada lado).

**Para que serve o resultado.** Mostra se o nosso CBA está correto em relação a uma implementação independente e
explica as diferenças restantes (regras de antecedente vazio do pyARC, a regra possível e a ordem de empates).

---

## 2.9 `experimentos/pyarc_side.py`

**Para que serve.** É o lado do pyARC na comparação da seção 2.8. **Roda dentro do container**, nunca no ambiente do
projeto (por isso importa `pyarc`, que não está no `requirements.txt`).

**O que faz.** Lê `/work/input.json`, monta as bases de treino e teste do pyARC (`TransactionDB`, com
`unique_transactions=True`, sem o qual o M1 do pyARC colapsaria transações duplicadas) e produz, para cada dobra:

- `v0`: pyARC de ponta a ponta (`generateCARs` + M1), como recomenda o README do pyARC;
- `v1`: as CARs do pyARC sem as de antecedente vazio;
- `v2`: v1 + regra possível (um consequente por antecedente);
- `v3`: as **nossas** CARs no M1 do pyARC, isolando o CBA-CB.

Escreve `/work/pyarc.json` com regras, classe padrão e predições de cada variante. O módulo é só instrumentação para
usar o pyARC como referência externa e não faz parte do motor.

---

# Parte 3 — `tests/` e `tests/_reference/` (suíte de testes)

## Visão geral

A suíte roda com `pytest tests/` (473 testes na `Baseline` em 05/11/2026). Há três tipos de teste:

| Tipo | Arquivos | O que garante |
|---|---|---|
| Unitários do motor, com dados artificiais conferidos à mão | `test_association_rules`, `test_apriori`, `test_fp_growth`, `test_cba`, `test_cba_baseline`, `test_pruning`, `test_discretization`, `test_discretization_mdl`, `test_cba_qs` | cada função do motor dá o valor calculado à mão e respeita os contratos (ausentes, limiares exatos, desempates) |
| Regressão de otimizações | `test_optimizations` (+ `tests/_reference/`) | otimizar não mudou nenhum resultado |
| Experimentos e integração | `test_runner`, `test_mushroom`, `test_german_credit`, `test_glass`, `test_breast_cancer_wisconsin`, `test_heart_cleveland`, `test_vehicle` | partições sem vazamento, artefatos auditáveis e o pipeline completo rodando em dados reais |

Os testes de integração em dados reais conferem propriedades estruturais e faixas plausíveis, **não números exatos**:
os números exatos ficam documentados nos relatórios e são conferidos pela auditoria.

---

## 3.1 `tests/__init__.py` e `tests/_reference/__init__.py`

Arquivos vazios. Tornam as pastas pacotes Python, o que permite
`from tests._reference.apriori_reference import ...` em `test_optimizations.py` e `benchmark_mineracao.py`.

## 3.2 `tests/conftest.py`

Fixtures compartilhadas do `pytest`, com dois datasets artificiais pequenos e conferíveis à mão:

- `cores_formas_transactions`: 8 transações (Color, Shape, Label) desenhadas para dar suportes, confianças e lifts em
  frações redondas.
- `cba_transactions` e `cba_labels`: 10 transações (atributo A com 4 valores, classe P/N) desenhadas para que, com
  `minsup` 0,2 e `minconf` 0,5, saiam exatamente 3 CARs, duas empatadas em confiança e suporte (testa o desempate pela
  ordem de geração), e para que o valor `A=w` não gere regra (testa a classe padrão).

## 3.3 `tests/test_association_rules.py`

Valida `association_rules.py` com `cores_formas_transactions` (valores à mão no docstring).

- Suporte de item único, do itemset vazio (= 1), de itemset conjunto (3/8) e erro sem transações.
- Confiança (0,75) e confiança 0 quando o antecedente não ocorre.
- Lift (1,5) e lift = 1 para atributos independentes.
- Codificação: transações de teste excluem a coluna de classe; ausentes são rejeitados em vez de virarem `"nan"`;
  colunas `int` e `float` geram o mesmo item com e sem a coluna de classe (o defeito "45" contra "45.0"); colunas que
  misturam `int` e `str` são rejeitadas.

## 3.4 `tests/test_apriori.py`

Valida o Apriori com `minsup` 0,25 sobre `cores_formas_transactions`.

- Itemsets de tamanho 1 e 2 que passam no suporte, e os de tamanho 2 que ficam abaixo dele.
- *Downward closure*: um candidato de tamanho 3 com todos os subconjuntos frequentes é gerado e depois descartado pelo
  suporte.
- `max_length` limita o tamanho; a ordem de geração é nível a nível (todos os de tamanho 1 antes dos de tamanho 2).
- Entradas inválidas (sem transações, `min_support` fora de [0, 1]) levantam erro.

## 3.5 `tests/test_fp_growth.py`

Valida o FP-Growth por **verificação cruzada contra o Apriori**: nos dois datasets do `conftest`, os dois mineradores
devem encontrar exatamente os mesmos itemsets com os mesmos suportes. Também testa `max_length` e o erro sem
transações.

## 3.6 `tests/test_cba.py`

Valida o CBA-RG e o CBA-CB M1 de ponta a ponta sobre `cba_transactions` (cálculo manual completo no docstring).

- `generate_cars` respeita `minsup` e `minconf` (exatamente as 3 CARs esperadas) e `max_antecedent_length`.
- A precedência desempata pela ordem de geração.
- `majority_class` desempata por ordem alfabética.
- `build_classifier_m1` produz as regras, o corte e a classe padrão esperados.
- A predição usa a primeira regra compatível e, se nenhuma servir, a classe padrão.

## 3.7 `tests/test_cba_baseline.py`

Testes de aceite das correções do Relatório 02 no CBA clássico.

- **A01 (corte do M1):** no exemplo do próprio relatório, o M1 mantém só a primeira regra com classe padrão N. O
  histórico de erro coincide com a avaliação explícita de cada prefixo (no dataset artificial e numa base aleatória
  de 80 linhas). Empate entre prefixos mantém o mais curto. A classe padrão vem do prefixo escolhido, não do último. Sem
  CARs ou com todo o treino coberto, usa a majoritária. Treino vazio é rejeitado. `predict_with_rule` informa a regra
  acionada.
- **A02 (um consequente por antecedente):** num empate exato, fica só um consequente; com 3 classes, vence o de maior
  confiança; se o vencedor fica abaixo do `minconf`, o antecedente não gera regra; os antecedentes das CARs são únicos
  e o resultado é determinístico.
- **A10 (frações exatas):** a precedência trata 2/6 e 3/9 como empate (embora os `float`s difiram); o desempate final
  é a ordem de geração; suporte e confiança exatamente iguais ao limiar passam; parâmetros inválidos são rejeitados.

## 3.8 `tests/test_pruning.py`

Valida `pruning.py` e a poda de `cba.prune_cars_pessimistic`.

- Taxa pessimista: fórmula fechada para 0 erros, valores à mão (0,2421; 0,0670; 0,0883), confirmação de que é o limite
  binomial (`P(Bin(n,p) <= e) = cf`), taxa 1 quando tudo está errado, crescimento com o número de erros e rejeição de
  entradas inválidas.
- Poda: num cenário à mão, regras longas piores que a versão sem uma condição são podadas; o resultado é uma
  subsequência ordenada das CARs sem poda; a poda vem desligada por padrão; regras longas melhores são mantidas; uma
  regra de uma condição pior que a prevalência da classe é podada; empates não podam; a poda depende só das
  contagens; `prune_cf` inválido falha antes da mineração.

## 3.9 `tests/test_discretization.py`

Valida o `EqualFrequencyDiscretizer`.

- Tercis exatos para os valores 1 a 9; valores fora do intervalo do treino caem nas faixas extremas; um valor igual a
  um corte vai para a faixa de cima.
- Erros: `transform` antes de `fit`, `n_bins < 2` ou não inteiro, zero linhas, coluna inexistente, `NaN`/`inf` no
  `fit` ou no `transform` (com o nome da coluna na mensagem).
- Cortes degenerados (A07): cortes nunca contêm `NaN`; dois valores distintos continuam separados mesmo com quantis
  coincidentes; coluna constante tem uma faixa e valores novos não abrem faixas vazias; toda faixa efetiva tem
  exemplos mesmo com muitos empates.
- Bases só categóricas funcionam; `transform` não precisa da coluna de classe.

## 3.10 `tests/test_discretization_mdl.py`

Valida o `MDLDiscretizer` e `mdl_cut_points`.

- Valores calculados à mão (com `math`, independentes do código): duas metades puras geram o corte 3,5; classes
  alternadas são rejeitadas pelo MDL; três classes geram os cortes 3,5 e 6,5 em dois níveis de recursão.
- Propriedades: o corte é o ponto médio entre valores distintos; valores iguais nunca são separados; uma classe só não
  gera corte; o resultado não depende da ordem das linhas; dados separáveis recebem corte entre as classes; ruído puro
  não recebe corte.
- Contratos: `fit` usa os rótulos e mantém as outras colunas; `transform` não usa o alvo e fica congelado depois do
  `fit`; a classe dos dados de teste não altera a transformação; bases só categóricas funcionam; ausentes, tamanhos
  diferentes e base vazia são rejeitados; `describe` informa cortes e ocupação.
- **Referência ingênua interna:** o arquivo contém uma implementação de Fayyad e Irani em Python puro (`_ref_cuts`,
  laços simples, direto das fórmulas) e confere que o discretizador dá os mesmos cortes em 60 bases aleatórias.
- Iris completo: os cortes coincidem com os valores clássicos da literatura (5,55/6,15; 2,95/3,35; 2,45/4,75;
  0,8/1,75).

## 3.11 `tests/test_cba_qs.py`

Valida o CBA-QS num cenário desbalanceado desenhado à mão, em que ele deve **inverter** a precedência do CBA clássico.

- `certainty_factor` dá os valores calculados à mão.
- O CBA-RG gera exatamente as 2 CARs esperadas; o M1 clássico põe a regra da classe majoritária em primeiro.
- O escore `S(r)` coincide com o cálculo manual; o CBA-QS põe a regra da classe minoritária em primeiro, e o
  classificador do CBA-QS a seleciona primeiro.
- Os pesos são configuráveis.

## 3.12 `tests/test_optimizations.py`

Testes de regressão das otimizações de mineração (A12). Uma otimização não pode mudar itemsets, suportes, ordem de
geração nem CARs. Usa dois oráculos:

1. as **cópias congeladas** das versões anteriores (`tests/_reference/`);
2. **enumeração exaustiva** (`brute_force`: testa todas as combinações de itens), independente de qualquer algoritmo.

Casos: o Apriori atual coincide exatamente com o de referência, **inclusive a ordem de geração** (40 bases aleatórias
× 2 suportes); as contagens do Apriori coincidem com a enumeração exaustiva (40 bases); o FP-Growth atual coincide com
o de referência e com o Apriori (40 bases × 2 limites de tamanho); o atalho de atributos conflitantes não muda o
resultado.

## 3.13 `tests/_reference/apriori_reference.py` e `tests/_reference/fp_growth_reference.py`

**O que são.** Não são o motor, e também **não são implementações externas**: são **cópias congeladas das versões
anteriores do próprio motor do projeto**, de antes das otimizações do Estágio 5 (commit `fdc8cb6`), mantidas sem
alteração como oráculo de regressão. O cabeçalho de cada arquivo diz isso.

**Contra o que são comparadas.**

- `apriori_reference.py` (contagem por varredura com `support`, sem máscaras de bits) é comparado com
  `fase2_implementacao/apriori.py` em `test_optimizations.py`: mesmos itemsets, mesmos suportes e mesma ordem de
  geração.
- `fp_growth_reference.py` (caminhos condicionais replicados, sem pesos) é comparado com
  `fase2_implementacao/fp_growth.py` em `test_optimizations.py`: mesmos itemsets e suportes.
- Os dois também servem de linha de base de tempo em `experimentos/benchmark_mineracao.py`.

As referências **externas** do projeto são outras: o pyARC (seções 2.8 e 2.9), a enumeração exaustiva de
`test_optimizations.py` e a implementação ingênua de Fayyad e Irani dentro de `test_discretization_mdl.py`.

## 3.14 `tests/test_runner.py`

Valida o runner (a maior suíte da pasta).

- **Particionamento (A05/A06):** a estratificação por linha rejeita `k` inválido, `k` maior que a menor classe e o caso
  de dobra vazia citado no relatório; equilibra classes não divisíveis por `k`; é reprodutível pela seed. A divisão
  por grupo nunca põe o mesmo grupo em treino e teste, cobre cada linha uma vez, mantém as classes aproximadamente
  equilibradas e rejeita mais dobras que grupos.
- **Configuração (A09):** `true` do YAML equivale ao rótulo `"True"`; valores inválidos são rejeitados antes do
  treino; os YAMLs do repositório carregam; opções de MDL e poda inválidas são rejeitadas; as opções novas têm como
  padrão o comportamento da baseline.
- **Vazamento (A04/A05):** a divisão por grupo nunca compartilha grupos (e a divisão por linha pode compartilhar, que
  é o vazamento que a divisão por grupo remove); id e grupo não viram preditores; **embaralhar ou inverter as classes
  do teste não muda nenhuma predição**; os cortes MDL usam só os rótulos do treino.
- **Contratos de execução:** classe positiva inexistente é rejeitada; alvo booleano dá recall definido; base só
  categórica roda com `discretizar: true`; a variante congelada `cba_qs` ainda executa; o pipeline roda com MDL e com
  poda.
- **Artefatos e reprodutibilidade (A11/A12):** `write_results` cria todos os artefatos e as métricas OOF são
  reproduzíveis a partir deles; duas execuções nunca se sobrescrevem; o cabeçalho antigo do `resumo.csv` é migrado sem
  deslocar colunas e um cabeçalho incompatível é recusado; execuções diferentes não se misturam no `resumo.csv`.
- **Métricas:** exemplo binário conhecido; preditor que só prevê a majoritária tem MCC 0 e acurácia balanceada 0,5;
  entradas inválidas são rejeitadas; a incerteza separa a dispersão entre dobras do intervalo bootstrap; o bootstrap
  reamostra grupos inteiros.
- **Fidelidade e linha de comando:** o Iris nas condições do artigo (`iris_paper.yaml`) dá erro entre 3% e 10%, 3 a 7
  regras e 60 a 130 CARs, e a poda corta mais da metade das CARs (faixas largas, só para pegar regressões grosseiras);
  as opções `--discretization mdl` e `--prune` chegam ao `resumo.csv`.

Os testes que gravam arquivos usam um diretório temporário (fixture `results_dir`), então rodar a suíte não altera o
`resumo.csv` real.

## 3.15 Testes de ponta a ponta em dados reais

Cada um roda o YAML de um dataset real pelo runner (`run_experiment`), em memória.

| Arquivo | Dataset e YAML | O que verifica |
|---|---|---|
| `test_mushroom.py` | Mushroom (UCI 73), `mushroom.yaml`, 22 atributos categóricos, sem discretização | cada linha recebe exatamente uma predição OOF; acurácia acima da majoritária; os itens continuam categóricos (`discretizar` falso) e há regras |
| `test_german_credit.py` | German Credit (UCI 144), `german_credit.yaml`, atributos mistos | uma predição OOF por linha (1000) e só com rótulos válidos; majoritária = 70% e acurácia entre ela e 90%; há regras e a classe minoritária é prevista alguma vez |
| `test_glass.py` | Glass (UCI 42), `glass.yaml` | 214 predições; majoritária < acurácia < 100%; há regras |
| `test_breast_cancer_wisconsin.py` | Breast Cancer Wisconsin (UCI 15), `breast_cancer_wisconsin.yaml` | 683 predições; majoritária < acurácia < 100%; há regras |
| `test_heart_cleveland.py` | Heart Disease Cleveland (UCI 45), `heart_cleveland.yaml` | 297 predições; majoritária < acurácia < 100%; há regras |
| `test_vehicle.py` | Statlog Vehicle (UCI 149), `vehicle.yaml` | 846 predições; majoritária < acurácia < 100%; há regras |

Uma acurácia de 100% num desses datasets indicaria vazamento do alvo, por isso o limite superior. Os quatro últimos
foram criados na validação SEMIC.

---

# Parte 4 — `datasets/*/preparar_csv.py` (preparação dos dados)

## Visão geral

Cada dataset da UCI fica numa pasta própria em `datasets/`, com os arquivos brutos **inalterados**, a documentação
original, um `README.md` com as decisões de tratamento e um `preparar_csv.py` que gera o CSV lido pelo runner. O
script é a única etapa entre o arquivo bruto e o experimento, e roda uma vez, fora da validação cruzada:

```
 arquivo bruto da UCI ──► preparar_csv.py ──► <dataset>.csv ──► experimentos/configs/<dataset>.yaml ──► runner.py
```

Todos seguem o mesmo padrão: nomes de coluna tirados da documentação original, `assert`s que conferem o número de
linhas e colunas esperado (o script falha se o arquivo bruto mudar) e gravação em UTF-8 com quebra de linha LF (para
o SHA-256 do CSV ser o mesmo em qualquer sistema). Nenhum faz discretização nem imputação: a discretização acontece
dentro de cada dobra, no runner.

| Arquivo | Entrada | O que faz |
|---|---|---|
| `datasets/mushroom/preparar_csv.py` | `agaricus-lepiota.data` | só acrescenta o cabeçalho (classe na 1ª coluna); nenhum valor muda |
| `datasets/german_credit/preparar_csv.py` | `german.data` | acrescenta o cabeçalho e troca o separador de espaço por vírgula; mantém os códigos `A11`... e a classe `1`/`2` |
| `datasets/glass/preparar_csv.py` | `glass.data` | remove o `Id` (número da linha; as linhas estão ordenadas por classe, então ele vazaria o alvo) e acrescenta o cabeçalho |
| `datasets/breast_cancer_wisconsin/preparar_csv.py` | `breast-cancer-wisconsin.data` | remove o código da amostra e descarta as 16 linhas com `bare_nuclei` ausente (699 → 683), conferindo que todas as ausências estão nesse atributo |
| `datasets/heart_cleveland/preparar_csv.py` | `processed.cleveland.data` | descarta as 6 linhas com `ca`/`thal` ausente (303 → 297), binariza o alvo (`num` 0 → `ausente`, 1 a 4 → `presente`) e reescreve os códigos categóricos de `"1.0"` para `"1"` (só formato) |
| `datasets/vehicle/preparar_csv.py` | `xaa.dat` a `xai.dat` | concatena as 9 partes em ordem (846 linhas) e acrescenta o cabeçalho |

As justificativas de cada decisão estão no `README.md` da pasta do dataset e em `docs/VALIDACAO_SEMIC_5_Datasets.md`.

---

## Referências

- LIU, B.; HSU, W.; MA, Y. Integrating Classification and Association Rule Mining. In: *Proceedings of the Fourth
  International Conference on Knowledge Discovery and Data Mining (KDD-98)*. AAAI Press, 1998.
- AGRAWAL, R.; SRIKANT, R. Fast Algorithms for Mining Association Rules. In: *Proceedings of the 20th VLDB
  Conference*, 1994.
- HAN, J.; PEI, J.; YIN, Y. Mining Frequent Patterns without Candidate Generation. In: *Proceedings of the ACM SIGMOD
  Conference*, 2000.
- FAYYAD, U. M.; IRANI, K. B. Multi-Interval Discretization of Continuous-Valued Attributes for Classification
  Learning. In: *Proceedings of the 13th IJCAI*, 1993.
- QUINLAN, J. R. *C4.5: Programs for Machine Learning*. Morgan Kaufmann, 1993.
- FILIP, J.; KLIEGR, T. pyARC (implementação em Python do CBA), 2018. https://github.com/jirifilip/pyARC (licença MIT).
- Relatório 02 — revisão técnica do código CBA (`docs/Relatório 02 - Codigo CBA.docx`), achados A01 a A12.
