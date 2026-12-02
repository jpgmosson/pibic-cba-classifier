# Classificador CBA

Classificador baseado em **regras de associação**, escrito do zero em Python e inspirado no algoritmo
**CBA** (*Classification Based on Associations*), de Liu, Hsu e Ma (1998).

O programa aprende regras do tipo "se isto, então tal classe" a partir de uma tabela de dados e usa as
melhores para classificar casos novos. O modelo final é uma lista de regras que dá para ler, então é
possível saber o motivo de cada decisão.

Projeto de Iniciação Científica (PIBIC) da PUCPR, de João Pedro Gadens Mosson, com orientação do
Prof. Jonas Krause.

## Como reproduzir os resultados

### 1. Instalar

É preciso ter [Python 3.13](https://www.python.org/downloads/) e [Git](https://git-scm.com/downloads).

**Windows (PowerShell)**

```powershell
git clone https://github.com/jpgmosson/pibic-cba-classifier.git
cd pibic-cba-classifier
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Se o PowerShell bloquear a ativação, rode `Set-ExecutionPolicy -Scope Process RemoteSigned` e repita a
linha do `Activate.ps1`. A permissão vale só para aquela janela.

**Linux e macOS**

```bash
git clone https://github.com/jpgmosson/pibic-cba-classifier.git
cd pibic-cba-classifier
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

O `requirements.txt` fixa as versões exatas usadas nos experimentos. Os próximos comandos devem ser
rodados na pasta do projeto, com o ambiente ativado.

### 2. Reproduzir a Tabela 1

```
python rodar.py tabela1
```

Leva alguns segundos. O comando roda as cinco bases, mostra a tabela e confere cada número com o esperado:

| Base | Instâncias | Classes | Acurácia | Acur. balanceada | MCC | Erro | Erro no artigo |
|---|---:|---:|---:|---:|---:|---:|---:|
| German Credit | 1000 | 2 | 72,0% | 61,9% | 0,273 | 28,0% | 26,5% |
| Glass | 214 | 6 | 64,0% | 44,0% | 0,496 | 36,0% | 27,4% |
| Breast Cancer Wisconsin | 683 | 2 | 95,9% | 96,1% | 0,912 | 4,1% | 4,2% |
| Heart Disease (Cleveland) | 297 | 2 | 83,8% | 83,8% | 0,676 | 16,2% | 16,7% |
| Vehicle | 846 | 4 | 65,5% | 65,7% | 0,546 | 34,5% | 31,3% |

- **Erro no artigo** é o valor publicado por Liu, Hsu e Ma (1998), copiado como referência.
- **Heart:** o Relatório Parcial traz acurácia balanceada de 83,9%, por arredondamento duplo. O valor
  calculado é 0,83846, ou seja, 83,8%.

A análise de cada base está em
[docs/VALIDACAO_SEMIC_5_Datasets.md](docs/VALIDACAO_SEMIC_5_Datasets.md).

### 3. Rodar uma base

```
python rodar.py glass
```

| Nome | Base |
|---|---|
| `german`, `glass`, `breast`, `heart`, `vehicle` | As cinco da Tabela 1 |
| `iris` | Iris |
| `iris_artigo` | Iris nas condições do artigo original |
| `pokemon` | Pokémon (prevê se é lendário) |
| `mushroom` | Mushroom (a mais demorada) |
| `german_2pct` | German Credit com suporte mínimo de 2%, fora da Tabela 1 |

`python rodar.py`, sem nada depois, mostra essa lista no terminal. Opções que podem vir depois do nome:

| Opção | Efeito |
|---|---|
| `--sem-discretizar` | Usa os números como estão, sem agrupar em faixas |
| `--discretization mdl` | Discretiza por entropia (MDL), como no artigo |
| `--prune` | Liga a poda pessimista das regras |
| `--split row` | Divide por linha, e não por grupo (só muda o `pokemon`) |
| `--cb-variant cba_qs` | Usa o CBA-QS, extensão ainda **não validada** |

Cada execução cria uma pasta em `experimentos/resultados/` com configuração, partições, regras, predições
e métricas, e acrescenta uma linha ao `resumo.csv`. O comando `tabela1` não grava nada.

### 4. Rodar os testes

```
pytest
```

## Dados

**Não é preciso baixar nada:** os dados já vêm no repositório. Para as bases da Tabela 1, a pasta traz o
arquivo bruto da UCI, o CSV pronto e o script que gera um a partir do outro.

| Base | Fonte | Preparação |
|---|---|---|
| [German Credit](datasets/german_credit/README.md) | [10.24432/C5NC77](https://doi.org/10.24432/C5NC77) | Só recebe cabeçalho |
| [Glass](datasets/glass/README.md) | [10.24432/C5WW2P](https://doi.org/10.24432/C5WW2P) | Remove o Id, que entregaria a classe |
| [Breast Cancer](datasets/breast_cancer_wisconsin/README.md) | [10.24432/C5HP4Z](https://doi.org/10.24432/C5HP4Z) | Remove o código da amostra e 16 linhas com valor ausente |
| [Heart Disease](datasets/heart_cleveland/README.md) | [10.24432/C52P4X](https://doi.org/10.24432/C52P4X) | Remove 6 linhas com valor ausente e agrupa o diagnóstico em ausente ou presente |
| [Vehicle](datasets/vehicle/README.md) | [10.24432/C5HG6N](https://doi.org/10.24432/C5HG6N) | Junta os 9 arquivos originais |

As cinco têm licença CC BY 4.0. Para refazer os CSVs a partir dos arquivos brutos:

```
python rodar.py preparar
```

Para começar da fonte, baixe a base pelo link, coloque os arquivos brutos na pasta correspondente em
`datasets/` e rode o mesmo comando. O README de cada pasta diz quais são os arquivos.

## Protocolo dos experimentos

Há dois protocolos, e os erros de um não devem ser comparados diretamente com os do outro:

| | Principal | Fidelidade ao artigo |
|---|---|---|
| Onde se aplica | As cinco bases da Tabela 1 | Só o estudo com o Iris (`iris_artigo`) |
| Validação cruzada | 5 dobras estratificadas | 10 dobras estratificadas |
| Suporte mínimo | 5% | 1% |
| Confiança mínima | 50% | 50% |
| Tamanho da condição | Até 3 itens | Sem limite |
| Discretização | 3 faixas de igual frequência | Entropia (MDL) |

- A semente é 42, e a discretização é ajustada só com o treino de cada dobra.
- As métricas usam as predições fora da dobra: cada linha é classificada por um modelo que não a viu no treino.
- O artigo usa 10 dobras, suporte de 1% e entropia em todas as bases. Essa diferença deve ser considerada ao
  comparar as duas últimas colunas da Tabela 1.
- `python rodar.py iris_artigo` usa uma semente só e dá 8,0% de erro. Os 6,53% ± 0,88 do Relatório Parcial são a média
  de dez sementes, calculada por `python -m experimentos.fidelidade_paper`.
- O `iris` segue o protocolo principal. `pokemon`, `mushroom` e `german_2pct` mudam o suporte mínimo (3%, 1% e
  2%); além disso, o `pokemon` divide por espécie e o `mushroom` não precisa de discretização.

Os parâmetros de cada base ficam em `experimentos/configs/`.

## Como funciona

1. **Discretização:** números viram faixas, porque o CBA só trabalha com categorias.
2. **Geração de regras (CBA-RG):** o Apriori encontra as combinações frequentes e gera as regras que
   concluem uma classe.
3. **Construção do classificador (CBA-CB, variante M1):** as regras são ordenadas por confiança e suporte. Ficam
   as que acertam casos ainda não cobertos, e a lista é cortada no ponto de menor erro.
4. **Classificação:** vale a primeira regra que se aplica ao caso. Se nenhuma se aplica, vale a classe padrão.

A explicação de cada arquivo está em [docs/EXPLICACAO_CODIGO.md](docs/EXPLICACAO_CODIGO.md).

## Estrutura do repositório

| Caminho | Conteúdo |
|---|---|
| `rodar.py` | Atalho para os comandos acima |
| `fase2_implementacao/` | O classificador, escrito do zero |
| `experimentos/` | Execução dos experimentos, métricas, configurações e resultados |
| `datasets/` | Bases de dados, com origem e tratamento |
| `tests/` | Testes automatizados |
| `docs/` | Artigos, relatórios e documentação |
| `fase1_exploracao/` | Estudo inicial do pyARC, **sem autoria do projeto** |

**Autoria:** só `fase2_implementacao/` é a implementação própria do classificador. O
[pyARC](https://github.com/jirifilip/pyARC) (Filip e Kliegr, licença MIT) foi usado para estudar o algoritmo e,
depois, para comparar resultados.

## Situação do projeto

- **Pronto:** CBA clássico (M1), validado nas bases acima.
- **Em andamento:** comparação do CBA clássico com o CBA-QS, que ordena as regras por qualidade e simplicidade.
- **Previsto para 2027:** interface gráfica e executável.

## Referências

- LIU, B.; HSU, W.; MA, Y. *Integrating Classification and Association Rule Mining*. KDD-98, p. 80-86, 1998.
- AGRAWAL, R.; SRIKANT, R. *Fast Algorithms for Mining Association Rules*. VLDB, p. 487-499, 1994.
- FAYYAD, U. M.; IRANI, K. B. *Multi-Interval Discretization of Continuous-Valued Attributes for
  Classification Learning*. IJCAI, p. 1022-1028, 1993.
- FILIP, J.; KLIEGR, T. *Classification Based on Associations (CBA): a Performance Analysis*. RuleML+RR, 2018.
  [PDF](https://ceur-ws.org/Vol-2204/paper6.pdf)
- MOLINA, C.; PRADOS-SUÁREZ, B. *Classification Based on Association Rules: Complexity and Interestingness
  Guided Algorithm*. ICECCME, 2023. [DOI](https://doi.org/10.1109/ICECCME57830.2023.10253036)
