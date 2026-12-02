"""Atalho para rodar os experimentos do projeto.

    python rodar.py                 lista as bases disponíveis
    python rodar.py glass           roda uma base
    python rodar.py tabela1         reproduz a Tabela 1 do Relatório Parcial e confere os números
    python rodar.py preparar        regenera os CSVs da Tabela 1 a partir dos arquivos brutos da UCI

Depois do nome de uma base valem as mesmas opções de ``experimentos.runner``, por exemplo
``python rodar.py iris --discretization mdl --prune``. Este arquivo só encurta os comandos:
o experimento em si continua em ``experimentos/runner.py`` e os parâmetros, em ``experimentos/configs/``.
"""

from __future__ import annotations

import runpy
import sys

from experimentos import runner

CONFIGS_DIR = runner.REPO_ROOT / "experimentos" / "configs"

# nome curto: (arquivo em experimentos/configs/, descrição)
BASES = {
    "german": ("german_credit_semic.yaml", "German Credit, suporte 5% (Tabela 1)"),
    "glass": ("glass.yaml", "Glass Identification (Tabela 1)"),
    "breast": ("breast_cancer_wisconsin.yaml", "Breast Cancer Wisconsin (Tabela 1)"),
    "heart": ("heart_cleveland.yaml", "Heart Disease, Cleveland (Tabela 1)"),
    "vehicle": ("vehicle.yaml", "Vehicle Silhouettes (Tabela 1)"),
    "iris": ("iris.yaml", "Iris"),
    "iris_artigo": ("iris_paper.yaml", "Iris nas condições do artigo: MDL, suporte 1%, 10 dobras"),
    "pokemon": ("pokemon.yaml", "Pokémon, suporte 3%, divisão por espécie"),
    "mushroom": ("mushroom.yaml", "Mushroom, suporte 1% (mais demorada)"),
    "german_2pct": ("german_credit.yaml", "German Credit, suporte 2% (fora da Tabela 1)"),
}

COLUNAS = ("Instâncias", "Classes", "Acurácia", "Acur. bal.", "MCC", "Erro")

# Valores publicados na Tabela 1 do Relatório Parcial, na ordem de COLUNAS, e o
# erro de Liu, Hsu e Ma (1998), que é só referência e não é calculado aqui.
# Única diferença para o texto entregue: a acurácia balanceada do heart é
# 0,83846 (83,8%); o relatório traz 83,9% por arredondamento duplo (0,8385 -> 83,9%).
TABELA1 = {
    "german": (("1000", "2", "72.0%", "61.9%", "0.273", "28.0%"), "26.5%"),
    "glass": (("214", "6", "64.0%", "44.0%", "0.496", "36.0%"), "27.4%"),
    "breast": (("683", "2", "95.9%", "96.1%", "0.912", "4.1%"), "4.2%"),
    "heart": (("297", "2", "83.8%", "83.8%", "0.676", "16.2%"), "16.7%"),
    "vehicle": (("846", "4", "65.5%", "65.7%", "0.546", "34.5%"), "31.3%"),
}


def linha_tabela1(base: str) -> tuple[str, ...]:
    """Roda a base e devolve sua linha da Tabela 1, formatada como no relatório."""
    config = runner.load_config(CONFIGS_DIR / BASES[base][0])
    oof = runner.run_experiment(config)["summary"]["oof_metrics"]
    matriz = oof["confusion_matrix"]
    return (
        str(sum(map(sum, matriz["matrix"]))),
        str(len(matriz["labels"])),
        f"{oof['accuracy']:.1%}",
        f"{oof['balanced_accuracy']:.1%}",
        f"{oof['mcc']:.3f}",
        f"{1 - oof['accuracy']:.1%}",
    )


def tabela1() -> int:
    """Imprime a Tabela 1 recalculada; devolve 1 se algum número diferir do relatório."""
    formato = "{:<9}" + "{:>12}" * len(COLUNAS) + "{:>13}  {}"
    print(formato.format("Base", *COLUNAS, "Erro artigo", "Confere?"))
    divergentes = []
    for base, (esperado, erro_artigo) in TABELA1.items():
        obtido = linha_tabela1(base)
        if obtido != esperado:
            divergentes.append((base, esperado, obtido))
        print(formato.format(base, *obtido, erro_artigo, "sim" if obtido == esperado else "NÃO"), flush=True)
    print()
    if not divergentes:
        print("Todos os números conferem com a Tabela 1 do Relatório Parcial.")
        print("Observação: no heart, o relatório traz acurácia balanceada de 83,9% por arredondamento duplo; o valor é 83,8%.")
        return 0
    for base, esperado, obtido in divergentes:
        for coluna, e, o in zip(COLUNAS, esperado, obtido):
            if e != o:
                print(f"{base}: {coluna} deveria ser {e}, mas deu {o}")
    print("Confira se as versões instaladas são as do requirements.txt.")
    return 1


def preparar() -> int:
    for base in TABELA1:
        config = runner.load_config(CONFIGS_DIR / BASES[base][0])
        csv = runner.REPO_ROOT / config["dataset_path"]
        runpy.run_path(str(csv.parent / "preparar_csv.py"))
        print(f"{base}: {csv.relative_to(runner.REPO_ROOT).as_posix()} gerado")
    return 0


def ajuda() -> None:
    print(__doc__)
    print("Bases disponíveis:")
    for nome, (_, descricao) in BASES.items():
        print(f"  {nome:<13}{descricao}")


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not argv or argv[0] in ("-h", "--help"):
        ajuda()
        return 0
    nome, opcoes = argv[0], argv[1:]
    if nome in BASES:
        runner.main(["--config", str(CONFIGS_DIR / BASES[nome][0]), *opcoes])
        return 0
    if nome in ("tabela1", "preparar"):
        if opcoes:
            print(f"'{nome}' não aceita opções: {' '.join(opcoes)}")
            return 2
        return tabela1() if nome == "tabela1" else preparar()
    print(f"Não conheço '{nome}'. Opções: tabela1, preparar, {', '.join(BASES)}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
