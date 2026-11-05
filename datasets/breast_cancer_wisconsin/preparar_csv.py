"""Gera breast_cancer_wisconsin.csv (com cabeçalho) a partir de breast-cancer-wisconsin.data.

O arquivo bruto da UCI é separado por vírgula, sem cabeçalho, com o código da
amostra na 1ª coluna e a classe na 11ª (2 = benigno, 4 = maligno). Os nomes
seguem a seção "Attribute Information" de breast-cancer-wisconsin.names.
Tratamento:

1. o código da amostra (identificador) é removido;
2. as 16 linhas com Bare Nuclei ausente ("?") são descartadas (699 -> 683);
   nenhum valor é imputado.

Nenhum outro valor é alterado. Uso:

    python datasets/breast_cancer_wisconsin/preparar_csv.py
"""

from pathlib import Path

COLUMNS = [
    "sample_code", "clump_thickness", "uniformity_cell_size", "uniformity_cell_shape",
    "marginal_adhesion", "single_epithelial_cell_size", "bare_nuclei", "bland_chromatin",
    "normal_nucleoli", "mitoses", "diagnosis",
]  # fmt: skip

here = Path(__file__).resolve().parent
lines_raw = (here / "breast-cancer-wisconsin.data").read_text(encoding="utf-8").splitlines()
rows = [line.split(",") for line in lines_raw if line.strip()]
assert len(rows) == 699 and all(len(r) == len(COLUMNS) for r in rows)
missing = [r for r in rows if "?" in r]
assert len(missing) == 16 and all(r.index("?") == COLUMNS.index("bare_nuclei") for r in missing)
kept = [r[1:] for r in rows if "?" not in r]
assert len(kept) == 683
lines = [",".join(COLUMNS[1:])] + [",".join(r) for r in kept]
(here / "breast_cancer_wisconsin.csv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
