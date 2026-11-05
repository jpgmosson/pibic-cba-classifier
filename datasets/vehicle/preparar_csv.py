"""Gera vehicle.csv (com cabeçalho) a partir dos 9 arquivos brutos xaa.dat a xai.dat.

A UCI distribui o Statlog Vehicle Silhouettes dividido em 9 arquivos (separados
por espaço, sem cabeçalho, classe na 19ª coluna: bus, opel, saab, van), que
juntos têm 846 exemplos. Os nomes seguem a seção ATTRIBUTES de vehicle.doc.
Nenhum valor é alterado: os arquivos são só concatenados em ordem. Uso:

    python datasets/vehicle/preparar_csv.py
"""

from pathlib import Path

COLUMNS = [
    "compactness", "circularity", "distance_circularity", "radius_ratio",
    "pr_axis_aspect_ratio", "max_length_aspect_ratio", "scatter_ratio", "elongatedness",
    "pr_axis_rectangularity", "max_length_rectangularity", "scaled_variance_major",
    "scaled_variance_minor", "scaled_radius_of_gyration", "skewness_major", "skewness_minor",
    "kurtosis_minor", "kurtosis_major", "hollows_ratio", "vehicle_class",
]  # fmt: skip

here = Path(__file__).resolve().parent
rows = []
for part in sorted(here.glob("xa?.dat")):
    rows += [line.split() for line in part.read_text(encoding="utf-8").splitlines() if line.strip()]
assert len(rows) == 846 and all(len(r) == len(COLUMNS) for r in rows)
lines = [",".join(COLUMNS)] + [",".join(r) for r in rows]
(here / "vehicle.csv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
