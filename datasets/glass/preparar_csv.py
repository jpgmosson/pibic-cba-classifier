"""Gera glass.csv (com cabeçalho) a partir do arquivo bruto glass.data.

O arquivo bruto da UCI é separado por vírgula, sem cabeçalho, com o Id na 1ª
coluna e a classe (tipo de vidro: 1, 2, 3, 5, 6, 7; não há tipo 4) na 11ª. Os
nomes seguem a seção "Attribute Information" de glass.names. O Id é removido:
é só o número da linha e as linhas estão ordenadas por classe, então ele
"preveria" o tipo de vidro (vazamento). Nenhum outro valor é alterado. Uso:

    python datasets/glass/preparar_csv.py
"""

from pathlib import Path

COLUMNS = ["Id", "RI", "Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe", "glass_type"]

here = Path(__file__).resolve().parent
rows = [line.split(",") for line in (here / "glass.data").read_text(encoding="utf-8").splitlines() if line.strip()]
assert len(rows) == 214 and all(len(r) == len(COLUMNS) for r in rows)
assert [int(r[0]) for r in rows] == list(range(1, 215))  # Id = número da linha
lines = [",".join(COLUMNS[1:])] + [",".join(r[1:]) for r in rows]
(here / "glass.csv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
