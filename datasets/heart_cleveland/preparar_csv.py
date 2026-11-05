"""Gera heart_cleveland.csv (com cabeçalho) a partir de processed.cleveland.data.

O arquivo bruto da UCI tem os 14 atributos que a literatura usa (a lista
"Only 14 used" de heart-disease.names), separados por vírgula, sem cabeçalho,
com o diagnóstico num (0 a 4) na última coluna. Tratamento:

1. as 6 linhas com ca ou thal ausente ("?") são descartadas (303 -> 297);
   nenhum valor é imputado;
2. alvo binário, como recomenda heart-disease.names e como na linha "cleve"
   do paper do CBA: num = 0 vira "ausente" e num = 1 a 4 vira "presente";
3. os códigos dos atributos categóricos vêm escritos como reais ("1.0");
   são reescritos como inteiros ("1") só para o rótulo do item ficar legível.
   Os atributos contínuos ficam como estão.

Uso:

    python datasets/heart_cleveland/preparar_csv.py
"""

from pathlib import Path

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca", "thal", "num",
]  # fmt: skip
CATEGORICAL = {"sex", "cp", "fbs", "restecg", "exang", "slope", "thal"}

here = Path(__file__).resolve().parent
lines_raw = (here / "processed.cleveland.data").read_text(encoding="utf-8").splitlines()
rows = [line.split(",") for line in lines_raw if line.strip()]
assert len(rows) == 303 and all(len(r) == len(COLUMNS) for r in rows)
kept = [r for r in rows if "?" not in r]
assert len(kept) == 297


def _value(column, raw):
    return str(int(float(raw))) if column in CATEGORICAL else raw


out = [",".join(COLUMNS[:-1] + ["diagnosis"])]
for r in kept:
    diagnosis = "ausente" if int(r[-1]) == 0 else "presente"
    out.append(",".join([_value(c, v) for c, v in zip(COLUMNS[:-1], r[:-1])] + [diagnosis]))
(here / "heart_cleveland.csv").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
