"""Smoke test do pipeline completo no Breast Cancer Wisconsin, Original (UCI 15) (validação SEMIC).

Roda ``experimentos/configs/breast_cancer_wisconsin.yaml`` de ponta a ponta e confere só
propriedades estruturais e uma faixa plausível, não números exatos: cada linha
recebe uma predição OOF, a acurácia fica acima da baseline majoritária e abaixo
de 100% (o dataset tem sobreposição entre as classes; um valor perfeito indicaria
vazamento do alvo) e o classificador tem regras.
"""

from __future__ import annotations

from experimentos.runner import REPO_ROOT, load_config, run_experiment

CONFIG_PATH = REPO_ROOT / "experimentos" / "configs" / "breast_cancer_wisconsin.yaml"


def test_breast_cancer_wisconsin_pipeline_end_to_end():
    config = load_config(CONFIG_PATH)
    assert config["discretizar"] is True
    summary = run_experiment(config)["summary"]
    oof = summary["oof_metrics"]
    assert oof["n"] == 683
    assert summary["majority_baseline_metrics"]["accuracy"] < oof["accuracy"] < 1.0
    assert summary["num_final_rules_mean"] > 0
