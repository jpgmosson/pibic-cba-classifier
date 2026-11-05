"""Smoke test do pipeline completo no Heart Disease, Cleveland (UCI 45) (validação SEMIC).

Roda ``experimentos/configs/heart_cleveland.yaml`` de ponta a ponta e confere só
propriedades estruturais e uma faixa plausível, não números exatos: cada linha
recebe uma predição OOF, a acurácia fica acima da baseline majoritária e abaixo
de 100% (o dataset tem sobreposição entre as classes; um valor perfeito indicaria
vazamento do alvo) e o classificador tem regras.
"""

from __future__ import annotations

from experimentos.runner import REPO_ROOT, load_config, run_experiment

CONFIG_PATH = REPO_ROOT / "experimentos" / "configs" / "heart_cleveland.yaml"


def test_heart_cleveland_pipeline_end_to_end():
    config = load_config(CONFIG_PATH)
    assert config["discretizar"] is True
    summary = run_experiment(config)["summary"]
    oof = summary["oof_metrics"]
    assert oof["n"] == 297
    assert summary["majority_baseline_metrics"]["accuracy"] < oof["accuracy"] < 1.0
    assert summary["num_final_rules_mean"] > 0
