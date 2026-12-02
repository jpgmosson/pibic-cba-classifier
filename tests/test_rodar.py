"""Testes do atalho ``rodar.py`` e da reprodução da Tabela 1 do Relatório Parcial."""

import pytest

import rodar


def test_todas_as_bases_apontam_para_configs_existentes():
    for arquivo, _ in rodar.BASES.values():
        assert (rodar.CONFIGS_DIR / arquivo).is_file()


def test_base_repassa_config_e_opcoes_ao_runner(monkeypatch):
    chamadas = []
    monkeypatch.setattr(rodar.runner, "main", chamadas.append)
    assert rodar.main(["iris", "--prune"]) == 0
    assert chamadas == [["--config", str(rodar.CONFIGS_DIR / "iris.yaml"), "--prune"]]


@pytest.mark.parametrize("argv", [["nao_existe"], ["tabela1", "--prune"]])
def test_comando_invalido_devolve_erro(argv):
    assert rodar.main(argv) == 2


@pytest.mark.parametrize("base", rodar.TABELA1)
def test_tabela1_reproduz_o_relatorio(base):
    assert rodar.linha_tabela1(base) == rodar.TABELA1[base][0]


def test_tabela1_acusa_divergencia(monkeypatch, capsys):
    monkeypatch.setattr(rodar, "linha_tabela1", lambda base: ("0",) * len(rodar.COLUNAS))
    assert rodar.tabela1() == 1
    assert "glass: Acurácia deveria ser 64.0%, mas deu 0" in capsys.readouterr().out
