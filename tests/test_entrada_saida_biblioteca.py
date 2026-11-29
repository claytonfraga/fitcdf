"""Contratos reais de entrada/saída da biblioteca pública, resolução de datasets e CLI."""

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

import distribution_lab
import fitcdf
from distribution_lab import (
    analisar_dataset,
    comparar_distribuicoes,
    ler_dataset,
    normalizar_nome_dataset,
    plotar_distribuicoes,
    resolver_diretorio_resultados,
    resolver_entrada_dataset,
)
from distribution_lab.plotagem import MAXIMO_FAMILIAS

AMOSTRA_CONTINUA_CSV = "medida\n1.2\n2.1\n2.8\n3.5\n4.1\n4.9\n5.6\n6.4\n"
AMOSTRA_OUTRA_CSV = "medida\n10.5\n12.0\n14.2\n16.8\n19.1\n21.7\n"


@contextmanager
def diretorio_atual(destino: Path):
    anterior = Path.cwd()
    os.chdir(destino)
    try:
        yield destino
    finally:
        os.chdir(anterior)


def executar_cli(argumentos: list[str], diretorio_trabalho: Path) -> subprocess.CompletedProcess:
    ambiente = os.environ.copy()
    ambiente["MPLCONFIGDIR"] = str(diretorio_trabalho / ".mpl-cache")
    return subprocess.run(
        [sys.executable, "-m", "distribution_lab", *argumentos],
        cwd=diretorio_trabalho,
        env=ambiente,
        capture_output=True,
        text=True,
        check=False,
    )


def conferir_artefatos_analise(pasta_base: Path, analise: dict, coluna: str = "medida") -> None:
    assert pasta_base.is_dir()
    pasta_feature = Path(analise["artefatos"]["features"][coluna])
    assert pasta_feature.resolve().is_relative_to(pasta_base.resolve())
    for nome_arquivo in ("relatorio.md", "resultado.json", "resultados.csv"):
        assert (pasta_feature / nome_arquivo).is_file()
    assert len(list(pasta_feature.glob("*.png"))) == 9


def test_normalizar_nome_dataset_cobre_simples_acentos_e_simbolos():
    assert normalizar_nome_dataset("amostra.csv") == "amostra"
    assert normalizar_nome_dataset("Medições (2026) — Teste!.csv") == "Medicoes_2026_Teste"
    assert normalizar_nome_dataset(Path("pasta/!!!---@@@.csv")) == "dataset"


def test_resolver_entrada_dataset_arquivo_e_opcoes(tmp_path):
    arquivo_csv = tmp_path / "medidas.csv"
    arquivo_csv.write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")

    assert resolver_entrada_dataset(arquivo_csv) == arquivo_csv
    assert resolver_entrada_dataset(arquivo_csv, arquivo="medidas.csv") == arquivo_csv
    assert resolver_entrada_dataset(arquivo_csv, arquivo=str(arquivo_csv)) == arquivo_csv

    with pytest.raises(ValueError, match="pasta de dataset"):
        resolver_entrada_dataset(arquivo_csv, arquivo="outro.csv")

    with pytest.raises(FileNotFoundError, match="não encontrado"):
        resolver_entrada_dataset(tmp_path / "inexistente.csv")


def test_resolver_entrada_dataset_pastas_e_casos_limite(tmp_path):
    pasta_unica = tmp_path / "dataset_unico"
    pasta_unica.mkdir()
    unico_csv = pasta_unica / "sensores.csv"
    unico_csv.write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")
    (pasta_unica / "notas.txt").write_text("texto auxiliar", encoding="utf-8")
    assert resolver_entrada_dataset(pasta_unica) == unico_csv

    pasta_vazia = tmp_path / "pasta_vazia"
    pasta_vazia.mkdir()
    with pytest.raises(ValueError, match="Nenhum arquivo CSV encontrado"):
        resolver_entrada_dataset(pasta_vazia)

    pasta_multiplos = tmp_path / "dataset_multiplo"
    pasta_multiplos.mkdir()
    primeiro = pasta_multiplos / "alfa.csv"
    segundo = pasta_multiplos / "beta.csv"
    primeiro.write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")
    segundo.write_text(AMOSTRA_OUTRA_CSV, encoding="utf-8")

    with pytest.raises(ValueError, match=r"alfa\.csv.*beta\.csv"):
        resolver_entrada_dataset(pasta_multiplos)

    assert resolver_entrada_dataset(pasta_multiplos, arquivo="beta.csv") == segundo

    with pytest.raises(FileNotFoundError, match="não encontrado na pasta"):
        resolver_entrada_dataset(pasta_multiplos, arquivo="nao_existe.csv")

    if hasattr(os, "mkfifo"):
        canal = tmp_path / "canal_especial"
        os.mkfifo(canal)
        with pytest.raises(ValueError, match="Caminho de entrada inválido"):
            resolver_entrada_dataset(canal)


def test_resolver_diretorio_resultados_explicito_e_padrao(tmp_path):
    pasta_dataset = tmp_path / "entrada"
    pasta_dataset.mkdir()
    arquivo_csv = pasta_dataset / "Leitura Final (1).csv"
    arquivo_csv.write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")

    destino_explicito = tmp_path / "meus_resultados"
    assert resolver_diretorio_resultados(arquivo_csv, destino_explicito) == destino_explicito

    pasta_execucao = tmp_path / "trabalho"
    pasta_execucao.mkdir()
    esperado = pasta_execucao / "fit_results_Leitura_Final_1"
    assert resolver_diretorio_resultados(arquivo_csv, diretorio_execucao=pasta_execucao) == esperado
    assert (
        resolver_diretorio_resultados(pasta_dataset, diretorio_execucao=pasta_execucao) == esperado
    )

    with diretorio_atual(pasta_execucao):
        assert resolver_diretorio_resultados(pasta_dataset) == esperado
        assert resolver_diretorio_resultados(arquivo_csv) == esperado


def test_ler_dataset_aceita_pasta_e_expoe_nome_dataset(tmp_path):
    pasta_dataset = tmp_path / "meu_dataset"
    pasta_dataset.mkdir()
    (pasta_dataset / "Medições Diárias.csv").write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")

    perfil, colunas = ler_dataset(pasta_dataset)
    assert perfil["nome_dataset"] == "Medicoes_Diarias"
    assert perfil["linhas"] == 8
    assert len(colunas["medida"]["valores"]) == 8


def test_api_publica_exportacoes_e_importacao_sem_cli(tmp_path):
    esperados = {
        "__version__",
        "analisar_dataset",
        "comparar_distribuicoes",
        "estimate_parameters",
        "evaluate_model_adequacy",
        "instantaneo_catalogo",
        "ler_dataset",
        "listar_familias_disponiveis",
        "normalizar_nome_dataset",
        "plotar_distribuicoes",
        "predict_quantiles",
        "resample_parameter_uncertainty",
        "resolver_diretorio_resultados",
        "resolver_entrada_dataset",
        "resumir_observacoes",
    }
    assert set(distribution_lab.__all__) == esperados
    for nome_simbolo in esperados:
        assert hasattr(distribution_lab, nome_simbolo)

    verificacao = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, distribution_lab; "
                "assert 'distribution_lab.cli' not in sys.modules; "
                "print('ok')"
            ),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verificacao.returncode == 0, verificacao.stderr
    assert verificacao.stdout.strip() == "ok"


def test_api_analisar_dataset_padrao_explicito_e_sem_artefatos(tmp_path):
    pasta_dataset = tmp_path / "dados_usuario"
    pasta_dataset.mkdir()
    (pasta_dataset / "experimento_alpha.csv").write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")

    pasta_execucao = tmp_path / "execucao_padrao"
    pasta_execucao.mkdir()
    with diretorio_atual(pasta_execucao):
        relatorio_padrao = analisar_dataset(
            pasta_dataset,
            colunas=["medida"],
            familias=["norm"],
            trabalhadores=1,
        )
    pasta_padrao = pasta_execucao / "fit_results_experimento_alpha"
    conferir_artefatos_analise(pasta_padrao, relatorio_padrao)

    destino_explicito = tmp_path / "saida_explicita"
    pasta_execucao_explicita = tmp_path / "execucao_explicita"
    pasta_execucao_explicita.mkdir()
    with diretorio_atual(pasta_execucao_explicita):
        relatorio_explicito = analisar_dataset(
            pasta_dataset,
            colunas=["medida"],
            familias=["norm"],
            trabalhadores=1,
            diretorio_resultados=destino_explicito,
        )
    conferir_artefatos_analise(destino_explicito, relatorio_explicito)
    assert not (pasta_execucao_explicita / "fit_results_experimento_alpha").exists()

    pasta_execucao_memoria = tmp_path / "execucao_memoria"
    pasta_execucao_memoria.mkdir()
    with diretorio_atual(pasta_execucao_memoria):
        relatorio_memoria = analisar_dataset(
            pasta_dataset,
            colunas=["medida"],
            familias=["norm"],
            trabalhadores=1,
            salvar_artefatos=False,
        )
    assert "artefatos" not in relatorio_memoria
    assert not (pasta_execucao_memoria / "fit_results_experimento_alpha").exists()
    artefatos_gerados = [
        item for item in pasta_execucao_memoria.iterdir() if not item.name.startswith(".coverage")
    ]
    assert artefatos_gerados == []


def test_api_plotar_distribuicoes_com_pasta_arquivo_e_validacoes(tmp_path):
    pasta_dataset = tmp_path / "pasta_plot"
    pasta_dataset.mkdir()
    arquivo_csv = pasta_dataset / "serie_sensor.csv"
    arquivo_csv.write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")

    pasta_execucao = tmp_path / "execucao_plot"
    pasta_execucao.mkdir()
    with diretorio_atual(pasta_execucao):
        saida_pasta = plotar_distribuicoes(
            pasta_dataset,
            "medida",
            "continuo",
            ["norm"],
        )
        pasta_esperada = pasta_execucao / "fit_results_serie_sensor"
        assert Path(saida_pasta["diretorio"]).is_relative_to(pasta_esperada)
        assert Path(saida_pasta["arquivos"]["pdf"]).is_file()
        assert Path(saida_pasta["arquivos"]["cdf"]).is_file()
        assert Path(saida_pasta["arquivos"]["pdf_cdf"]).is_file()

        saida_com_caminho = plotar_distribuicoes(
            [1.2, 2.1, 2.8, 3.5, 4.1, 4.9],
            "medida",
            "continuo",
            ["norm"],
            caminho_dataset=arquivo_csv,
        )
        assert Path(saida_com_caminho["diretorio"]).is_relative_to(pasta_esperada)

        saida_por_nome = plotar_distribuicoes(
            [1.2, 2.1, 2.8, 3.5, 4.1, 4.9],
            "coluna_livre",
            "continuo",
            ["norm"],
        )
        assert Path(saida_por_nome["diretorio"]).is_relative_to(
            pasta_execucao / "fit_results_coluna_livre"
        )

        destino_customizado = tmp_path / "plot_customizado"
        saida_customizada = plotar_distribuicoes(
            arquivo_csv,
            "medida",
            "continuo",
            ["norm"],
            diretorio_resultados=destino_customizado,
        )
        assert Path(saida_customizada["diretorio"]).is_relative_to(destino_customizado)

    with pytest.raises(ValueError, match="não existe no cabeçalho"):
        plotar_distribuicoes(
            arquivo_csv,
            "coluna_inexistente",
            "continuo",
            ["norm"],
            diretorio_resultados=tmp_path / "erro_coluna",
        )

    csv_invalido = tmp_path / "com_ausencia.csv"
    csv_invalido.write_text("medida,outra\n1.2,1\n,2\n3.4,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ausentes, textuais ou não finitos"):
        plotar_distribuicoes(
            csv_invalido,
            "medida",
            "continuo",
            ["norm"],
            diretorio_resultados=tmp_path / "erro_valores",
        )


def test_cli_analisar_com_pasta_multiplos_arquivos_e_pasta_vazia(tmp_path):
    pasta_unica = tmp_path / "entrada_unica"
    pasta_unica.mkdir()
    (pasta_unica / "amostra_cli.csv").write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")

    trabalho_unico = tmp_path / "trabalho_unico"
    trabalho_unico.mkdir()
    proc_unico = executar_cli(
        [
            "analisar",
            str(pasta_unica),
            "--colunas",
            "medida",
            "--familias",
            "norm",
            "--formato",
            "json",
            "--sem-progresso",
            "--log",
            str(trabalho_unico / "log.jsonl"),
        ],
        trabalho_unico,
    )
    assert proc_unico.returncode == 0, proc_unico.stderr
    analise_unica = json.loads(proc_unico.stdout)["resultado"]
    conferir_artefatos_analise(trabalho_unico / "fit_results_amostra_cli", analise_unica)

    pasta_multiplos = tmp_path / "entrada_multipla"
    pasta_multiplos.mkdir()
    (pasta_multiplos / "primeiro.csv").write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")
    (pasta_multiplos / "outro.csv").write_text(AMOSTRA_OUTRA_CSV, encoding="utf-8")

    trabalho_multiplo = tmp_path / "trabalho_multiplo"
    trabalho_multiplo.mkdir()
    proc_multiplo = executar_cli(
        [
            "analisar",
            str(pasta_multiplos),
            "--arquivo",
            "outro.csv",
            "--colunas",
            "medida",
            "--familias",
            "norm",
            "--formato",
            "json",
            "--sem-progresso",
            "--log",
            str(trabalho_multiplo / "log.jsonl"),
        ],
        trabalho_multiplo,
    )
    assert proc_multiplo.returncode == 0, proc_multiplo.stderr
    analise_multipla = json.loads(proc_multiplo.stdout)["resultado"]
    conferir_artefatos_analise(trabalho_multiplo / "fit_results_outro", analise_multipla)
    assert analise_multipla["perfil"]["nome_dataset"] == "outro"

    pasta_vazia = tmp_path / "entrada_vazia"
    pasta_vazia.mkdir()
    proc_vazia = executar_cli(
        [
            "analisar",
            str(pasta_vazia),
            "--colunas",
            "medida",
            "--sem-progresso",
            "--log",
            str(tmp_path / "log_vazia.jsonl"),
        ],
        tmp_path,
    )
    assert proc_vazia.returncode == 2
    assert "Nenhum arquivo CSV encontrado" in proc_vazia.stderr


def test_cli_comparar_e_plotar_com_pasta_e_arquivo(tmp_path):
    pasta_unica = tmp_path / "pasta_comparar"
    pasta_unica.mkdir()
    (pasta_unica / "dados_pasta.csv").write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")

    proc_comparar_pasta = executar_cli(
        [
            "comparar",
            str(pasta_unica),
            "--coluna",
            "medida",
            "--familias",
            "norm",
            "--formato",
            "json",
            "--sem-progresso",
            "--log",
            str(tmp_path / "comp_pasta.jsonl"),
        ],
        tmp_path,
    )
    assert proc_comparar_pasta.returncode == 0, proc_comparar_pasta.stderr
    resultado_pasta = json.loads(proc_comparar_pasta.stdout)["resultado"]
    assert resultado_pasta["resumo"]["ajustes_elegiveis"] == 1
    assert Path(resultado_pasta["amostra"]["arquivo"]).name == "dados_pasta.csv"

    pasta_multiplos = tmp_path / "pasta_comparar_multiplos"
    pasta_multiplos.mkdir()
    (pasta_multiplos / "um.csv").write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")
    (pasta_multiplos / "dois.csv").write_text(AMOSTRA_OUTRA_CSV, encoding="utf-8")

    proc_comparar_arquivo = executar_cli(
        [
            "comparar",
            str(pasta_multiplos),
            "--arquivo",
            "dois.csv",
            "--coluna",
            "medida",
            "--familias",
            "norm",
            "--formato",
            "json",
            "--sem-progresso",
            "--log",
            str(tmp_path / "comp_arquivo.jsonl"),
        ],
        tmp_path,
    )
    assert proc_comparar_arquivo.returncode == 0, proc_comparar_arquivo.stderr
    resultado_arquivo = json.loads(proc_comparar_arquivo.stdout)["resultado"]
    assert Path(resultado_arquivo["amostra"]["arquivo"]).name == "dois.csv"
    assert resultado_arquivo["configuracao"]["tamanho_amostral"] == 6

    trabalho_plot = tmp_path / "trabalho_plot"
    trabalho_plot.mkdir()
    proc_plotar = executar_cli(
        [
            "plotar",
            str(pasta_unica),
            "--coluna",
            "medida",
            "--familias",
            "norm",
            "--sem-progresso",
            "--log",
            str(trabalho_plot / "plot.jsonl"),
        ],
        trabalho_plot,
    )
    assert proc_plotar.returncode == 0, proc_plotar.stderr
    pasta_plot_padrao = trabalho_plot / "fit_results_dados_pasta"
    assert pasta_plot_padrao.is_dir()
    assert len(list(pasta_plot_padrao.rglob("*.png"))) == 3
    assert len(list(pasta_plot_padrao.rglob("plotagem.json"))) == 1


def test_pn03_tipo_discreto_sobre_amostra_fracionaria_em_api_e_cli(tmp_path):
    pasta_dataset = tmp_path / "amostra_fracionaria"
    pasta_dataset.mkdir()
    (pasta_dataset / "fracoes.csv").write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")

    comparacao_api = comparar_distribuicoes(
        [1.2, 2.1, 2.8, 3.5],
        familias=["poisson", "geom"],
        tipo="discreto",
        trabalhadores=1,
    )
    assert comparacao_api["resumo"]["ajustes_elegiveis"] == 0
    assert len(comparacao_api["tentativas"]) == 2
    for tentativa in comparacao_api["tentativas"]:
        assert tentativa["estado"] == "incompativel"
        assert any(
            criterio["codigo"] == "suporte_inteiro"
            and criterio["bloqueante"]
            and not criterio["atendido"]
            and criterio["observacoes_fracionarias"] == 4
            for criterio in tentativa["criterios_decisao"]
        )

    trabalho_cli = tmp_path / "trabalho_pn03"
    trabalho_cli.mkdir()
    proc_comparar = executar_cli(
        [
            "comparar",
            str(pasta_dataset),
            "--coluna",
            "medida",
            "--tipo",
            "discreto",
            "--familias",
            "poisson",
            "geom",
            "--formato",
            "json",
            "--sem-progresso",
            "--log",
            str(trabalho_cli / "comparar.jsonl"),
        ],
        trabalho_cli,
    )
    assert proc_comparar.returncode == 3, proc_comparar.stderr
    payload_comparar = json.loads(proc_comparar.stdout)["resultado"]
    assert payload_comparar["resumo"]["ajustes_elegiveis"] == 0
    for tentativa in payload_comparar["tentativas"]:
        assert tentativa["estado"] == "incompativel"
        assert any(
            criterio["codigo"] == "suporte_inteiro" and not criterio["atendido"]
            for criterio in tentativa["criterios_decisao"]
        )

    proc_analisar = executar_cli(
        [
            "analisar",
            str(pasta_dataset),
            "--colunas",
            "medida",
            "--tipo",
            "discreto",
            "--familias",
            "poisson",
            "geom",
            "--formato",
            "json",
            "--sem-progresso",
            "--log",
            str(trabalho_cli / "analisar.jsonl"),
        ],
        trabalho_cli,
    )
    assert proc_analisar.returncode == 3, proc_analisar.stderr
    payload_analisar = json.loads(proc_analisar.stdout)["resultado"]
    coluna_analisada = payload_analisar["colunas"]["medida"]
    assert coluna_analisada["estado"] == "sem_ajuste_elegivel"
    for tentativa in coluna_analisada["comparacao"]["tentativas"]:
        assert tentativa["estado"] == "incompativel"
        assert any(
            criterio["codigo"] == "suporte_inteiro" and not criterio["atendido"]
            for criterio in tentativa["criterios_decisao"]
        )
    assert (trabalho_cli / "fit_results_fracoes").is_dir()


def test_resolver_entrada_dataset_bloqueia_traversal_caminho_absoluto_e_diretorio_divergente(
    tmp_path,
):
    pasta_dataset = tmp_path / "pasta_segura"
    pasta_dataset.mkdir()
    arquivo_interno = pasta_dataset / "medidas.csv"
    arquivo_interno.write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")

    arquivo_fora = tmp_path / "fora.csv"
    arquivo_fora.write_text(AMOSTRA_OUTRA_CSV, encoding="utf-8")

    outra_pasta = tmp_path / "outra_pasta"
    outra_pasta.mkdir()
    arquivo_mesmo_nome = outra_pasta / "medidas.csv"
    arquivo_mesmo_nome.write_text(AMOSTRA_OUTRA_CSV, encoding="utf-8")

    with pytest.raises(ValueError, match="caminho relativo"):
        resolver_entrada_dataset(pasta_dataset, arquivo=str(arquivo_interno.resolve()))

    with pytest.raises(ValueError, match="escapar da pasta"):
        resolver_entrada_dataset(pasta_dataset, arquivo="../fora.csv")

    with pytest.raises(ValueError, match="pasta de dataset"):
        resolver_entrada_dataset(arquivo_interno, arquivo=str(arquivo_mesmo_nome))


def test_resolver_diretorio_resultados_rejeita_vazio_ou_espacos(tmp_path):
    arquivo_csv = tmp_path / "amostra.csv"
    arquivo_csv.write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")

    for destino_invalido in ("", "   "):
        with pytest.raises(ValueError, match="caminho válido"):
            resolver_diretorio_resultados(arquivo_csv, destino_invalido)


def test_fachada_fitcdf_expoe_api_identica_sem_cli_e_suporta_modulo_cli(tmp_path):
    assert list(fitcdf.__all__) == list(distribution_lab.__all__)
    for nome_simbolo in distribution_lab.__all__:
        assert getattr(fitcdf, nome_simbolo) is getattr(distribution_lab, nome_simbolo)

    verificacao_import = subprocess.run(
        [
            sys.executable,
            "-c",
            ("import sys, fitcdf; assert 'distribution_lab.cli' not in sys.modules; print('ok')"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verificacao_import.returncode == 0, verificacao_import.stderr
    assert verificacao_import.stdout.strip() == "ok"

    verificacao_versao = subprocess.run(
        [sys.executable, "-m", "fitcdf", "--versao"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verificacao_versao.returncode == 0, verificacao_versao.stderr
    assert verificacao_versao.stdout.strip() == distribution_lab.__version__


def test_plotar_distribuicoes_tupla_e_rejeicoes_de_entrada(tmp_path):
    destino_tupla = tmp_path / "plot_tupla"
    saida_tupla = plotar_distribuicoes(
        [1.2, 2.1, 2.8, 3.5, 4.1, 4.9],
        "medida",
        "continuo",
        ("norm",),
        diretorio_resultados=destino_tupla,
    )
    assert saida_tupla["sucesso"]
    assert Path(saida_tupla["diretorio"]).is_relative_to(destino_tupla)
    assert Path(saida_tupla["arquivos"]["pdf"]).is_file()

    with pytest.raises(ValueError, match="pelo menos uma família"):
        plotar_distribuicoes(
            [1.2, 2.1, 2.8, 3.5],
            "medida",
            "continuo",
            (),
            diretorio_resultados=tmp_path / "erro_vazia",
        )

    with pytest.raises(ValueError, match=f"no máximo {MAXIMO_FAMILIAS}"):
        plotar_distribuicoes(
            [1.2, 2.1, 2.8, 3.5],
            "medida",
            "continuo",
            ("norm",) * (MAXIMO_FAMILIAS + 1),
            diretorio_resultados=tmp_path / "erro_excesso",
        )

    with pytest.raises(ValueError, match="não vazias"):
        plotar_distribuicoes(
            [],
            "medida",
            "continuo",
            ("norm",),
            diretorio_resultados=tmp_path / "erro_observacoes",
        )

    with pytest.raises(ValueError, match="Formato de imagem inválido"):
        plotar_distribuicoes(
            [1.2, 2.1, 2.8, 3.5],
            "medida",
            "continuo",
            ("norm",),
            formato="bmp",
            diretorio_resultados=tmp_path / "erro_formato",
        )


def test_cli_alias_compare_com_formato_csv_retorna_tabela_delimitada_por_ponto_e_virgula(tmp_path):
    arquivo_csv = tmp_path / "amostra_alias.csv"
    arquivo_csv.write_text(AMOSTRA_CONTINUA_CSV, encoding="utf-8")

    processo = executar_cli(
        [
            "compare",
            str(arquivo_csv),
            "--coluna",
            "medida",
            "--familias",
            "norm",
            "--formato",
            "csv",
            "--sem-progresso",
            "--log",
            str(tmp_path / "compare_csv.jsonl"),
        ],
        tmp_path,
    )
    assert processo.returncode == 0, processo.stderr
    linhas_saida = [linha for linha in processo.stdout.splitlines() if linha.strip()]
    assert linhas_saida[0].startswith("familia;nome;")
    assert any(linha.startswith("norm;") for linha in linhas_saida[1:])
    assert "ANÁLISE CONCLUÍDA" not in processo.stdout
