"""Exemplo prático de uso da biblioteca `fitcdf` em Python.

Demonstra três fluxos principais prontos para adaptação ao dataset do usuário:
1. Análise de arquivo CSV ou pasta de dataset sem informar pasta de resultados
   (cria e salva obrigatoriamente em `./fit_results_<nomedataset>`).
2. Análise indicando explicitamente uma pasta personalizada via `diretorio_resultados`.
3. Comparação direta de observações em memória com `comparar_distribuicoes` e
   plotagem seletiva com `plotar_distribuicoes`.

Exemplos de execução:
    python examples/usar_biblioteca.py
    python examples/usar_biblioteca.py --entrada meus_dados/vendas.csv --coluna valor
    python examples/usar_biblioteca.py --entrada meus_dados --arquivo vendas.csv \\
        --coluna valor --resultados minhas_saidas --familias lognorm gamma norm
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fitcdf import (
    analisar_dataset,
    comparar_distribuicoes,
    plotar_distribuicoes,
)

RAIZ_REPOSITORIO = Path(__file__).resolve().parent.parent
DATASET_EXEMPLO_PADRAO = RAIZ_REPOSITORIO / "examples" / "observations.csv"
COLUNA_EXEMPLO_PADRAO = "value"
FAMILIAS_EXEMPLO_PADRAO = ("lognorm", "gamma", "norm")


def formatar_metrica(valor: float | None) -> str:
    """Formatar valor numérico ou indicar ausência."""
    if valor is None:
        return "não disponível"
    return f"{valor:.6g}"


def extrair_vencedor_ranking(comparacao: dict[str, Any]) -> dict[str, Any] | None:
    """Retornar o primeiro ajuste elegível da classificação principal."""
    for grupo in comparacao.get("classificacoes", []):
        ajustes = grupo.get("ajustes", [])
        if ajustes:
            return ajustes[0]
    return None


def exibir_resumo_comparacao(titulo: str, comparacao: dict[str, Any]) -> None:
    """Imprimir o vencedor do ranking com AIC e estatística KS."""
    print(f"\n=== {titulo} ===")
    vencedor = extrair_vencedor_ranking(comparacao)
    if vencedor is None:
        print("Nenhum ajuste elegível encontrado para as famílias solicitadas.")
        return

    estatistica_ks = vencedor.get("diagnosticos", {}).get("ks", {}).get("estatistica")
    nome_exibicao = vencedor.get("nome", vencedor["familia"])
    print(f"Vencedora do ranking: {vencedor['familia']} ({nome_exibicao})")
    print(f"  AIC: {formatar_metrica(vencedor.get('aic'))}")
    print(f"  KS : {formatar_metrica(estatistica_ks)}")


def exibir_artefatos_analise(relatorio: dict[str, Any], coluna: str) -> None:
    """Listar caminhos exatos dos relatórios e gráficos gerados por `analisar_dataset`."""
    artefatos = relatorio.get("artefatos")
    if not artefatos:
        print("Artefatos em disco: desativados (`salvar_artefatos=False`).")
        return

    pasta_execucao = Path(artefatos["diretorio"])
    pasta_feature = Path(artefatos["features"][coluna])
    print(f"Pasta da execução : {pasta_execucao}")
    print(f"Relatório Markdown: {pasta_feature / 'relatorio.md'}")
    print(f"Tabela CSV        : {pasta_feature / 'resultados.csv'}")
    print(f"Resultado JSON    : {pasta_feature / 'resultado.json'}")
    for nome_grafico in ("pdf.png", "cdf.png", "densidade.png", "acumulada.png"):
        caminho_grafico = pasta_feature / nome_grafico
        if caminho_grafico.exists():
            print(f"Gráfico gerado    : {caminho_grafico}")


def executar_uso_pasta_padrao(
    entrada: Path,
    coluna: str,
    arquivo: str | None,
    familias: Sequence[str],
) -> dict[str, Any]:
    """Uso 1: analisar CSV/pasta sem `diretorio_resultados` (`./fit_results_<nomedataset>`)."""
    relatorio = analisar_dataset(
        entrada,
        arquivo=arquivo,
        colunas=[coluna],
        familias=list(familias),
        tipo="ambos",
        metodo="verossimilhanca",
        criterio="aic",
        semente=20261028,
        tempo_limite=30,
        trabalhadores=1,
    )
    resultado_coluna = relatorio["colunas"][coluna]
    if "comparacao" in resultado_coluna:
        exibir_resumo_comparacao(
            "Uso 1 — Dataset com pasta padrão (./fit_results_<nomedataset>)",
            resultado_coluna["comparacao"],
        )
    else:
        print(
            f"\nUso 1 — Coluna '{coluna}' terminou com estado '{resultado_coluna['estado']}': "
            f"{resultado_coluna.get('motivo', '')}"
        )
    exibir_artefatos_analise(relatorio, coluna)
    return relatorio


def executar_uso_pasta_personalizada(
    entrada: Path,
    coluna: str,
    arquivo: str | None,
    diretorio_resultados: Path,
    familias: Sequence[str],
) -> dict[str, Any]:
    """Uso 2: analisar CSV/pasta gravando em `diretorio_resultados` escolhido pelo usuário."""
    relatorio = analisar_dataset(
        entrada,
        arquivo=arquivo,
        colunas=[coluna],
        diretorio_resultados=diretorio_resultados,
        familias=list(familias),
        tipo="ambos",
        metodo="verossimilhanca",
        criterio="aic",
        semente=20261028,
        tempo_limite=30,
        trabalhadores=1,
    )
    resultado_coluna = relatorio["colunas"][coluna]
    if "comparacao" in resultado_coluna:
        exibir_resumo_comparacao(
            f"Uso 2 — Dataset com pasta personalizada ({diretorio_resultados})",
            resultado_coluna["comparacao"],
        )
    else:
        print(
            f"\nUso 2 — Coluna '{coluna}' terminou com estado '{resultado_coluna['estado']}': "
            f"{resultado_coluna.get('motivo', '')}"
        )
    exibir_artefatos_analise(relatorio, coluna)
    return relatorio


def executar_uso_em_memoria_e_plotagem(
    familias: Sequence[str],
    diretorio_plotagem: Path | None = None,
) -> dict[str, Any]:
    """Uso 3: comparar observações em memória e gerar gráficos seletivos."""
    amostra_em_memoria = [0.4, 0.8, 1.1, 1.7, 2.1, 2.9, 3.8, 5.2, 6.4, 8.1]
    comparacao = comparar_distribuicoes(
        amostra_em_memoria,
        familias=list(familias),
        tipo="ambos",
        metodo="verossimilhanca",
        criterio="aic",
        semente=20261028,
        tempo_limite=30,
        trabalhadores=1,
    )
    exibir_resumo_comparacao(
        "Uso 3 — Comparação em memória + plotagem seletiva",
        comparacao,
    )
    vencedor = extrair_vencedor_ranking(comparacao)
    tipo_vencedor = vencedor["tipo"] if vencedor is not None else None
    tentativas_plotagem = (
        [
            tentativa
            for tentativa in comparacao["tentativas"]
            if tentativa.get("tipo") == tipo_vencedor
        ]
        if tipo_vencedor is not None
        else comparacao["tentativas"]
    )
    resultado_plotagem = plotar_distribuicoes(
        amostra_em_memoria,
        "amostra_em_memoria",
        comparacao,
        tentativas_plotagem,
        diretorio_resultados=diretorio_plotagem,
        formato="png",
    )
    print(f"Pasta da plotagem : {resultado_plotagem['diretorio']}")
    for chave_artefato, caminho_artefato in resultado_plotagem["arquivos"].items():
        print(f"  {chave_artefato:<11}: {caminho_artefato}")
    return resultado_plotagem


def construir_parser() -> argparse.ArgumentParser:
    """Construir parser de argumentos opcionais para adaptar o exemplo ao próprio dataset."""
    parser = argparse.ArgumentParser(
        description=(
            "Demonstra o uso da API Python de fitcdf em arquivos CSV, "
            "pastas de datasets e observações em memória."
        )
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=DATASET_EXEMPLO_PADRAO,
        help=(
            "Caminho do arquivo CSV ou da pasta do dataset "
            f"(padrão: {DATASET_EXEMPLO_PADRAO.relative_to(RAIZ_REPOSITORIO)})."
        ),
    )
    parser.add_argument(
        "--coluna",
        default=COLUNA_EXEMPLO_PADRAO,
        help=f"Coluna numérica para avaliar a aderência (padrão: {COLUNA_EXEMPLO_PADRAO}).",
    )
    parser.add_argument(
        "--arquivo",
        default=None,
        help="Nome do arquivo CSV quando --entrada for uma pasta com mais de um CSV.",
    )
    parser.add_argument(
        "--resultados",
        type=Path,
        default=Path("resultados_personalizados_exemplo"),
        help=(
            "Pasta personalizada usada no Uso 2 e na plotagem do Uso 3 "
            "(padrão: ./resultados_personalizados_exemplo)."
        ),
    )
    parser.add_argument(
        "--familias",
        nargs="+",
        default=list(FAMILIAS_EXEMPLO_PADRAO),
        help="Famílias candidatas para comparação (padrão: lognorm gamma norm).",
    )
    return parser


def main(argumentos: Sequence[str] | None = None) -> None:
    """Executar os três exemplos de uso da biblioteca."""
    opcoes = construir_parser().parse_args(argumentos)

    executar_uso_pasta_padrao(
        entrada=opcoes.entrada,
        coluna=opcoes.coluna,
        arquivo=opcoes.arquivo,
        familias=opcoes.familias,
    )
    executar_uso_pasta_personalizada(
        entrada=opcoes.entrada,
        coluna=opcoes.coluna,
        arquivo=opcoes.arquivo,
        diretorio_resultados=opcoes.resultados,
        familias=opcoes.familias,
    )
    executar_uso_em_memoria_e_plotagem(
        familias=opcoes.familias,
        diretorio_plotagem=opcoes.resultados,
    )


if __name__ == "__main__":
    main()
