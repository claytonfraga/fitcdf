"""Plotagem sob demanda das distribuições escolhidas sobre os dados reais."""

import json
import math
import warnings
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy

from distribution_lab.dados import (
    ler_dataset,
    normalizar_nome_dataset,
    resolver_diretorio_resultados,
    resolver_entrada_dataset,
)
from distribution_lab.diagnosticos import (
    analisar_kolmogorov_smirnov,
    congelar_distribuicao,
)
from distribution_lab.relatorios import (
    COR_GRADE,
    COR_TINTA,
    ESTILOS_LINHA,
    PALETA_MODELOS,
    configurar_figura,
    desenhar_amostra,
    estilizar_eixo,
    nome_seguro,
    resumir_cabecalho,
    texto_celula,
)
from distribution_lab.semantica import descrever_metricas_modelo, descrever_parametros_modelo

__all__ = [
    "carregar_tentativas_de_resultado",
    "plotar_distribuicoes",
    "marcar_distancia_ks",
    "MAXIMO_FAMILIAS",
]

MAXIMO_FAMILIAS = 10


def carregar_tentativas_de_resultado(caminho, familias):
    """Ler tentativas ajustadas de um resultado.json do `analisar`, sem reajuste."""
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    comparacao = dados.get("comparacao")
    if not comparacao:
        raise ValueError("O arquivo de resultado não contém comparação de distribuições.")
    disponiveis = {
        tentativa["familia"]: tentativa
        for tentativa in comparacao["tentativas"]
        if tentativa["metodo"] == comparacao["configuracao"]["metodo"]
        or comparacao["configuracao"]["metodo"] == "todos"
    }
    encontradas = [disponiveis[familia] for familia in familias if familia in disponiveis]
    ausentes = [familia for familia in familias if familia not in disponiveis]
    return comparacao, encontradas, ausentes


def _rotulo(indice, tentativa, ranking):
    ajuste = ranking.get((tentativa["familia"], tentativa["metodo"]))
    sufixo = f", AIC={tentativa['aic']:.4g}" if tentativa.get("aic") is not None else ""
    if ajuste and ajuste.get("suporte_relativo") is not None:
        sufixo += f", w={100 * ajuste['suporte_relativo']:.1f}%"
    if not ajuste:
        sufixo += ", fora do ranking"
    return f"{indice}. {tentativa.get('nome', tentativa['familia'])}{sufixo}"


def _desenhar_pdf(eixo, amostra, tipo, curvas, pontos, nome):
    desenhar_amostra(eixo, amostra, tipo)
    if tipo == "continuo":
        eixo.plot(
            amostra if len(amostra) <= 300 else numpy.quantile(amostra, numpy.linspace(0, 1, 300)),
            numpy.zeros(min(len(amostra), 300)),
            "|",
            color="#0F172A",
            alpha=0.35,
            markersize=6,
            label="Observações reais (rug)",
        )
    for rotulo, modelo, cor, estilo in curvas:
        if tipo == "discreto":
            inteiros = numpy.unique(numpy.rint(pontos))
            eixo.plot(
                inteiros,
                modelo.pmf(inteiros),
                marker="o",
                markersize=4,
                linestyle=estilo,
                color=cor,
                linewidth=1.5,
                label=rotulo,
            )
        else:
            eixo.plot(
                pontos, modelo.pdf(pontos), linestyle=estilo, color=cor, linewidth=1.8, label=rotulo
            )
    estilizar_eixo(
        eixo,
        "Função densidade (PDF)" if tipo == "continuo" else "Função de massa (PMF)",
        f"Valores de {nome}",
        "Densidade f(x)" if tipo == "continuo" else "P(X = x)",
    )
    eixo.legend(
        fontsize=7.5, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=COR_GRADE
    )


def marcar_distancia_ks(eixo, analise_ks, nome_distribuicao="modelo", cor="#DC2626"):
    """Renderizar a marcação visual da distância de Kolmogorov-Smirnov no gráfico da CDF.

    Insere o segmento vertical, pontos terminais e anotação estilizada conforme Especificação 007.
    """
    if not analise_ks or not math.isfinite(analise_ks.get("d_ks", float("nan"))):
        return

    x_crit = analise_ks["ponto_critico_x"]
    y_min = min(analise_ks["empirica_critica"], analise_ks["teorica_critica"])
    y_max = max(analise_ks["empirica_critica"], analise_ks["teorica_critica"])
    d_ks = analise_ks["d_ks"]

    # Segmento vertical conectando teorica e empirica no ponto critico
    eixo.plot(
        [x_crit, x_crit],
        [y_min, y_max],
        color=cor,
        linewidth=2.2,
        solid_capstyle="round",
        marker="_",
        markersize=9,
        markeredgewidth=2.0,
        label=f"Distância KS máx. ({nome_distribuicao}: D={d_ks:.4f})",
        zorder=6,
    )
    eixo.plot(
        [x_crit, x_crit],
        [y_min, y_max],
        "o",
        color=cor,
        markersize=4.0,
        zorder=7,
    )

    y_mid = (y_min + y_max) / 2.0
    texto = f"KS: D = {d_ks:.4f}\nem x = {x_crit:.4g}"
    eixo.text(
        x_crit,
        y_mid,
        f"  {texto}",
        fontsize=7.5,
        color="#7F1D1D",
        verticalalignment="center",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="#FEF2F2",
            edgecolor=cor,
            alpha=0.9,
            linewidth=0.8,
        ),
        zorder=8,
    )


def _desenhar_cdf(eixo, amostra, curvas, pontos, nome, tipo="continuo", marcar_ks=True):
    tamanho = len(amostra)
    valores, contagens = numpy.unique(amostra, return_counts=True)
    acumulada = numpy.cumsum(contagens) / tamanho
    banda = min(1.0, math.sqrt(math.log(2.0 / 0.05) / (2.0 * tamanho)))
    eixo.fill_between(
        valores,
        numpy.clip(acumulada - banda, 0, 1),
        numpy.clip(acumulada + banda, 0, 1),
        step="post",
        color="#E2E8F0",
        alpha=0.7,
        label=f"Banda DKW 95% (±{banda:.3f})",
    )
    eixo.step(
        valores,
        acumulada,
        where="post",
        color=COR_TINTA,
        linewidth=1.9,
        label="Dados reais acumulados (ECDF)",
        zorder=5,
    )
    for rotulo, modelo, cor, estilo in curvas:
        eixo.plot(
            pontos, modelo.cdf(pontos), linestyle=estilo, color=cor, linewidth=1.6, label=rotulo
        )

    analise_menor_ks = None
    if marcar_ks and curvas:
        melhor_d = float("inf")
        melhor_analise = None
        melhor_rotulo = ""
        for rotulo, modelo, _cor, _estilo in curvas:
            try:
                analise = analisar_kolmogorov_smirnov(amostra, modelo, tipo=tipo)
                if analise["d_ks"] < melhor_d:
                    melhor_d = analise["d_ks"]
                    melhor_analise = analise
                    melhor_rotulo = rotulo.split(". ")[-1].split(",")[0].strip()
            except (ValueError, TypeError, KeyError, IndexError, FloatingPointError) as condicao:
                warnings.warn(
                    f"Não foi possível marcar a distância KS de {rotulo}: {condicao}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        if melhor_analise:
            marcar_distancia_ks(
                eixo, melhor_analise, nome_distribuicao=f"menor KS exibido · {melhor_rotulo}"
            )
            analise_menor_ks = melhor_analise

    estilizar_eixo(
        eixo,
        "Função de distribuição acumulada (CDF)",
        f"Valores de {nome}",
        "Probabilidade acumulada F(x)",
    )
    eixo.set_ylim(-0.02, 1.02)
    eixo.legend(fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor=COR_GRADE)
    return analise_menor_ks


def _escrever_parametros(caminho, nome, tentativas, ranking, ausentes, falhas):
    linhas = [f"# Distribuições escolhidas — {texto_celula(nome)}", ""]
    for tentativa in tentativas:
        ajuste = ranking.get((tentativa["familia"], tentativa["metodo"]))
        linhas.extend(
            [
                f"## {tentativa.get('nome', tentativa['familia'])} (`{tentativa['familia']}`)",
                "",
                "| Parâmetro | Rótulo | Valor | Natureza | Significado |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for item in descrever_parametros_modelo(
            tentativa["parametros"], tentativa.get("limites"), tentativa["familia"]
        ):
            linhas.append(
                f"| `{item['parametro']}` | {item['rotulo']} | {texto_celula(item['valor'])} | "
                f"{item['natureza']} | {item['significado']} |"
            )
        linhas.extend(["", "| Métrica | Valor | Significado |", "| --- | --- | --- |"])
        for item in descrever_metricas_modelo(tentativa, ajuste):
            linhas.append(
                f"| {item['rotulo']} | {texto_celula(item['valor'])} | {item['significado']} |"
            )
        linhas.append("")
    for familia in ausentes:
        linhas.append(f"- `{familia}`: ausente do arquivo de resultado; ignorada.")
    for tentativa in falhas:
        linhas.append(f"- `{tentativa['familia']}`: {texto_celula(tentativa.get('motivo'))}")
    linhas.extend(
        [
            "",
            "Δ e pesos de Akaike são relativos apenas às distribuições escolhidas nesta "
            "plotagem. Referências: R2, R5, R7–R10 em `docs/references.md`.",
            "",
        ]
    )
    caminho.write_text("\n".join(linhas), encoding="utf-8")


def plotar_distribuicoes(
    observacoes,
    nome,
    comparacao,
    tentativas,
    destino=None,
    formato="png",
    ausentes=(),
    marcar_ks=True,
    *,
    caminho_dataset=None,
    arquivo=None,
    diretorio_resultados=None,
    separador=None,
    decimal=".",
):
    """Gerar pdf, cdf e pdf_cdf com dados reais e curvas das famílias escolhidas."""
    if formato not in {"png", "pdf", "svg"}:
        raise ValueError("Formato de imagem inválido; use png, pdf ou svg.")
    caminho_resolvido: Path | None = None
    if isinstance(observacoes, (str, Path)):
        caminho_resolvido = resolver_entrada_dataset(observacoes, arquivo=arquivo)
        _perfil, colunas_lidas = ler_dataset(
            caminho_resolvido, separador=separador, decimal=decimal
        )
        if nome not in colunas_lidas:
            raise ValueError(f"A coluna '{nome}' não existe no cabeçalho do CSV.")
        coluna_lida = colunas_lidas[nome]
        if coluna_lida["ausentes"] or coluna_lida["nao_numericos"] or coluna_lida["nao_finitos"]:
            raise ValueError(
                f"A coluna '{nome}' tem valores ausentes, textuais ou não finitos; "
                "nenhuma linha é descartada silenciosamente."
            )
        observacoes_valores = coluna_lida["valores"]
    else:
        observacoes_valores = observacoes
        if caminho_dataset is not None:
            caminho_resolvido = resolver_entrada_dataset(caminho_dataset, arquivo=arquivo)

    amostra = numpy.sort(numpy.asarray(observacoes_valores, dtype=float))
    if amostra.size == 0:
        raise ValueError("Informe observações numéricas não vazias para plotagem.")

    destino_solicitado = diretorio_resultados if diretorio_resultados is not None else destino
    if destino_solicitado is not None:
        destino_efetivo = Path(destino_solicitado)
    elif caminho_resolvido is not None:
        destino_efetivo = resolver_diretorio_resultados(caminho_resolvido, None)
    else:
        destino_efetivo = Path.cwd() / f"fit_results_{normalizar_nome_dataset(nome)}"

    if (
        isinstance(comparacao, str)
        and isinstance(tentativas, Sequence)
        and not isinstance(tentativas, (str, bytes))
        and (not tentativas or isinstance(tentativas[0], str))
    ):
        from distribution_lab.comparacao import comparar_distribuicoes

        familias_solicitadas = list(tentativas)
        if not familias_solicitadas or "todas" in familias_solicitadas:
            raise ValueError(
                "Informe pelo menos uma família explícita para plotagem; "
                "'todas' não é aceito em plotar."
            )
        if len(familias_solicitadas) > MAXIMO_FAMILIAS:
            raise ValueError(f"Use no máximo {MAXIMO_FAMILIAS} famílias por gráfico.")
        tipo_solicitado = comparacao
        comp = comparar_distribuicoes(
            observacoes_valores, tipo=tipo_solicitado, familias=familias_solicitadas
        )
        comparacao = comp
        tentativas = comp["tentativas"]

    ranking = {
        (ajuste["familia"], ajuste["metodo"]): ajuste
        for grupo in comparacao.get("classificacoes", [])
        for ajuste in grupo["ajustes"]
    }
    ajustadas = [
        tentativa
        for tentativa in tentativas
        if tentativa["estado"] == "ajustada" and tentativa.get("parametros")
    ]
    falhas = [tentativa for tentativa in tentativas if tentativa not in ajustadas]
    ajustadas.sort(
        key=lambda tentativa: (
            tentativa.get("aic") is None,
            tentativa.get("aic") or 0.0,
            tentativa["familia"],
        )
    )
    tipo = ajustadas[0]["tipo"] if ajustadas else "continuo"
    margem = 0.05 * max(float(amostra[-1] - amostra[0]), 1e-9)
    pontos = numpy.linspace(float(amostra[0]) - margem, float(amostra[-1]) + margem, 600)
    curvas = []
    for indice, tentativa in enumerate(ajustadas, 1):
        modelo = congelar_distribuicao(tentativa["familia"], tentativa["parametros"])
        curvas.append(
            (
                _rotulo(indice, tentativa, ranking),
                modelo,
                PALETA_MODELOS[(indice - 1) % len(PALETA_MODELOS)],
                ESTILOS_LINHA[(indice - 1) % len(ESTILOS_LINHA)],
            )
        )
    pasta = (
        destino_efetivo
        / f"plot-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}-{uuid4().hex[:8]}"
        / nome_seguro(nome)
    )
    pasta.mkdir(parents=True)
    subtitulo = f"Feature: {nome}  —  {resumir_cabecalho(amostra)}"
    arquivos = {}
    analise_menor_ks = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for chave, largura, titulo in (
            ("pdf", 9.5, "Dados reais e densidades das distribuições escolhidas"),
            ("cdf", 9.5, "Dados reais acumulados e CDFs das distribuições escolhidas"),
            ("pdf_cdf", 16.0, "Dados reais com PDF e CDF das distribuições escolhidas"),
        ):
            figura = configurar_figura(largura, 5.8, titulo, subtitulo)
            if chave == "pdf_cdf":
                eixo_pdf, eixo_cdf = figura.subplots(1, 2)
                _desenhar_pdf(eixo_pdf, amostra, tipo, curvas, pontos, nome)
                analise_menor_ks = _desenhar_cdf(
                    eixo_cdf, amostra, curvas, pontos, nome, tipo=tipo, marcar_ks=marcar_ks
                )
            elif chave == "pdf":
                _desenhar_pdf(figura.subplots(), amostra, tipo, curvas, pontos, nome)
            else:
                analise_menor_ks = _desenhar_cdf(
                    figura.subplots(), amostra, curvas, pontos, nome, tipo=tipo, marcar_ks=marcar_ks
                )
            caminho = pasta / f"{chave}.{formato}"
            figura.savefig(caminho, dpi=200, facecolor="#FFFFFF")
            figura.clear()
            arquivos[chave] = str(caminho.resolve())
    _escrever_parametros(pasta / "parametros.md", nome, ajustadas, ranking, ausentes, falhas)
    arquivos["parametros"] = str((pasta / "parametros.md").resolve())
    resumo = {
        "versao_esquema": "1.0",
        "feature": nome,
        "tamanho_amostral": len(amostra),
        "distribuicoes": [
            {
                "familia": tentativa["familia"],
                "nome": tentativa.get("nome", tentativa["familia"]),
                "parametros": descrever_parametros_modelo(
                    tentativa["parametros"], tentativa.get("limites"), tentativa["familia"]
                ),
                "metricas": descrever_metricas_modelo(
                    tentativa, ranking.get((tentativa["familia"], tentativa["metodo"]))
                ),
            }
            for tentativa in ajustadas
        ],
        "ausentes": list(ausentes),
        "falhas": [
            {"familia": tentativa["familia"], "motivo": tentativa.get("motivo")}
            for tentativa in falhas
        ],
        "arquivos": arquivos,
    }
    if analise_menor_ks:
        resumo["analise_ks"] = analise_menor_ks
    (pasta / "plotagem.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    arquivos["plotagem"] = str((pasta / "plotagem.json").resolve())
    return {
        "sucesso": True,
        "diretorio": str(pasta.resolve()),
        "arquivos": arquivos,
        "plotadas": ajustadas,
        "falhas": falhas,
        "analise_ks": analise_menor_ks,
    }
