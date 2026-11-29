"""Relatórios e gráficos diagnósticos em padrão de publicação científica por feature."""

import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
import unicodedata
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy

from distribution_lab.diagnosticos import congelar_distribuicao
from distribution_lab.evidencias_console import formatar_criterio
from distribution_lab.explicacao_selecao import markdown_selecao
from distribution_lab.semantica import descrever_metricas_modelo, descrever_parametros_modelo

__all__ = [
    "salvar_relatorios",
    "gerar_csv_resultados",
    "desenhar_amostra",
    "marcar_distancia_ks",
    "nome_seguro",
    "estilizar_eixo",
    "configurar_figura",
    "resumir_cabecalho",
    "PALETA_MODELOS",
    "ESTILOS_LINHA",
]

PALETA_MODELOS = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#882255",
    "#117733",
    "#999933",
    "#44AA99",
)
ESTILOS_LINHA = ("-", "--", "-.", ":", (0, (5, 1.5)))
COR_TINTA = "#18181B"
COR_SUBTITULO = "#52525B"
COR_GRADE = "#E4E4E7"
COR_AMOSTRA = "#94A3B8"
COR_BORDA_AMOSTRA = "#334155"


def nome_seguro(nome):
    normalizado = unicodedata.normalize("NFKD", nome).encode("ascii", "ignore").decode()
    base = re.sub(r"[^a-zA-Z0-9_-]+", "-", normalizado).strip("-_")[:64] or "feature"
    identidade = hashlib.sha256(nome.encode("utf-8")).hexdigest()[:12]
    return f"{base}-{identidade}"


def texto_celula(valor):
    if valor is None:
        return "Não aplicável"
    if isinstance(valor, float):
        return f"{valor:.8g}"
    return str(valor).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def salvar_json(caminho, dados):
    caminho.write_text(
        json.dumps(dados, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def estilizar_eixo(eixo, titulo="", horizontal="", vertical=""):
    eixo.set_facecolor("#FFFFFF")
    eixo.spines["top"].set_visible(False)
    eixo.spines["right"].set_visible(False)
    eixo.spines["left"].set_color("#3F3F46")
    eixo.spines["bottom"].set_color("#3F3F46")
    eixo.spines["left"].set_linewidth(0.8)
    eixo.spines["bottom"].set_linewidth(0.8)
    eixo.tick_params(colors="#27272A", labelsize=8.5)
    eixo.grid(True, linestyle="--", linewidth=0.5, color=COR_GRADE, alpha=0.85, zorder=0)
    if titulo:
        eixo.set_title(titulo, fontsize=10, fontweight="bold", color=COR_TINTA, loc="left", pad=8)
    if horizontal:
        eixo.set_xlabel(horizontal, fontsize=9, color="#27272A")
    if vertical:
        eixo.set_ylabel(vertical, fontsize=9, color="#27272A")


def resumir_cabecalho(amostra):
    media = float(numpy.mean(amostra))
    desvio = float(numpy.std(amostra))
    q25, mediana, q75 = (float(valor) for valor in numpy.quantile(amostra, [0.25, 0.5, 0.75]))
    iqr = q75 - q25
    central = amostra - media
    assimetria = float(numpy.mean(central**3) / (desvio**3)) if desvio > 0 else 0.0
    curtose = float(numpy.mean(central**4) / (desvio**4) - 3.0) if desvio > 0 else 0.0
    return (
        f"n = {len(amostra)}  |  média = {media:.4g} (DP = {desvio:.4g})  |  "
        f"mediana = {mediana:.4g} (IIQ = {iqr:.4g})  |  "
        f"assimetria = {assimetria:.3g}  |  excesso de curtose = {curtose:.3g}"
    )


def configurar_figura(largura, altura, supertitulo, subtitulo):
    if "MPLCONFIGDIR" not in os.environ:
        identidade = str(os.getuid()) if hasattr(os, "getuid") else "usuario"
        cache = Path(tempfile.gettempdir()) / ("distribution-lab-matplotlib-" + identidade)
        cache.mkdir(mode=0o700, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figura = Figure(figsize=(largura, altura), dpi=200, facecolor="#FFFFFF", layout="constrained")
    FigureCanvasAgg(figura)
    figura.suptitle(
        f"{supertitulo}\n{subtitulo}",
        fontsize=10.5,
        fontweight="bold",
        color=COR_TINTA,
        x=0.01,
        ha="left",
    )
    return figura


def desenhar_amostra(eixo, observacoes, tipo):
    estilizar_eixo(eixo)
    if tipo == "discreto":
        valores, contagens = numpy.unique(observacoes, return_counts=True)
        eixo.bar(
            valores,
            contagens / len(observacoes),
            width=0.55,
            alpha=0.45,
            color=COR_AMOSTRA,
            edgecolor=COR_BORDA_AMOSTRA,
            linewidth=0.8,
            label="Massa empírica P(X = x)",
            zorder=2,
        )
        eixo.plot(
            valores,
            contagens / len(observacoes),
            color=COR_TINTA,
            marker="o",
            linewidth=1.2,
            label="Massa empírica dos dados",
        )
        eixo.set_ylabel("Massa de probabilidade")
    else:
        densidades, limites_classes = numpy.histogram(observacoes, bins="auto", density=True)
        eixo.step(
            limites_classes,
            numpy.r_[densidades, densidades[-1]],
            where="post",
            color=COR_TINTA,
            linewidth=1.3,
            label="Densidade empírica (classes do histograma)",
        )
        eixo.hist(
            observacoes,
            bins="auto",
            density=True,
            alpha=0.4,
            color=COR_AMOSTRA,
            edgecolor=COR_BORDA_AMOSTRA,
            linewidth=0.6,
            label="Histograma empírico (classes automáticas)",
            zorder=2,
        )
        eixo.set_ylabel("Densidade f(x)")


def marcar_distancia_ks(eixo, analise_ks, nome_distribuicao="modelo", cor="#DC2626"):
    """Renderizar a marcação visual da distância de Kolmogorov-Smirnov no gráfico da CDF.

    Insere o segmento vertical, pontos terminais e anotação estilizada conforme Especificação 007.
    """
    if not analise_ks or not math.isfinite(analise_ks.get("d_ks", float("nan"))):
        return

    x_crit = float(analise_ks["ponto_critico_x"])
    y_min = float(min(analise_ks["empirica_critica"], analise_ks["teorica_critica"]))
    y_max = float(max(analise_ks["empirica_critica"], analise_ks["teorica_critica"]))
    d_ks = float(analise_ks["d_ks"])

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


def rotulo_modelo(indice, ajuste, criterio, melhor_pontuacao):
    pontuacao = ajuste.get(criterio)
    delta = (
        f", Δ{criterio.upper()}={pontuacao - melhor_pontuacao:.2f}"
        if isinstance(pontuacao, (int, float)) and isinstance(melhor_pontuacao, (int, float))
        else ""
    )
    peso = ajuste.get("suporte_relativo")
    texto_peso = f", w={100 * peso:.1f}%" if isinstance(peso, (int, float)) else ""
    return f"#{indice} {ajuste['familia']} ({ajuste['metodo']}{delta}{texto_peso})"


def gerar_graficos(pasta, nome, observacoes, comparacao):
    """Gerar painéis diagnósticos e arquivos explícitos de PDF e CDF."""
    bruta = numpy.asarray(observacoes, dtype=float)
    amostra = numpy.sort(bruta)
    tamanho = len(amostra)
    probabilidades = (numpy.arange(tamanho) + 0.5) / tamanho
    pontos = numpy.linspace(float(amostra[0]), float(amostra[-1]), 500)
    subtitulo = f"Feature: {nome}  —  {resumir_cabecalho(amostra)}"
    banda_dkw = min(1.0, math.sqrt(math.log(2.0 / 0.05) / (2.0 * tamanho)))

    # 1. Densidade / Massa de probabilidade com rug plot e referências de posição
    classes = comparacao["classificacoes"]
    naturezas = sorted({grupo.get("tipo", "continuo") for grupo in classes}) or ["continuo"]
    fig_densidade = configurar_figura(
        10.5, 5.6, "Ajuste Paramétrico de Densidade / Massa de Probabilidade", subtitulo
    )
    eixos_densidade = fig_densidade.subplots(1, len(naturezas), squeeze=False)
    por_natureza = dict(zip(naturezas, eixos_densidade.flat, strict=False))
    for natureza, eixo_d in por_natureza.items():
        desenhar_amostra(eixo_d, amostra, natureza)
        estilizar_eixo(
            eixo_d,
            titulo=f"Regime {natureza}",
            horizontal=f"Valores observados de {nome}",
            vertical="Massa P(X = x)" if natureza == "discreto" else "Densidade f(x)",
        )
        media = float(numpy.mean(amostra))
        mediana = float(numpy.median(amostra))
        eixo_d.axvline(
            media, color="#1E293B", linestyle=":", linewidth=1.0, label=f"Média ({media:.4g})"
        )
        eixo_d.axvline(
            mediana,
            color="#475569",
            linestyle="--",
            linewidth=1.0,
            label=f"Mediana ({mediana:.4g})",
        )
        if natureza == "continuo":
            amostra_rug = (
                amostra if tamanho <= 300 else numpy.quantile(amostra, numpy.linspace(0, 1, 300))
            )
            eixo_d.plot(
                amostra_rug,
                numpy.zeros_like(amostra_rug),
                "|",
                color="#0F172A",
                alpha=0.35,
                markersize=6,
                markeredgewidth=0.7,
            )

    # 2. Acumulada (ECDF + banda DKW 95%) e painel de resíduos F_n(x) - F(x)
    fig_acumulada = configurar_figura(
        10.5, 6.4, "Função de Distribuição Acumulada (ECDF) e Desvio Residual", subtitulo
    )
    grade_ac = fig_acumulada.add_gridspec(2, 1, height_ratios=[2.4, 1.0])
    eixo_ac = fig_acumulada.add_subplot(grade_ac[0])
    eixo_ac_res = fig_acumulada.add_subplot(grade_ac[1], sharex=eixo_ac)
    valores_unicos, contagens = numpy.unique(amostra, return_counts=True)
    empirica_unicos = numpy.cumsum(contagens) / tamanho
    eixo_ac.fill_between(
        valores_unicos,
        numpy.clip(empirica_unicos - banda_dkw, 0.0, 1.0),
        numpy.clip(empirica_unicos + banda_dkw, 0.0, 1.0),
        step="post",
        color="#E2E8F0",
        alpha=0.7,
        label=f"Banda simultânea DKW 95% (±{banda_dkw:.3f})",
        zorder=1,
    )
    eixo_ac.step(
        valores_unicos,
        empirica_unicos,
        where="post",
        color=COR_TINTA,
        linewidth=1.8,
        label="ECDF empírica F_n(x)",
        zorder=4,
    )
    estilizar_eixo(eixo_ac, "Comparação Acumulada Global", "", "Probabilidade acumulada F(x)")
    eixo_ac_res.axhline(0.0, color=COR_TINTA, linewidth=1.0, linestyle="-")
    eixo_ac_res.axhline(banda_dkw, color="#94A3B8", linewidth=0.8, linestyle="--")
    eixo_ac_res.axhline(-banda_dkw, color="#94A3B8", linewidth=0.8, linestyle="--")
    estilizar_eixo(
        eixo_ac_res,
        "Resíduo de Probabilidade Acumulada: F_n(x) − F_modelo(x)",
        f"Valores observados de {nome}",
        "Erro F_n − F",
    )

    # 3. Q-Q Clássico + Q-Q Destendenciado (Worm Plot)
    fig_quantis = configurar_figura(
        11.0, 5.6, "Diagnóstico Quantil–Quantil (Q–Q) e Worm Plot (Destendenciado)", subtitulo
    )
    eixo_qq, eixo_worm = fig_quantis.subplots(1, 2)
    eixo_qq.plot(
        [amostra[0], amostra[-1]],
        [amostra[0], amostra[-1]],
        "--",
        color="#64748B",
        linewidth=1.1,
        label="Identidade 1:1",
    )
    estilizar_eixo(
        eixo_qq, "Gráfico Q–Q Clássico", "Quantil teórico F⁻¹(p)", "Quantil amostral observado"
    )
    eixo_worm.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.1)
    estilizar_eixo(
        eixo_worm,
        "Q–Q Destendenciado (Desvio Vertical)",
        "Quantil teórico F⁻¹(p)",
        "Observado − Teórico",
    )

    # 4. P-P Clássico + P-P Destendenciado
    fig_prob = configurar_figura(
        11.0, 5.6, "Diagnóstico Probabilidade–Probabilidade (P–P) e Perfil de Desvio", subtitulo
    )
    eixo_pp, eixo_pp_res = fig_prob.subplots(1, 2)
    eixo_pp.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.1, label="Identidade 1:1")
    eixo_pp.fill_between(
        [0, 1],
        numpy.clip(numpy.array([0.0, 1.0]) - banda_dkw, 0.0, 1.0),
        numpy.clip(numpy.array([0.0, 1.0]) + banda_dkw, 0.0, 1.0),
        color="#F1F5F9",
        alpha=0.8,
        label="Faixa DKW 95%",
    )
    estilizar_eixo(
        eixo_pp,
        "Gráfico P–P Clássico",
        "Probabilidade teórica F(x)",
        "Probabilidade empírica (i − 0,5)/n",
    )
    eixo_pp_res.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.1)
    eixo_pp_res.axhline(banda_dkw, color="#CBD5E1", linestyle=":", linewidth=0.9)
    eixo_pp_res.axhline(-banda_dkw, color="#CBD5E1", linestyle=":", linewidth=0.9)
    estilizar_eixo(
        eixo_pp_res,
        "Desvio P–P no Domínio de Probabilidade",
        "Probabilidade empírica p_i",
        "Empírica − Teórica",
    )

    # 5. Sobrevivência Logarítmica S(x) = P(X > x) (Análise de Caudas)
    fig_sob = configurar_figura(
        10.5,
        5.6,
        "Função de Sobrevivência em Escala Logarítmica — Comportamento de Cauda",
        subtitulo,
    )
    eixo_sob = fig_sob.subplots()
    sobrevivencia_hazen = (tamanho - numpy.cumsum(contagens) + 0.5) / (tamanho + 1.0)
    eixo_sob.step(
        valores_unicos,
        sobrevivencia_hazen,
        where="post",
        color=COR_TINTA,
        linewidth=1.8,
        label="Sobrevivência empírica S_n(x) (Hazen)",
        zorder=4,
    )
    eixo_sob.set_yscale("log")
    for p_cauda, rotulo_cauda in ((0.10, "P90"), (0.05, "P95"), (0.01, "P99")):
        if tamanho * p_cauda >= 1.0:
            eixo_sob.axhline(p_cauda, color="#CBD5E1", linestyle=":", linewidth=0.8)
            eixo_sob.text(
                float(amostra[0]),
                p_cauda * 1.12,
                f"{rotulo_cauda} (S={p_cauda:.2f})",
                fontsize=7.5,
                color=COR_SUBTITULO,
            )
    estilizar_eixo(
        eixo_sob,
        "Decaimento Assintótico da Cauda Direita",
        f"Valores observados de {nome}",
        "Probabilidade de excedência P(X > x) [log]",
    )

    # Subamostragem de quantis para evitar saturação visual em amostras gigantes
    indices_qq = (
        numpy.arange(tamanho)
        if tamanho <= 400
        else numpy.unique(numpy.linspace(0, tamanho - 1, 400, dtype=int))
    )
    amostra_qq = amostra[indices_qq]
    prob_qq = probabilidades[indices_qq]
    empirica_qq = (indices_qq + 1.0) / tamanho

    notas = []
    modelos_exibidos = 0
    menor_ks_cdf = float("inf")
    destaque_ks_cdf = None
    for grupo in comparacao["classificacoes"]:
        ajustes = grupo["ajustes"][:5]
        criterio = grupo["criterio"]
        melhor = ajustes[0].get(criterio) if ajustes else None
        for idx, ajuste in enumerate(ajustes, 1):
            cor = PALETA_MODELOS[(idx - 1) % len(PALETA_MODELOS)]
            estilo = ESTILOS_LINHA[(idx - 1) % len(ESTILOS_LINHA)]
            legenda = rotulo_modelo(idx, ajuste, criterio, melhor)
            modelo = congelar_distribuicao(ajuste["familia"], ajuste["parametros"])
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    natureza_ajuste = ajuste.get("tipo", "continuo")
                    if natureza_ajuste == "discreto":
                        pontos_modelo = numpy.unique(numpy.rint(pontos))
                        por_natureza[natureza_ajuste].plot(
                            pontos_modelo,
                            modelo.pmf(pontos_modelo),
                            marker="o",
                            markersize=4,
                            linestyle=estilo,
                            color=cor,
                            linewidth=1.5,
                            label=legenda,
                            zorder=3 + (5 - idx),
                        )
                    else:
                        por_natureza[natureza_ajuste].plot(
                            pontos,
                            modelo.pdf(pontos),
                            linestyle=estilo,
                            color=cor,
                            linewidth=1.8,
                            label=legenda,
                            zorder=3 + (5 - idx),
                        )
                    cdf_pontos = modelo.cdf(pontos)
                    sf_pontos = numpy.maximum(modelo.sf(pontos), 1e-12)
                    quantis_teoricos = modelo.ppf(prob_qq)
                    cdf_amostra = modelo.cdf(amostra_qq)

                    eixo_ac.plot(
                        pontos,
                        cdf_pontos,
                        linestyle=estilo,
                        color=cor,
                        linewidth=1.6,
                        label=legenda,
                    )
                    analise_ks = ajuste.get("diagnosticos", {}).get("analise_ks")
                    if analise_ks and analise_ks["d_ks"] < menor_ks_cdf:
                        menor_ks_cdf = analise_ks["d_ks"]
                        nome_modelo = ajuste.get("nome", ajuste["familia"])
                        rotulo_ks = f"{nome_modelo} · {grupo['metodo']}/{grupo['tipo']}"
                        destaque_ks_cdf = (analise_ks, rotulo_ks)
                    eixo_ac_res.plot(
                        amostra_qq,
                        empirica_qq - cdf_amostra,
                        linestyle=estilo,
                        color=cor,
                        linewidth=1.3,
                        label=legenda,
                    )
                    eixo_sob.plot(
                        pontos, sf_pontos, linestyle=estilo, color=cor, linewidth=1.6, label=legenda
                    )
                    eixo_qq.plot(
                        quantis_teoricos,
                        amostra_qq,
                        ".",
                        color=cor,
                        markersize=3.5,
                        alpha=0.8,
                        label=legenda,
                    )
                    eixo_worm.plot(
                        quantis_teoricos,
                        amostra_qq - quantis_teoricos,
                        ".-",
                        color=cor,
                        markersize=2.8,
                        linewidth=1.0,
                        alpha=0.85,
                        label=legenda,
                    )
                    eixo_pp.plot(
                        cdf_amostra,
                        prob_qq,
                        ".",
                        color=cor,
                        markersize=3.5,
                        alpha=0.8,
                        label=legenda,
                    )
                    eixo_pp_res.plot(
                        prob_qq,
                        prob_qq - cdf_amostra,
                        "-",
                        color=cor,
                        linewidth=1.3,
                        alpha=0.85,
                        label=legenda,
                    )
                modelos_exibidos += 1
            except (ValueError, FloatingPointError, OverflowError) as condicao:
                notas.append(f"Gráfico de {legenda} incompleto: {condicao}")

    if destaque_ks_cdf:
        ans_ks, rotulo_ks = destaque_ks_cdf
        marcar_distancia_ks(
            eixo_ac, ans_ks, nome_distribuicao=f"menor KS entre curvas exibidas · {rotulo_ks}"
        )
        x_c = ans_ks.get("ponto_critico_x")
        desv = ans_ks.get(
            "desvio_com_sinal",
            ans_ks.get("empirica_critica", 0.0) - ans_ks.get("teorica_critica", 0.0),
        )
        if x_c is not None:
            eixo_ac_res.axvline(x_c, color="#DC2626", linestyle=":", linewidth=1.2, zorder=6)
            eixo_ac_res.plot([x_c], [desv], "o", color="#DC2626", markersize=4.5, zorder=7)

    # 6. Painel de Seleção de Modelos (Critério de Informação + Discrepâncias KS / CvM / AD)
    grupos_validos = [grupo for grupo in comparacao["classificacoes"] if grupo["ajustes"]]
    altura_crit = max(5.6, len(grupos_validos) * 3.4)
    fig_criterios = configurar_figura(
        11.2,
        altura_crit,
        "Classificação pelo Critério e Diagnósticos de Aderência",
        subtitulo,
    )
    eixos_crit = fig_criterios.subplots(max(1, len(grupos_validos)), 2, squeeze=False)
    mapa_tentativas = {
        (t["familia"], t["metodo"]): t.get("diagnosticos", {}) for t in comparacao["tentativas"]
    }
    for linha_idx, grupo in enumerate(grupos_validos):
        eixo_esq = eixos_crit[linha_idx, 0]
        eixo_dir = eixos_crit[linha_idx, 1]
        melhores = grupo["ajustes"][:5]
        criterio = grupo["criterio"]
        nomes = [f"#{i + 1} {m['familia']}" for i, m in enumerate(melhores)]
        pontuacoes = [float(m[criterio]) for m in melhores]
        cores = [PALETA_MODELOS[i % len(PALETA_MODELOS)] for i in range(len(melhores))]
        barras = eixo_esq.barh(nomes, pontuacoes, color=cores, alpha=0.85, height=0.55, zorder=3)
        eixo_esq.invert_yaxis()
        estilizar_eixo(
            eixo_esq,
            f"Ranking ({grupo['metodo']} / {grupo['tipo']})",
            f"Pontuação ({criterio.upper()}) — menor é melhor",
            "",
        )
        base_min = min(pontuacoes)
        amplitude_p = max(max(pontuacoes) - base_min, abs(base_min) * 0.05, 1.0)
        eixo_esq.set_xlim(min(0.0, base_min), max(pontuacoes) + amplitude_p * 0.32)
        for barra, ajuste, valor in zip(barras, melhores, pontuacoes, strict=False):
            delta = valor - base_min
            peso = ajuste.get("suporte_relativo")
            texto_w = f" | w={100 * peso:.1f}%" if isinstance(peso, (int, float)) else ""
            eixo_esq.text(
                valor + amplitude_p * 0.02,
                barra.get_y() + barra.get_height() / 2,
                f"{valor:.4g} (Δ={delta:.2g}{texto_w})",
                va="center",
                fontsize=8,
                color=COR_TINTA,
            )

        pos_y = numpy.arange(len(melhores))
        ks_vals = numpy.asarray(
            [
                mapa_tentativas.get((modelo["familia"], modelo["metodo"]), {})
                .get("ks", {})
                .get("estatistica")
                for modelo in melhores
            ],
            dtype=float,
        )
        cvm_vals = numpy.asarray(
            [
                mapa_tentativas.get((modelo["familia"], modelo["metodo"]), {})
                .get("cvm", {})
                .get("estatistica")
                for modelo in melhores
            ],
            dtype=float,
        )
        eixo_dir.barh(
            pos_y - 0.18,
            ks_vals,
            height=0.32,
            color="#0072B2",
            alpha=0.85,
            label="Distância KS",
            zorder=3,
        )
        eixo_dir.barh(
            pos_y + 0.18,
            cvm_vals,
            height=0.32,
            color="#D55E00",
            alpha=0.85,
            label="Estatística CvM",
            zorder=3,
        )
        eixo_dir.set_yticks(pos_y)
        eixo_dir.set_yticklabels(nomes)
        eixo_dir.invert_yaxis()
        estilizar_eixo(
            eixo_dir,
            "Discrepâncias descritivas de aderência",
            "Valores brutos (KS e CvM têm escalas distintas)",
            "",
        )
        eixo_dir.legend(fontsize=8, frameon=True, facecolor="#FFFFFF", edgecolor=COR_GRADE)
    if not grupos_validos:
        estilizar_eixo(eixos_crit[0, 0], "Ranking indisponível")
        estilizar_eixo(eixos_crit[0, 1], "Discrepâncias indisponíveis")
        eixos_crit[0, 0].text(0.5, 0.5, "Nenhum modelo elegível", ha="center")
        eixos_crit[0, 1].text(0.5, 0.5, "Nenhum modelo elegível", ha="center")

    # 7. Série na ordem de entrada + tendência móvel + perfil marginal (Boxplot)
    fig_serie = configurar_figura(
        11.0, 5.4, "Inspeção Sequencial de Observações e Estabilidade Marginal", subtitulo
    )
    grade_s = fig_serie.add_gridspec(1, 2, width_ratios=[4.2, 1.0])
    eixo_s = fig_serie.add_subplot(grade_s[0])
    eixo_box = fig_serie.add_subplot(grade_s[1], sharey=eixo_s)
    indices_ordem = numpy.arange(1, tamanho + 1)
    passo_s = max(1, tamanho // 1500)
    eixo_s.plot(
        indices_ordem[::passo_s],
        bruta[::passo_s],
        color="#64748B",
        linewidth=0.75,
        alpha=0.75,
        label="Observações na ordem de entrada",
    )
    media_s = float(numpy.mean(bruta))
    desvio_s = float(numpy.std(bruta))
    eixo_s.axhline(media_s, color="#0072B2", linewidth=1.2, label=f"Média global ({media_s:.4g})")
    eixo_s.fill_between(
        [1, tamanho],
        media_s - desvio_s,
        media_s + desvio_s,
        color="#E0F2FE",
        alpha=0.55,
        label="Faixa ±1 DP",
    )
    if tamanho >= 20:
        janela = max(5, min(200, tamanho // 20))
        nucleo = numpy.ones(janela) / janela
        movel = numpy.convolve(bruta, nucleo, mode="valid")
        eixo_s.plot(
            numpy.arange(janela, tamanho + 1),
            movel,
            color="#D55E00",
            linewidth=1.5,
            label=f"Média móvel (janela = {janela})",
        )
    estilizar_eixo(
        eixo_s,
        "Trajetória por Índice de Linha no Arquivo",
        "Posição no arquivo (i)",
        f"Valor de {nome}",
    )
    eixo_s.legend(
        fontsize=8, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=COR_GRADE
    )
    eixo_box.boxplot(
        bruta,
        widths=0.45,
        patch_artist=True,
        boxprops={"facecolor": "#CBD5E1", "edgecolor": "#334155", "linewidth": 1.0},
        medianprops={"color": "#D55E00", "linewidth": 1.6},
        whiskerprops={"color": "#334155", "linewidth": 1.0},
        capprops={"color": "#334155", "linewidth": 1.0},
        flierprops={"marker": ".", "markersize": 3, "alpha": 0.35, "markeredgecolor": "#475569"},
    )
    estilizar_eixo(eixo_box, "Dispersão", "Resumo", "")
    eixo_box.set_xticks([1])
    eixo_box.set_xticklabels(["Quartis"])

    # Configurar legendas e salvar figuras
    for eixo_d in por_natureza.values():
        eixo_d.legend(fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor=COR_GRADE)
    for eixo_leg in (eixo_ac, eixo_qq, eixo_worm, eixo_pp, eixo_pp_res, eixo_sob):
        eixo_leg.legend(fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor=COR_GRADE)

    mapa_figuras = {
        "densidade": fig_densidade,
        "acumulada": fig_acumulada,
        "quantis": fig_quantis,
        "probabilidades": fig_prob,
        "sobrevivencia": fig_sob,
        "criterios": fig_criterios,
        "serie": fig_serie,
    }
    caminhos = []
    for identificador, figura in mapa_figuras.items():
        caminho = pasta / f"{identificador}.png"
        figura.savefig(caminho, dpi=200, facecolor="#FFFFFF")
        nome_adicional = {"densidade": "pdf.png", "acumulada": "cdf.png"}.get(identificador)
        if nome_adicional:
            figura.savefig(pasta / nome_adicional, dpi=200, facecolor="#FFFFFF")
            caminhos.append(nome_adicional)
        figura.clear()
        caminhos.append(caminho.name)
    notas.append(
        "Gráficos comparativos exibem até cinco modelos por ranking com paleta científica "
        "Okabe–Ito, bandas simultâneas DKW (95%) e painéis residuais/destendenciados."
    )
    if not modelos_exibidos:
        notas.append("Sem curvas de modelos elegíveis; gráficos mostram apenas a amostra.")
    return caminhos, notas


def escrever_relatorio(pasta, nome, resultado, perfil, graficos, notas):
    linhas = [
        f"# Análise da feature: {texto_celula(nome)}",
        "",
        f"**Estado:** {resultado.get('estado', 'concluida')}",
        "",
        f"Dataset: `{texto_celula(perfil.get('arquivo', 'dados.csv'))}`.",
        "",
        "Análise univariada desta feature; nenhuma outra coluna determina sua distribuição.",
        "Famílias contínuas e discretas são avaliadas em rankings separados. "
        "AIC de densidade não é comparável diretamente a AIC de massa; "
        "valores inteiros ou métricas finitas não revelam a natureza verdadeira dos dados.",
        "",
        "## Qualidade e resumo",
        "",
        "```json",
        json.dumps(
            {
                chave: resultado[chave]
                for chave in ("qualidade", "observacoes_numericas", "resumo", "motivo")
                if chave in resultado
            },
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
    ]
    if resultado.get("auditoria"):
        linhas.extend(
            [
                "## Auditoria da execução",
                "",
                f"Identificador: `{texto_celula(resultado['auditoria']['id_execucao'])}`.",
                "",
                f"Log JSONL: `{texto_celula(resultado['auditoria']['arquivo'])}`.",
                "",
            ]
        )
    if resultado.get("modelos_individuais") is not None:
        linhas.extend(["## Referências da seleção", ""])
        for referencia, doi in (
            ("Proximidade AIC: Wagenmakers e Farrell (2004)", "10.3758/BF03206482"),
            ("Parcimônia: Arnold (2010)", "10.2193/2009-367"),
            ("AICc: Hurvich e Tsai (1989)", "10.1093/biomet/76.2.297"),
            ("KS com parâmetros estimados: Lilliefors (1967)", "10.1080/01621459.1967.10482916"),
            ("Desempenho observado: Dolan e Moré (2002)", "10.1007/s101070100263"),
        ):
            linhas.extend([f"{referencia}, DOI [{doi}](https://doi.org/{doi}).", ""])
        linhas.extend(
            [
                "Delta AIC/AICc ≤ 2 é convenção de suporte relativo; tolerância KS e regras "
                "de custo são políticas operacionais configuráveis, sem garantia de equivalência.",
                "",
            ]
        )
    comparacao = resultado.get("comparacao")
    if comparacao:
        linhas.extend(
            [
                "## Configuração reproduzível",
                "",
                "```json",
                json.dumps(comparacao["configuracao"], ensure_ascii=False, indent=2),
                "```",
                "",
                "## Rankings",
                "",
            ]
        )
        for grupo in comparacao["classificacoes"]:
            selecao = grupo.get("selecao_modelos")
            if selecao:
                artefatos_grupo = [
                    item
                    for item in resultado.get("modelos_individuais", [])
                    if item["metodo"] == grupo["metodo"] and item["tipo"] == grupo["tipo"]
                ]
                linhas.extend([markdown_selecao(grupo, selecao, artefatos_grupo), ""])
            linhas.extend(
                [
                    f"### {grupo['metodo']} / {grupo['tipo']} — {grupo['criterio']}",
                    "",
                    "| Posição | Família | Pontuação | Suporte relativo |",
                    "| --- | --- | --- | --- |",
                ]
            )
            for posicao, ajuste in enumerate(grupo["ajustes"], 1):
                linhas.append(
                    f"| {posicao} | {ajuste['familia']} | "
                    f"{texto_celula(ajuste[grupo['criterio']])} | "
                    f"{texto_celula(ajuste.get('suporte_relativo'))} |"
                )
            if not grupo["ajustes"]:
                linhas.append("| — | Nenhum modelo elegível | — | — |")
            linhas.append("")

        # Ranking de aderência Kolmogorov-Smirnov (CDF)
        tentativas_ks = []
        for t in comparacao["tentativas"]:
            if t["estado"] == "ajustada" and t.get("elegivel", True):
                diag = t.get("diagnosticos", {})
                ans = diag.get("analise_ks")
                if ans and math.isfinite(ans.get("d_ks", float("nan"))):
                    tentativas_ks.append((t, ans))
        tentativas_ks.sort(key=lambda item: (item[1]["d_ks"], item[0]["familia"]))

        if tentativas_ks:
            linhas.extend(
                [
                    "### Diagnóstico descritivo de Kolmogorov–Smirnov",
                    "",
                    "Métrica de discrepância uniforme $D_{KS} = \\sup_x |F_n(x) - F(x)|$ "
                    "no CDF e ponto crítico de máxima distância $x^*$. "
                    "A ordem por KS descreve a discrepância de cada ajuste. "
                    "Referências: [R2, R5, R11](../../docs/references.md).",
                    "",
                    "| Posição KS | Família / método | $D_{KS}$ | Ponto crítico $x^*$ | "
                    "$F_n(x^*)$ | $F(x^*)$ | Lado do degrau |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for pos_ks, (t, ans) in enumerate(tentativas_ks, 1):
                linhas.append(
                    f"| {pos_ks} | {t['familia']} / {t['metodo']} | "
                    f"{texto_celula(ans['d_ks'])} | "
                    f"{texto_celula(ans['ponto_critico_x'])} | "
                    f"{texto_celula(ans['empirica_critica'])} | "
                    f"{texto_celula(ans['teorica_critica'])} | "
                    f"{ans['lado_degrau']} |"
                )
            linhas.append("")

        linhas.extend(
            [
                "## Todas as tentativas e métricas",
                "",
                "| Família / método | Estado | log L | AIC | AICc | BIC | KS | AD | CvM | χ² |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for tentativa in comparacao["tentativas"]:
            diagnosticos = tentativa.get("diagnosticos", {})
            valores = [
                tentativa.get(chave) for chave in ("log_verossimilhanca", "aic", "aicc", "bic")
            ]
            valores.extend(
                diagnosticos.get(chave, {}).get("estatistica")
                for chave in ("ks", "ad", "cvm", "qui_quadrado")
            )
            linhas.append(
                f"| {tentativa['familia']} / {tentativa['metodo']} | "
                f"{tentativa['estado']} | " + " | ".join(map(texto_celula, valores)) + " |"
            )
        linhas.extend(
            [
                "",
                "## Parâmetros e métricas de cada distribuição",
                "",
                "Cada distribuição avaliada traz seus parâmetros (significado, valor, "
                "intervalo de busca e natureza) e todas as métricas calculadas com o que "
                "significam. Referências: [R2, R5, R7–R10](../../docs/references.md).",
                "",
            ]
        )
        mapa_ranking = {
            (ajuste["familia"], ajuste["metodo"]): ajuste
            for grupo in comparacao["classificacoes"]
            for ajuste in grupo["ajustes"]
        }
        for tentativa in comparacao["tentativas"]:
            ajuste_ranking = mapa_ranking.get((tentativa["familia"], tentativa["metodo"]))
            situacao = (
                f"posição {ajuste_ranking['posicao']} no ranking"
                if ajuste_ranking
                else "fora do ranking"
            )
            linhas.extend(
                [
                    f"### {tentativa.get('nome', tentativa['familia'])} "
                    f"(`{tentativa['familia']}`) / {tentativa['metodo']}",
                    "",
                    f"**Estado:** {tentativa['estado']} — {situacao}. "
                    f"{texto_celula(tentativa.get('motivo'))}",
                    "",
                ]
            )
            for aviso in tentativa.get("avisos") or []:
                linhas.append(f"> Atenção: {texto_celula(aviso)}")
            for criterio in tentativa.get("criterios_decisao", []):
                linhas.append(f"> Decisão auditável: {texto_celula(formatar_criterio(criterio))}")
            if tentativa.get("avisos"):
                linhas.append("")
            parametros = descrever_parametros_modelo(
                tentativa.get("parametros"), tentativa.get("limites"), tentativa["familia"]
            )
            if parametros:
                linhas.extend(
                    [
                        "| Parâmetro | Rótulo | Valor | Intervalo de busca | Natureza "
                        "| Significado |",
                        "| --- | --- | --- | --- | --- | --- |",
                    ]
                )
                for item in parametros:
                    intervalo = (
                        f"[{texto_celula(item['limites'][0])}; {texto_celula(item['limites'][1])}]"
                        if item["limites"]
                        else "—"
                    )
                    linhas.append(
                        f"| `{item['parametro']}` | {item['rotulo']} | "
                        f"{texto_celula(item['valor'])} | {intervalo} | {item['natureza']} | "
                        f"{texto_celula(item['significado'])} |"
                    )
                linhas.append("")
            if tentativa["estado"] == "ajustada":
                linhas.extend(["| Métrica | Valor | Significado |", "| --- | --- | --- |"])
                for item in descrever_metricas_modelo(tentativa, ajuste_ranking):
                    linhas.append(
                        f"| {item['rotulo']} | {texto_celula(item['valor'])} | "
                        f"{texto_celula(item['significado'])} |"
                    )
                linhas.append("")
            linhas.extend(
                [
                    "<details><summary>JSON completo da tentativa</summary>",
                    "",
                    "```json",
                    json.dumps(tentativa, ensure_ascii=False, indent=2),
                    "```",
                    "",
                    "</details>",
                    "",
                ]
            )
    linhas.extend(["## Gráficos", ""])
    for grafico in graficos:
        linhas.extend([f"![{grafico.removesuffix('.png')}]({grafico})", ""])
    if not graficos:
        linhas.append("Gráficos não gerados: feature inválida, constante ou não analisada.")
    linhas.extend(
        [
            "",
            "## Interpretação e limites",
            "",
            "Menor AIC/BIC indica melhor compromisso relativo entre os candidatos. "
            "Pesos de Akaike não representam a probabilidade de o modelo ser verdadeiro.",
            "",
            "KS, AD, CvM e χ² são discrepâncias: menor indica maior proximidade "
            "descritiva, sem substituir verificação de hipóteses. Valores-p ausentes "
            "não significam aprovação. Discretização, empates e parâmetros estimados "
            "exigem calibração apropriada. Q–Q/P–P discretos são diagnósticos descritivos.",
            "",
            *notas,
            "",
            "Intervalos de parâmetros, bandas de confiança, censura e "
            "pesos amostrais não estão disponíveis neste fluxo.",
            "",
            "Referências: [SciPy — teste composto e bootstrap]"
            "(https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/"
            "scipy.stats.goodness_of_fit.html); "
            "[uso correto do KS](https://doi.org/10.1080/00031305.2024.2356095).",
            "",
        ]
    )
    (pasta / "relatorio.md").write_text("\n".join(linhas), encoding="utf-8")


def montar_semantica(comparacao):
    """Descrever parâmetros e métricas de cada tentativa para o JSON exportado."""
    if not comparacao:
        return []
    mapa_ranking = {
        (ajuste["familia"], ajuste["metodo"]): ajuste
        for grupo in comparacao["classificacoes"]
        for ajuste in grupo["ajustes"]
    }
    return [
        {
            "familia": tentativa["familia"],
            "metodo": tentativa["metodo"],
            "parametros": descrever_parametros_modelo(
                tentativa.get("parametros"), tentativa.get("limites"), tentativa["familia"]
            ),
            "metricas": descrever_metricas_modelo(
                tentativa, mapa_ranking.get((tentativa["familia"], tentativa["metodo"]))
            )
            if tentativa["estado"] == "ajustada"
            else [],
        }
        for tentativa in comparacao["tentativas"]
    ]


def gerar_csv_resultados(comparacao: dict[str, Any]) -> str:
    """Gerar representação CSV delimitada por ';' de todas as tentativas avaliadas.

    Segue estritamente a Especificação 008 (specs/008-exportacao-csv-resultados):
    Coluna 1: familia
    Coluna 2: nome da distribuição
    Demais colunas: métricas e parâmetros.
    """
    mapa_ranking = {
        (ajuste["familia"], ajuste["metodo"]): ajuste
        for grupo in comparacao.get("classificacoes", [])
        for ajuste in grupo.get("ajustes", [])
    }

    colunas = [
        "familia",
        "nome",
        "posicao_ranking",
        "metodo",
        "estado",
        "elegivel",
        "k_parametros",
        "log_verossimilhanca",
        "aic",
        "aicc",
        "bic",
        "delta_criterio",
        "peso_akaike",
        "d_ks",
        "ks_ponto_critico_x",
        "ks_empirica_critica",
        "ks_teorica_critica",
        "ks_lado_degrau",
        "cvm",
        "ad",
        "qui_quadrado",
        "tempo_segundos",
        "avaliacoes",
        "parametros",
        "motivo_falha",
    ]

    buffer = io.StringIO()
    escritor = csv.writer(buffer, delimiter=";", lineterminator="\n")
    escritor.writerow(colunas)

    tentativas = list(comparacao.get("tentativas", []))

    def chave_ordenacao(t: dict[str, Any]) -> tuple[int, int, str]:
        aj = mapa_ranking.get((t["familia"], t["metodo"]))
        if aj and aj.get("posicao") is not None:
            return (0, int(aj["posicao"]), t["familia"])
        return (1, 999999, t["familia"])

    tentativas.sort(key=chave_ordenacao)

    for t in tentativas:
        aj = mapa_ranking.get((t["familia"], t["metodo"]))
        diag = t.get("diagnosticos", {})
        ans_ks = diag.get("analise_ks", {})

        posicao = aj.get("posicao") if aj else ""
        delta = aj.get("diferenca") if aj else ""
        peso = aj.get("suporte_relativo") if aj else ""

        params_dict = t.get("parametros")
        if isinstance(params_dict, dict):
            params_str = ", ".join(f"{k}={v}" for k, v in params_dict.items())
        else:
            params_str = ""

        linha = [
            t["familia"],
            t.get("nome", t["familia"]),
            posicao if posicao is not None else "",
            t.get("metodo", ""),
            t.get("estado", ""),
            t.get("elegivel", False),
            t.get("parametros_livres", ""),
            t.get("log_verossimilhanca") if t.get("log_verossimilhanca") is not None else "",
            t.get("aic") if t.get("aic") is not None else "",
            t.get("aicc") if t.get("aicc") is not None else "",
            t.get("bic") if t.get("bic") is not None else "",
            delta if delta is not None else "",
            peso if peso is not None else "",
            ans_ks.get("d_ks")
            if ans_ks.get("d_ks") is not None
            else (
                diag.get("ks", {}).get("estatistica") if isinstance(diag.get("ks"), dict) else ""
            ),
            ans_ks.get("ponto_critico_x", ""),
            ans_ks.get("empirica_critica", ""),
            ans_ks.get("teorica_critica", ""),
            ans_ks.get("lado_degrau", ""),
            diag.get("cvm", {}).get("estatistica") if isinstance(diag.get("cvm"), dict) else "",
            diag.get("ad", {}).get("estatistica") if isinstance(diag.get("ad"), dict) else "",
            diag.get("qui_quadrado", {}).get("estatistica")
            if isinstance(diag.get("qui_quadrado"), dict)
            else "",
            t.get("duracao_segundos") if t.get("duracao_segundos") is not None else "",
            t.get("avaliacoes") if t.get("avaliacoes") is not None else "",
            params_str,
            t.get("motivo", "") or "",
        ]
        escritor.writerow(linha)

    return buffer.getvalue()


def salvar_relatorios(resultado, amostras, destino):
    raiz = Path(destino)
    raiz.mkdir(parents=True, exist_ok=True)
    identificador = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    execucao = raiz / identificador
    execucao.mkdir()
    artefatos: dict[str, Any] = {
        "diretorio": str(execucao.resolve()),
        "features": {},
        "modelos_individuais": {},
    }
    for nome, observacoes in amostras.items():
        pasta = execucao / nome_seguro(nome)
        pasta.mkdir()
        feature = resultado["colunas"][nome]
        if resultado.get("auditoria"):
            feature["auditoria"] = resultado["auditoria"]
        graficos, notas = [], []
        if "comparacao" in feature:
            graficos, notas = gerar_graficos(pasta, nome, observacoes, feature["comparacao"])
            from distribution_lab.graficos_exclusivos import gerar_graficos_exclusivos
            from distribution_lab.selecao_modelos import avaliar_alternativas

            modelos: list[dict[str, Any]] = []
            for grupo in feature["comparacao"]["classificacoes"]:
                selecao = grupo.get("selecao_modelos")
                if selecao is None:
                    selecao = avaliar_alternativas(grupo)
                    grupo["selecao_modelos"] = selecao
                modelos.extend(
                    {**modelo, "metodo": grupo["metodo"], "tipo": grupo["tipo"]}
                    for modelo in gerar_graficos_exclusivos(
                        pasta, nome, observacoes, grupo, selecao
                    )
                )
            feature["modelos_individuais"] = modelos
            artefatos["modelos_individuais"][nome] = modelos
            csv_texto = gerar_csv_resultados(feature["comparacao"])
            (pasta / "resultados.csv").write_text(csv_texto, encoding="utf-8")
        salvar_json(
            pasta / "resultado.json",
            {
                "versao_esquema": "1.1",
                "feature": nome,
                **feature,
                "semantica": montar_semantica(feature.get("comparacao")),
            },
        )
        escrever_relatorio(pasta, nome, feature, resultado["perfil"], graficos, notas)
        artefatos["features"][nome] = str(pasta.resolve())
    salvar_json(
        execucao / "manifesto.json",
        {
            "versao_esquema": "1.0",
            "artefatos": artefatos,
            "perfil": resultado["perfil"],
            "auditoria": resultado.get("auditoria"),
        },
    )
    return artefatos
