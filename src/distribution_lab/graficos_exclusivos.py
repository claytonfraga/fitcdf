"""PDF/PMF e CDF individuais das decisões científicas da especificação 017."""

import json
import re
import textwrap
from decimal import Decimal
from pathlib import Path

import numpy

from distribution_lab.diagnosticos import congelar_distribuicao
from distribution_lab.explicacao_selecao import rotulo_papel_modelo
from distribution_lab.interface_console import NOMES_METODOS
from distribution_lab.relatorios import (
    PALETA_MODELOS,
    configurar_figura,
    desenhar_amostra,
    estilizar_eixo,
    marcar_distancia_ks,
    texto_celula,
)
from distribution_lab.semantica import descrever_parametros_modelo

__all__ = ["gerar_graficos_exclusivos"]


def _componente(valor):
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", str(valor)).strip("-_") or "modelo"


def _grade(observacoes, tipo):
    minimo = float(numpy.min(observacoes))
    maximo = float(numpy.max(observacoes))
    margem = max((maximo - minimo) * 0.05, 0.5 if tipo == "discreto" else 0.1)
    if tipo == "discreto":
        inicio, fim = numpy.floor(minimo - margem), numpy.ceil(maximo + margem)
        tamanho = int(min(fim - inicio + 1, 800))
        return numpy.unique(numpy.floor(numpy.linspace(inicio, fim, tamanho)))
    return numpy.linspace(minimo - margem, maximo + margem, 800)


def _desenhar_cdf(eixo, observacoes, modelo, tipo, analise_ks, familia):
    """Usar ECDF completa e o diagnóstico KS já calculado, sem reavaliar a amostra."""
    pontos = _grade(observacoes, tipo)
    valores, contagens = numpy.unique(observacoes, return_counts=True)
    eixo.step(
        numpy.r_[pontos[0], valores, pontos[-1]],
        numpy.r_[0, numpy.cumsum(contagens) / len(observacoes), 1],
        where="post",
        color="#18181B",
        linewidth=1.4,
        label="ECDF dos dados originais",
    )
    eixo.plot(
        pontos,
        modelo.cdf(pontos),
        color=PALETA_MODELOS[0],
        linewidth=1.7,
        drawstyle="steps-post" if tipo == "discreto" else "default",
        label=f"CDF ajustada: {familia}",
    )
    marcar_distancia_ks(eixo, analise_ks, nome_distribuicao=familia)
    eixo.set_ylim(-0.03, 1.07)
    estilizar_eixo(eixo, "Distribuição acumulada", "Valor observado (unidade original)", "F(x)")


def _metricas(ajuste, criterio):
    ks = (ajuste.get("diagnosticos", {}).get("ks") or {}).get("estatistica")
    return (
        f"{criterio.upper()} ↓ = {texto_celula(ajuste.get(criterio))} | "
        f"KS ↓ = {texto_celula(ks)} | "
        f"Duração = {_duracao_decimal(ajuste.get('duracao_segundos'))} s | "
        f"Avaliações do objetivo (nfev) = {texto_celula(ajuste.get('avaliacoes'))} | "
        f"Parâmetros livres = {texto_celula(ajuste.get('parametros_livres'))}"
    )


def _duracao_decimal(valor):
    return "não informado" if valor is None else format(Decimal(str(valor)), "f")


def _celula_comparacao(chave, valor):
    if valor is None:
        return "não informado"
    if isinstance(valor, bool):
        return "sim" if valor else "não"
    if chave in {"delta_criterio", "diferenca_ks"}:
        return str(abs(valor))
    if chave in {"tempo_candidata", "tempo_superior"}:
        return _duracao_decimal(valor)
    return str(valor).replace("|", "\\|")


def _decisao_texto(decisao, selecao, criterio):
    if decisao["papel"] == "vencedora":
        texto = (
            f"Primeira colocada pelo menor {criterio.upper()} neste grupo. "
            "A adequação absoluta exige evidência própria."
        )
    else:
        texto = (
            "Alternativa: menor esforço observado nesta execução, sem inferir dificuldade "
            "matemática. Comparada a todas as posições superiores: "
            f"diferença absoluta entre {criterio.upper()} ≤ "
            f"{selecao.get('tolerancia_criterio')}; "
            f"diferença absoluta entre KS ≤ {selecao['tolerancia_ks']}."
        )
    return texto + " " + selecao.get("aviso", "")


def _salvar_relatorio(destino, nome, ajuste, grupo, decisao, selecao):
    criterio = grupo["criterio"]
    linhas = [
        f"# {nome}: {ajuste.get('nome', ajuste['familia'])}",
        "",
        f"Papel: **{rotulo_papel_modelo(decisao['papel'])}**; posição: {decisao['posicao']}; "
        f"método: {NOMES_METODOS.get(grupo['metodo'], grupo['metodo'])}; tipo: {grupo['tipo']}.",
        "",
        _decisao_texto(decisao, selecao, criterio),
        "",
        _metricas(ajuste, criterio),
        "",
        "Duração e nfev medem esforço observado; não estimam dificuldade matemática.",
        "",
        "[PDF/PMF individual](pdf.png) · [CDF individual](cdf.png) · "
        "[Relatório da feature, comparação completa e referências científicas]"
        "(../../../../relatorio.md)",
        "",
        "## Parâmetros",
        "",
        "| Parâmetro | Rótulo | Valor | Natureza | Limites | Significado |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for parametro in descrever_parametros_modelo(
        ajuste["parametros"], ajuste.get("limites"), ajuste["familia"]
    ):
        linhas.append(
            "| "
            + " | ".join(
                texto_celula(parametro[chave])
                for chave in ("parametro", "rotulo", "valor", "natureza", "limites", "significado")
            )
            + " |"
        )
    linhas.extend(["", "## Decisão e limites", ""])
    linhas.extend(f"- {motivo}" for motivo in decisao.get("motivos", []))
    linhas.extend(
        [
            "",
            f"Tolerância do critério: {selecao.get('tolerancia_criterio')}; "
            f"tolerância KS: {selecao['tolerancia_ks']}.",
            "",
            "## Comparações com posições superiores",
            "",
            "Δcritério e diferença KS são diferenças absolutas entre candidata e superior; "
            "menor é melhor. "
            "Tempo e nfev são valores observados nesta execução.",
            "",
            "| Superior | Posição | Δcritério absoluto | Diferença KS absoluta | "
            "Tempo candidata (s) | Tempo superior (s) | nfev candidata | nfev superior | "
            "Parâmetros candidata | Parâmetros superior | Critério próximo | KS próximo | "
            "Tempo menor | nfev menor | Parâmetros não maiores |",
            "|" + " --- |" * 15,
        ]
    )
    colunas = (
        "superior",
        "posicao_superior",
        "delta_criterio",
        "diferenca_ks",
        "tempo_candidata",
        "tempo_superior",
        "avaliacoes_candidata",
        "avaliacoes_superior",
        "parametros_candidata",
        "parametros_superior",
        "criterio_proximo",
        "ks_proximo",
        "tempo_menor",
        "avaliacoes_menores",
        "parametros_nao_maiores",
    )
    for comparacao in decisao.get("comparacoes", []):
        linhas.append(
            "| "
            + " | ".join(_celula_comparacao(chave, comparacao.get(chave)) for chave in colunas)
            + " |"
        )
    if not decisao.get("comparacoes"):
        linhas.extend(["", "Este modelo ocupa a primeira posição do ranking deste grupo."])
    linhas.extend(
        [
            "",
            "### Registro auditável",
            "",
            "```json",
            json.dumps(decisao, ensure_ascii=False, indent=2, allow_nan=False),
            "```",
            "",
        ]
    )
    destino.write_text("\n".join(linhas), encoding="utf-8")


def gerar_graficos_exclusivos(pasta, nome, observacoes, grupo, selecao):
    """Salvar somente modelos selecionados, mantendo dados em sua escala original."""
    pasta = Path(pasta)
    observacoes = numpy.asarray(observacoes, dtype=float)
    ajustes = {ajuste["familia"]: ajuste for ajuste in grupo["ajustes"]}
    artefatos = []
    for decisao in selecao["candidatos"]:
        if not decisao["selecionado"]:
            continue
        ajuste = ajustes[decisao["familia"]]
        familia = ajuste["familia"]
        tipo = grupo["tipo"]
        destino = (
            pasta
            / "modelos"
            / _componente(grupo["metodo"])
            / _componente(tipo)
            / f"{decisao['posicao']:02d}_{_componente(familia)}"
        )
        destino.mkdir(parents=True, exist_ok=True)
        modelo = congelar_distribuicao(familia, ajuste["parametros"])
        papel = rotulo_papel_modelo(decisao["papel"]).capitalize()
        titulo = (
            f"{nome} — {ajuste.get('nome', familia)} ({familia})\n"
            f"{papel} · posição {decisao['posicao']} · "
            f"{NOMES_METODOS.get(grupo['metodo'], grupo['metodo'])} · {tipo}"
        )
        subtitulo = textwrap.fill(_metricas(ajuste, grupo["criterio"]), 115)
        rodape = _decisao_texto(decisao, selecao, grupo["criterio"])
        rodape += " Consulte relatorio.md do modelo e o relatório da feature para comparações."
        for modalidade in ("pdf", "cdf"):
            figura = configurar_figura(11, 7.5, textwrap.fill(titulo, 115), subtitulo)
            eixo = figura.subplots()
            if modalidade == "pdf":
                desenhar_amostra(eixo, observacoes, tipo)
                pontos = _grade(observacoes, tipo)
                funcao = modelo.pmf if tipo == "discreto" else modelo.pdf
                eixo.plot(
                    pontos,
                    funcao(pontos),
                    color=PALETA_MODELOS[0],
                    linewidth=1.7,
                    marker="o" if tipo == "discreto" else None,
                    markersize=3,
                    label=f"{'PMF' if tipo == 'discreto' else 'PDF'} ajustada: {familia}",
                )
                estilizar_eixo(
                    eixo,
                    "Massa de probabilidade" if tipo == "discreto" else "Densidade",
                    "Valor observado (unidade original)",
                    "P(X = x)" if tipo == "discreto" else "f(x)",
                )
            else:
                _desenhar_cdf(
                    eixo,
                    observacoes,
                    modelo,
                    tipo,
                    ajuste.get("diagnosticos", {}).get("analise_ks"),
                    familia,
                )
            eixo.legend(loc="best", fontsize=8, framealpha=0.95)
            figura.supxlabel(textwrap.fill(rodape, 135), fontsize=8, ha="left", x=0.02)
            figura.savefig(destino / f"{modalidade}.png", dpi=200, bbox_inches="tight")
            figura.clear()
        _salvar_relatorio(destino / "relatorio.md", nome, ajuste, grupo, decisao, selecao)
        artefatos.append(
            {
                "familia": familia,
                "posicao": decisao["posicao"],
                "papel": decisao["papel"],
                "diretorio": destino.relative_to(pasta).as_posix(),
                **{
                    chave: (destino / arquivo).relative_to(pasta).as_posix()
                    for chave, arquivo in (
                        ("pdf", "pdf.png"),
                        ("cdf", "cdf.png"),
                        ("relatorio", "relatorio.md"),
                    )
                },
            }
        )
    return artefatos
