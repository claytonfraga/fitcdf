"""Apresenta a seleção auditada sem recalcular decisões ou alterar o ranking."""

import math
from decimal import Decimal
from urllib.parse import quote

from distribution_lab.console import formatar_numero
from distribution_lab.interface_console import NOMES_METODOS

__all__ = ["linhas_selecao", "markdown_selecao", "rotulo_papel_modelo"]


def rotulo_papel_modelo(papel: str) -> str:
    return "primeira colocada pelo critério" if papel == "vencedora" else papel


def _numero(valor):
    """Preserva diferenças pequenas e nunca apresenta um positivo como zero."""
    if valor is None:
        return "não informado"
    if not math.isfinite(valor):
        return "não finito"
    if valor != 0 and (abs(valor) < 0.000001 or abs(valor) >= 1e15):
        return format(Decimal(str(valor)), "f").replace(".", ",")
    texto = formatar_numero(valor, casas=9)
    return texto.rstrip("0").rstrip(",")


def _verificacao(valor):
    if valor is None:
        return "não demonstrada"
    return "atendida" if valor else "não atendida"


def _regras(grupo, selecao):
    tolerancia = selecao["tolerancia_criterio"]
    limite = _numero(tolerancia) if tolerancia is not None else "não configurada"
    return [
        f"Grupo: {grupo['tipo']} · {NOMES_METODOS.get(grupo['metodo'], grupo['metodo'])} · "
        f"critério {grupo['criterio'].upper()}.",
        f"Proximidade do critério: diferença absoluta ≤ {limite}; "
        f"diferença absoluta entre estatísticas KS ≤ {_numero(selecao['tolerancia_ks'])}.",
        "Alternativa exige TODAS as condições em relação a cada superior do ranking: "
        "critério próximo E KS próximo E tempo estritamente menor E avaliações do objetivo "
        "estritamente menores E número de parâmetros livres não maior.",
        "Tempo é a duração total observada da tentativa, incluindo inicialização, ajuste, "
        "diagnósticos e bootstrap solicitado; exclui espera na fila. "
        "Concorrência e hardware influenciam essa observação.",
        "Avaliações do objetivo e parâmetros livres são indicadores de esforço observado "
        "e dimensão, não de dificuldade matemática, condicionamento ou identificabilidade. "
        "Valores ausentes não são zero; zero analítico só vale quando registrado.",
        "Proximidade operacional não demonstra equivalência estatística, vantagem universal "
        "ou adequação absoluta: dois ajustes próximos podem ser ruins. Diferença entre "
        "estatísticas KS não é distância entre as CDFs, teste de equivalência nem valor-p.",
        "A primeira colocada tem a menor pontuação entre as elegíveis deste grupo. "
        "As alternativas consideram somente as posições 2–4; o ranking permanece inalterado.",
        str(selecao.get("aviso") or ""),
    ]


def _verificacoes_par(comparacao, selecao):
    limite = selecao["tolerancia_criterio"]
    limite_texto = _numero(limite) if limite is not None else "não configurada"
    regras = [
        (
            "Critério",
            "diferença absoluta " + _numero(comparacao.get("delta_criterio")),
            "≤",
            limite_texto,
            "criterio_proximo",
        ),
        (
            "KS",
            "diferença absoluta " + _numero(comparacao.get("diferenca_ks")),
            "≤",
            _numero(selecao["tolerancia_ks"]),
            "ks_proximo",
        ),
        (
            "Tempo total observado (s)",
            _numero(comparacao.get("tempo_candidata")),
            "<",
            _numero(comparacao.get("tempo_superior")),
            "tempo_menor",
        ),
        (
            "Avaliações do objetivo",
            _numero(comparacao.get("avaliacoes_candidata")),
            "<",
            _numero(comparacao.get("avaliacoes_superior")),
            "avaliacoes_menores",
        ),
        (
            "Parâmetros livres",
            _numero(comparacao.get("parametros_candidata")),
            "≤",
            _numero(comparacao.get("parametros_superior")),
            "parametros_nao_maiores",
        ),
    ]
    return regras


def _linhas_par(comparacao, selecao):
    return [
        f"Comparação com posição {comparacao['posicao_superior']}: {comparacao['superior']} "
        "(valores da candidata à esquerda, da superior à direita nas comparações de custo).",
        *[
            f"{rotulo}: {esquerda} {operador} {direita}; {_verificacao(comparacao.get(flag))}."
            for rotulo, esquerda, operador, direita, flag in _verificacoes_par(comparacao, selecao)
        ],
    ]


def _linhas_selecao(grupo, selecao, incluir_evidencias):
    linhas = [linha for linha in _regras(grupo, selecao) if linha]
    candidatos = selecao["candidatos"]
    if not any(c["selecionado"] and c["papel"] == "vencedora" for c in candidatos):
        linhas.append("Nenhuma candidata elegível para liderar o ranking deste grupo.")
    if not any(c["selecionado"] and c["papel"] == "alternativa" for c in candidatos):
        linhas.append("Nenhuma alternativa selecionada neste grupo.")
    for candidata in candidatos:
        papel = rotulo_papel_modelo(candidata["papel"])
        if candidata["papel"] == "alternativa":
            papel += " selecionada" if candidata["selecionado"] else " não selecionada"
        linhas.append(f"Posição {candidata['posicao']}: {candidata['familia']} — {papel}.")
        linhas.extend(f"Motivo: {motivo}" for motivo in candidata["motivos"])
        if incluir_evidencias:
            for comparacao in candidata["comparacoes"]:
                linhas.extend(_linhas_par(comparacao, selecao))
    return linhas


def linhas_selecao(grupo, selecao) -> list[str]:
    """Expõe razões e evidências fornecidas pela política, inclusive rejeições."""
    return _linhas_selecao(grupo, selecao, incluir_evidencias=True)


def _texto_md(texto):
    return (
        str(texto)
        .replace("\\", "\\\\")
        .replace("*", "\\*")
        .replace("_", "\\_")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("|", "\\|")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def markdown_selecao(grupo, selecao, artefatos=()) -> str:
    """Publica a mesma explicação do console e links relativos aos modelos individuais."""
    linhas = ["### Seleção dos modelos individuais", ""]
    linhas.extend(
        f"- {_texto_md(linha)}"
        for linha in _linhas_selecao(grupo, selecao, incluir_evidencias=False)
    )
    for candidata in selecao["candidatos"]:
        for comparacao in candidata["comparacoes"]:
            linhas.extend(
                [
                    "",
                    f"**Posição {candidata['posicao']}: {_texto_md(candidata['familia'])}** — "
                    + _texto_md(_linhas_par(comparacao, selecao)[0]),
                    "",
                    "| Verificação | Evidência numérica | Resultado |",
                    "| --- | --- | --- |",
                ]
            )
            for rotulo, esquerda, operador, direita, flag in _verificacoes_par(comparacao, selecao):
                evidencia = _texto_md(f"{esquerda} {operador} {direita}")
                resultado = _verificacao(comparacao.get(flag))
                linhas.append(f"| {rotulo} | {evidencia} | {resultado} |")
    for artefato in artefatos:
        familia = _texto_md(artefato["familia"])
        linhas.extend(
            [
                "",
                f"#### Posição {artefato['posicao']}: {familia} — "
                f"{rotulo_papel_modelo(artefato['papel'])}",
                "",
                "Pasta: " + _texto_md(artefato["diretorio"]),
                "",
                f"[Relatório individual]({quote(str(artefato['relatorio']), safe='/')})",
                "",
            ]
        )
        for chave, rotulo in (("pdf", "PDF/PMF"), ("cdf", "CDF")):
            caminho = quote(str(artefato[chave]), safe="/")
            linhas.extend(
                [
                    f"[{rotulo}]({caminho})",
                    "",
                    f"![{rotulo} de {familia}]({caminho})",
                    "",
                ]
            )
    return "\n".join(linhas).rstrip() + "\n"
