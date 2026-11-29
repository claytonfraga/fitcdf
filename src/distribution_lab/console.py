"""Primitivas de apresentação textual, sem dependência do motor estatístico."""

import math
import os
import re
import shutil
import sys
import textwrap
import unicodedata


def largura_terminal(fluxo=None):
    try:
        configurada = int(os.environ.get("COLUMNS", "0"))
    except ValueError:
        configurada = 0
    try:
        fisica = os.get_terminal_size((fluxo or sys.stdout).fileno()).columns
    except (AttributeError, OSError, ValueError):
        fisica = 0
    if configurada > 0:
        largura = min(configurada, fisica) if fisica > 0 else configurada
    else:
        largura = fisica or shutil.get_terminal_size((88, 24)).columns
    return max(1, min(largura, 120))


def largura_visual(texto):
    return sum(
        0
        if unicodedata.combining(caractere)
        else 2
        if unicodedata.east_asian_width(caractere) in {"W", "F"}
        else 1
        for caractere in texto
    )


def quebrar_linhas(linhas, largura):
    largura = max(1, largura)
    saida = []
    for texto in linhas:
        texto = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(texto))
        for linha in texto.replace("\r", " ").split("\n"):
            linha = "".join(
                caractere
                for caractere in linha
                if not unicodedata.category(caractere).startswith("C")
            )
            prefixo = linha[: len(linha) - len(linha.lstrip())][: min(6, largura // 4)]
            envolvidas = textwrap.wrap(
                linha.strip(),
                width=largura,
                initial_indent=prefixo,
                subsequent_indent=prefixo,
                break_long_words=True,
                break_on_hyphens=False,
            ) or [""]
            for envolvida in envolvidas:
                # Caracteres de largura dupla também precisam caber no terminal.
                atual = ""
                for caractere in envolvida:
                    if largura_visual(atual + caractere) > largura:
                        saida.append(atual.rstrip())
                        atual = ""
                    atual += caractere
                saida.append(atual.rstrip())
    return "\n".join(saida)


def formatar_contagem(valor):
    return f"{int(valor):,}".replace(",", ".")


def formatar_numero(valor, casas=3):
    if valor is None or not math.isfinite(valor):
        return "indisponível"
    modulo = abs(valor)
    if modulo >= 1e15:
        return "pelo menos 1 quatrilhão" if valor > 0 else "no máximo -1 quatrilhão"
    if 0 < modulo < 1e-6:
        return "menor que 0,000001" if valor > 0 else "maior que -0,000001"
    if 0 < modulo < 0.001:
        casas = max(casas, 6)
    texto = f"{valor:,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return texto


def formatar_percentual(valor):
    if valor is None or not math.isfinite(valor):
        return "não calculado"
    if 0 < valor < 0.001:
        return "menos de 0,1%"
    return f"{100 * valor:.1f}%".replace(".", ",")


DIRECAO_METRICAS = {
    "aic": "↓",
    "aicc": "↓",
    "bic": "↓",
    "distancia": "↓",
    "objetivo": "↓",
    "diferenca": "↓",
    "ks": "↓",
    "cvm": "↓",
    "ad": "↓",
    "qui_quadrado": "↓",
    "log_verossimilhanca": "↑",
    "suporte_relativo": "↑",
}


def formatar_metrica(chave, valor, casas=3):
    texto = (
        formatar_percentual(valor) if chave == "suporte_relativo" else formatar_numero(valor, casas)
    )
    seta = DIRECAO_METRICAS.get(chave)
    return f"{seta} {texto}" if seta and valor is not None else texto


def formatar_parametro(valor, casas=6):
    if isinstance(valor, (list, tuple)):
        return "[" + "; ".join(formatar_numero(item, casas) for item in valor) + "]"
    return formatar_numero(valor, casas)


def formatar_duracao(segundos):
    total = max(0, int(round(segundos)))
    minutos, segundos_restantes = divmod(total, 60)
    horas, minutos_restantes = divmod(minutos, 60)
    if horas:
        return f"{horas} h {minutos_restantes:02d} min {segundos_restantes:02d} s"
    if minutos:
        return f"{minutos} min {segundos_restantes:02d} s"
    return f"{segundos_restantes} s"


def identificar_modelo(tentativa):
    identificador = tentativa["familia"]
    nome = tentativa.get("nome") or identificador
    return nome if nome == identificador else f"{nome} ({identificador})"


def escrever_progresso(texto):
    texto = quebrar_linhas([texto], largura_terminal(sys.stderr))
    codificacao = getattr(sys.stderr, "encoding", None) or "utf-8"
    try:
        texto.encode(codificacao)
    except UnicodeEncodeError:
        texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    print(texto, file=sys.stderr, flush=True)
