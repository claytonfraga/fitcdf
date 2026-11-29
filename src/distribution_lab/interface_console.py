"""Componentes Rich estáticos: informação persistente e decisões auditáveis."""

import io
import os

from rich import box
from rich.cells import cell_len
from rich.console import Console, Group, RenderableType
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from distribution_lab.console import (
    formatar_metrica,
    formatar_numero,
    formatar_parametro,
    identificar_modelo,
    quebrar_linhas,
)
from distribution_lab.evidencias_console import formatar_criterio
from distribution_lab.semantica import obter_significado_parametro

NOMES_METODOS = {
    "verossimilhanca": "Máxima verossimilhança",
    "momentos": "Método dos momentos",
    "quantis": "Ajuste por quantis",
    "distancia": "Mínima distância",
    "espacamentos": "Máximo produto de espaçamentos",
}
NOMES_SUBETAPAS = {
    "preparacao_limites": "Preparação dos limites de busca",
    "estimacao": "Estimação dos parâmetros",
    "parametros_obtidos": "Parâmetros obtidos",
    "diagnosticos": "Cálculo dos diagnósticos de aderência",
    "diagnosticos_cdf": "Diagnósticos: distribuição acumulada",
    "diagnosticos_caudas": "Diagnósticos: caudas e discrepâncias",
    "diagnosticos_quantis": "Diagnósticos: quantis para classes",
    "parametros_fixados": "Avaliação dos parâmetros fornecidos",
    "bootstrap": "Calibração de aderência por simulação",
}


def permitir_cor(fluxo, sem_cor=False):
    return not sem_cor and "NO_COLOR" not in os.environ and fluxo.isatty()


def renderizar(componentes, largura, cor=False):
    destino = io.StringIO()
    console = Console(
        file=destino,
        width=largura,
        force_terminal=cor,
        color_system="standard" if cor else None,
        no_color=not cor,
        highlight=False,
        markup=False,
        emoji=False,
    )
    console.print(Group(*componentes))
    return "\n".join(linha.rstrip() for linha in destino.getvalue().splitlines())


class PainelResponsivo(Panel):
    """Preservar o título integral quando a borda não dispõe de espaço."""

    def __rich_console__(self, console, options):
        titulo = self.title if isinstance(self.title, Text) else Text(self.title or "")
        if options.max_width < 8:
            yield Group(titulo, self.renderable)
        elif titulo.plain and cell_len(titulo.plain) + 4 > options.max_width:
            yield Panel(
                Group(titulo, self.renderable),
                border_style=self.border_style,
                box=self.box,
                padding=self.padding,
                expand=True,
            )
        else:
            yield from super().__rich_console__(console, options)


def painel(titulo, linhas, estilo="cyan"):
    return PainelResponsivo(
        Text(texto_seguro("\n".join(linhas)), overflow="fold"),
        title=Text(texto_seguro(titulo), style="bold " + estilo),
        title_align="left",
        border_style=estilo,
        box=box.ROUNDED,
        padding=(0, 1),
    )


def decisao(tentativa):
    estado = tentativa.get("estado")
    if estado == "ajustada":
        if not tentativa.get("elegivel", True):
            return "Ajustado; recomendação suspensa"
        if any(not item.get("bloqueante", True) for item in tentativa.get("criterios_decisao", [])):
            return "Ajustado com ressalvas"
        return "Ajustado"
    return {
        "incompativel": "Suporte incompatível com os dados",
        "falhou": "Ajuste não concluído",
        "metodo_indisponivel": "Método não implementado",
        "configuracao_necessaria": "Configuração necessária",
        "tempo_esgotado": "Prazo excedido",
        "cancelada": "Cancelada pelo usuário",
    }.get(estado, "Sem resultado")


def identificar_metodo(tentativa):
    metodo = tentativa.get("metodo")
    return "Método: " + NOMES_METODOS.get(metodo, metodo or "não informado")


def evidencia_decisao(tentativa):
    criterios = tentativa.get("criterios_decisao", [])
    if criterios:
        return "\n".join(formatar_criterio(item) for item in criterios)
    if tentativa.get("estado") == "ajustada" and tentativa.get("elegivel", True):
        evidencia = (
            "Regra: ajuste retornado; critério de ordenação finito; nenhuma exclusão "
            "numérica registrada. Participar da comparação não atesta boa aderência."
        )
        otimizacao = tentativa.get("otimizacao", {})
        if otimizacao.get("sucesso_otimizador") is False:
            evidencia += (
                " Ressalva: o otimizador informou sucesso = falso; "
                "a convergência não está confirmada."
            )
        return evidencia
    motivos = [tentativa.get("motivo", "Causa não registrada.")]
    motivos.extend(tentativa.get("avisos") or [])
    if tentativa.get("detalhes_tecnicos"):
        motivos.append("Detalhe técnico: " + tentativa["detalhes_tecnicos"])
    return "Motivo: " + "; ".join(motivos)


def metricas_tentativa(tentativa):
    estatistica = ((tentativa.get("diagnosticos") or {}).get("ks") or {}).get("estatistica")
    return (
        "AIC "
        + formatar_metrica("aic", tentativa.get("aic"), casas=2)
        + " · KS "
        + formatar_metrica("ks", estatistica)
    )


def componentes_auditoria(tentativas, largura):
    componentes: list[RenderableType] = [Text("Auditoria das decisões", style="bold cyan")]
    if largura >= 100:
        tabela = Table(box=box.SIMPLE_HEAD, expand=True, show_lines=True, header_style="bold cyan")
        tabela.add_column("Distribuição", ratio=2)
        tabela.add_column("Decisão / métricas", ratio=2)
        tabela.add_column("Regra e evidência", ratio=4)
        for tentativa in tentativas:
            tabela.add_row(
                Text(
                    texto_seguro(
                        identificar_modelo(tentativa) + "\n" + identificar_metodo(tentativa)
                    )
                ),
                Text(decisao(tentativa) + "\n" + metricas_tentativa(tentativa)),
                Text(evidencia_decisao(tentativa)),
            )
        componentes.append(tabela)
    elif largura >= 80:
        for tentativa in tentativas:
            componentes.extend(componentes_tentativa_compacta(tentativa))
    else:
        for tentativa in tentativas:
            componentes.append(
                painel(
                    "Decisão sobre o ajuste",
                    [
                        identificar_modelo(tentativa),
                        identificar_metodo(tentativa),
                        decisao(tentativa),
                        metricas_tentativa(tentativa),
                        evidencia_decisao(tentativa),
                    ],
                    "cyan"
                    if tentativa.get("estado") == "ajustada" and tentativa.get("elegivel", True)
                    else "yellow",
                )
            )
    return componentes


def componentes_tentativa_compacta(tentativa, progresso=None):
    estilo = (
        "cyan"
        if tentativa.get("estado") == "ajustada" and tentativa.get("elegivel", True)
        else "yellow"
    )
    tabela = Table.grid(expand=True, padding=(0, 1))
    if progresso:
        tabela.add_column(width=16, no_wrap=True)
    tabela.add_column(ratio=2, min_width=12)
    tabela.add_column(ratio=2, min_width=14)
    tabela.add_column(ratio=2, min_width=18)
    celulas = [
        Text(
            texto_seguro(identificar_modelo(tentativa) + "\n" + identificar_metodo(tentativa)),
            style="bold",
        ),
        Text(decisao(tentativa), style=estilo),
        Text(metricas_tentativa(tentativa)),
    ]
    if progresso:
        celulas.insert(0, Text(progresso, style="cyan"))
    tabela.add_row(*celulas)
    evidencia = texto_seguro(evidencia_decisao(tentativa))
    return [tabela, Padding(Text(evidencia, style="dim"), (0, 0, 0, 2)), Text("")]


def apresentar_tentativa(concluidas, total, tentativa, largura, cor=False):
    percentual = round(100 * concluidas / total) if total else 0
    if largura >= 80:
        componentes = componentes_tentativa_compacta(
            tentativa, f"{concluidas}/{total} · {percentual}%"
        )
        return renderizar(componentes, largura, cor=cor)
    # Barra estática: não movimenta o cursor nem apaga o histórico.
    preenchidos = round(12 * concluidas / total) if total else 0
    barra = "━" * preenchidos + "─" * (12 - preenchidos)
    cabecalho = f"{concluidas}/{total} · {percentual}% {barra}"
    linhas = [
        identificar_modelo(tentativa),
        identificar_metodo(tentativa),
        decisao(tentativa),
        metricas_tentativa(tentativa),
    ]
    linhas.append(evidencia_decisao(tentativa))
    # Títulos Rich não quebram: o nome completo fica no corpo do painel.
    return renderizar([painel(cabecalho, linhas)], largura, cor=cor)


def apresentar_subetapa(evento, largura, cor=False):
    """Exibir uma transição real do ajuste, com parâmetros e limites legíveis."""
    metodo = NOMES_METODOS.get(evento.get("metodo"), evento.get("metodo", "Método não informado"))
    etapa = NOMES_SUBETAPAS.get(evento.get("etapa"), evento.get("etapa", "Etapa não informada"))
    recuo_titulo = min(2, max(0, largura // 8))
    recuo_conteudo = min(6, max(0, largura // 8))
    titulo = texto_seguro(f"↳ {identificar_modelo(evento)} · {metodo} / {etapa}")
    componentes = [Padding(Text(titulo, style="cyan"), (0, 0, 0, recuo_titulo))]
    parametros = evento.get("parametros") or {}
    limites = evento.get("limites") or {}
    previstos = evento.get("parametros_previstos") or []
    if previstos and not parametros:
        rotulos = [
            obter_significado_parametro(nome, evento.get("familia"))[0] for nome in previstos
        ]
        componentes.append(
            Padding(
                Text(texto_seguro("Parâmetros previstos: " + "; ".join(rotulos))),
                (0, 0, 0, recuo_conteudo),
            )
        )
    for nome in dict.fromkeys([*parametros, *limites]):
        rotulo = obter_significado_parametro(nome, evento.get("familia"))[0]
        partes = [rotulo]
        if nome in parametros:
            partes.append("valor: " + formatar_parametro(parametros[nome], casas=6))
        if nome in limites:
            minimo, maximo = limites[nome]
            if minimo == maximo:
                partes.append("fixado em " + formatar_parametro(minimo, casas=6))
            else:
                partes.append(
                    "limites: "
                    + formatar_parametro(minimo, casas=6)
                    + " a "
                    + formatar_parametro(maximo, casas=6)
                )
        componentes.append(
            Padding(Text(texto_seguro(" · ".join(partes))), (0, 0, 0, recuo_conteudo))
        )
    return renderizar(componentes, largura, cor=cor)


def apresentar_resumo_dados(nome, resumo, largura, cor=False):
    """Apresentar o perfil da feature antes de iniciar qualquer ajuste."""
    validos = resumo.get("validos", resumo.get("tamanho", resumo.get("tamanho_amostral")))
    linhas = [
        "Feature: " + texto_seguro(nome),
        "Válidos: "
        + formatar_numero(validos, casas=0)
        + " · Ausentes: "
        + formatar_numero(resumo.get("ausentes"), casas=0)
        + " · Fracionários: "
        + formatar_numero(resumo.get("fracionarios"), casas=0),
        "Média: "
        + formatar_numero(resumo.get("media"))
        + " · Mediana: "
        + formatar_numero(resumo.get("mediana")),
        "Mínimo: "
        + formatar_numero(resumo.get("minimo"))
        + " · Máximo: "
        + formatar_numero(resumo.get("maximo"))
        + " · Desvio padrão amostral: "
        + formatar_numero(resumo.get("desvio_padrao")),
        "Quartis: 25% = "
        + formatar_numero(resumo.get("primeiro_quartil"))
        + " · 50% = "
        + formatar_numero(resumo.get("mediana"))
        + " · 75% = "
        + formatar_numero(resumo.get("terceiro_quartil")),
    ]
    qualidade = [
        f"{rotulo}: {formatar_numero(resumo[chave], casas=0)}"
        for chave, rotulo in (
            ("total", "Total"),
            ("nao_numericos", "Não numéricos"),
            ("nao_finitos", "Não finitos"),
            ("unicos", "Valores distintos"),
            ("zeros", "Zeros"),
            ("negativos", "Negativos"),
        )
        if chave in resumo
    ]
    if qualidade:
        linhas.append(" · ".join(qualidade))
    if any(resumo.get(chave, 0) for chave in ("ausentes", "nao_numericos", "nao_finitos")):
        linhas.append(
            "Estatísticas dos números finitos; dados inválidos impedem o ajuste. "
            "Nenhuma linha é descartada para ajustar."
        )
    return renderizar([painel("Resumo dos dados · antes dos ajustes", linhas)], largura, cor=cor)


def texto_seguro(texto):
    """Remover controles de nomes e mensagens recebidos de arquivos/provedores."""
    return quebrar_linhas([texto], 100000)
