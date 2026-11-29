"""Relatórios de console centrados na decisão do usuário, sem alterar cálculos."""

from collections import Counter
from pathlib import Path

from rich import box
from rich.console import RenderableType
from rich.table import Table
from rich.text import Text

from distribution_lab.console import (
    formatar_contagem,
    formatar_metrica,
    formatar_numero,
    formatar_parametro,
    formatar_percentual,
    identificar_modelo,
    largura_terminal,
    quebrar_linhas,
)
from distribution_lab.explicacao_selecao import linhas_selecao, rotulo_papel_modelo
from distribution_lab.interface_console import (
    componentes_auditoria,
    decisao,
    metricas_tentativa,
    painel,
    renderizar,
)
from distribution_lab.semantica import descrever_metricas_modelo, descrever_parametros_modelo

__all__ = [
    "apresentar_classificacao",
    "apresentar_catalogo",
    "apresentar_analise",
    "formatar_numero",
    "formatar_percentual",
]

NOMES_METODOS = {
    "verossimilhanca": "Máxima verossimilhança",
    "momentos": "Método dos momentos",
    "quantis": "Ajuste por quantis",
    "distancia": "Mínima distância",
    "espacamentos": "Máximo produto de espaçamentos",
}
NOMES_TIPOS = {"continuo": "Modelos contínuos", "discreto": "Modelos discretos"}
NOMES_COLUNAS = {
    "analisada": "concluída",
    "sem_ajuste_elegivel": "sem modelo recomendado",
    "dados_invalidos": "dados inválidos",
    "nao_numerica": "não numérica",
    "constante": "sem variabilidade",
    "insuficiente": "amostra insuficiente",
    "incompativel": "incompatível",
    "cancelada": "cancelada",
}


def nome_criterio(grupo):
    return {
        "aic": "AIC",
        "aicc": "AIC corrigido",
        "bic": "BIC",
        "distancia": "Distância CvM",
        "objetivo": "Objetivo de espaçamentos",
    }.get(grupo["criterio"], grupo["criterio"])


def descrever_grupo(grupo):
    return (
        f"{NOMES_TIPOS[grupo['tipo']]} | {NOMES_METODOS[grupo['metodo']]} | {nome_criterio(grupo)}"
    )


def resumo_recomendacao(grupo):
    ajustes = grupo["ajustes"]
    if not ajustes:
        return ["Nenhum modelo elegível neste grupo."]
    melhor = ajustes[0]
    linhas = [
        f"Primeira colocada: {identificar_modelo(melhor)}.",
        f"Melhor pontuação: {nome_criterio(grupo)} "
        f"{formatar_metrica(grupo['criterio'], melhor[grupo['criterio']], casas=2)} "
        "(menor é melhor).",
    ]
    if melhor.get("suporte_relativo") is not None:
        linhas.append(
            "Maior suporte relativo: "
            + formatar_metrica("suporte_relativo", melhor["suporte_relativo"])
            + " "
            f"entre {len(ajustes)} candidatas deste ranking."
        )
        if len(ajustes) == 1:
            linhas.append("Uma candidata elegível: 100% decorre da normalização.")
    else:
        linhas.append("Suporte relativo de Akaike não calculado para este critério.")
    return linhas


def bloco_semantico(ajuste, tentativa):
    linhas = ["", f"Detalhes: {identificar_modelo(ajuste)}", "Parâmetros:"]
    for item in descrever_parametros_modelo(
        ajuste.get("parametros"), ajuste.get("limites"), ajuste.get("familia")
    ):
        intervalo = (
            f"{formatar_parametro(item['limites'][0])} a {formatar_parametro(item['limites'][1])}"
            if item["limites"]
            else "não informado"
        )
        linhas.extend(
            [
                f"  {item['parametro']}: {formatar_parametro(item['valor'])} "
                f"({item['natureza']}; busca: {intervalo})",
                f"  {item['rotulo']}: {item['significado']}",
            ]
        )
    linhas.append("Métricas:")
    for item in descrever_metricas_modelo(tentativa, ajuste):
        texto = formatar_metrica(item["chave"], item["valor"])
        linhas.extend([f"  {item['rotulo']}: {texto}", f"  {item['significado']}"])
    return linhas


def caminho_legivel(caminho):
    caminho = Path(caminho)
    try:
        return str(caminho.relative_to(Path.cwd()))
    except ValueError:
        return str(caminho)


def componentes_ranking(grupo, largura, limite):
    ajustes = grupo["ajustes"]
    exibidos = ajustes if limite == 0 else ajustes[:limite]
    componentes: list[RenderableType] = [Text(descrever_grupo(grupo), style="bold cyan")]
    if not ajustes:
        return [
            *componentes,
            painel("Sem comparação", ["Nenhum ajuste elegível neste grupo."], "yellow"),
        ]
    componentes.append(
        Text("Menor pontuação é melhor · Diferença = distância para a primeira colocada.")
    )
    registros = []
    for ajuste in exibidos:
        ks = ((ajuste.get("diagnosticos") or {}).get("ks") or {}).get("estatistica")
        registros.append(
            [
                str(ajuste["posicao"]),
                identificar_modelo(ajuste),
                formatar_metrica(grupo["criterio"], ajuste[grupo["criterio"]], casas=2),
                formatar_metrica("diferenca", ajuste["diferenca"], casas=2),
                formatar_metrica("suporte_relativo", ajuste.get("suporte_relativo")),
                formatar_metrica("ks", ks),
            ]
        )
    cabecalhos = ["Pos.", "Distribuição", nome_criterio(grupo), "Diferença", "Suporte", "KS"]
    larguras = [
        max(len(linha[indice]) for linha in [cabecalhos, *registros]) for indice in range(6)
    ]
    cabe_tabela = (
        sum(tamanho for indice, tamanho in enumerate(larguras) if indice != 1) + 30 <= largura
    )
    if largura >= 80 and cabe_tabela:
        tabela = Table(box=box.SIMPLE_HEAD, expand=True, header_style="bold cyan", padding=(0, 1))
        for indice, cabecalho in enumerate(cabecalhos):
            if indice == 1:
                tabela.add_column(cabecalho, ratio=1, overflow="fold")
            else:
                tabela.add_column(cabecalho, justify="right", width=larguras[indice], no_wrap=True)
        for ajuste, registro in zip(exibidos, registros, strict=True):
            tabela.add_row(
                *[Text(valor, overflow="fold") for valor in registro],
                style="bold" if ajuste["posicao"] == 1 else "",
            )
        componentes.append(tabela)
    else:
        for ajuste in exibidos:
            componentes.append(
                painel(
                    f"Posição {ajuste['posicao']}",
                    [
                        f"Posição {ajuste['posicao']}: {identificar_modelo(ajuste)}",
                        f"Pontuação: {nome_criterio(grupo)} "
                        + formatar_metrica(grupo["criterio"], ajuste[grupo["criterio"]], casas=2),
                        f"Diferença: {formatar_metrica('diferenca', ajuste['diferenca'], casas=2)}",
                        "Suporte relativo: "
                        + formatar_metrica("suporte_relativo", ajuste.get("suporte_relativo")),
                        metricas_tentativa(ajuste),
                    ],
                )
            )
    if len(exibidos) < len(ajustes):
        componentes.append(
            Text(f"Mais {len(ajustes) - len(exibidos)} candidatas; --limite 0 mostra todas.")
        )
    return componentes


def componentes_conclusao(grupo):
    linhas = resumo_recomendacao(grupo)
    if grupo["ajustes"]:
        melhor = grupo["ajustes"][0]
        ks = ((melhor.get("diagnosticos") or {}).get("ks") or {}).get("estatistica")
        if ks is not None:
            linhas.append(
                f"KS {formatar_metrica('ks', ks)}: afastamento máximo de "
                f"{formatar_numero(100 * ks, casas=1)} pontos percentuais entre acumuladas."
            )
        menor_ks = ks if ks is not None else float("inf")
        mais_aderente = None
        for candidata in grupo["ajustes"][1:]:
            ks_candidata = ((candidata.get("diagnosticos") or {}).get("ks") or {}).get(
                "estatistica"
            )
            if ks_candidata is not None and ks_candidata < menor_ks:
                mais_aderente = candidata
                menor_ks = ks_candidata
        if mais_aderente is not None:
            linhas.append(
                f"Mais aderente segundo KS: {identificar_modelo(mais_aderente)}"
                f" · {formatar_metrica('ks', menor_ks)}."
            )
        linhas.extend(
            [
                "Adequação absoluta: não confirmada pela posição no ranking.",
                "Comparação exploratória: regularidade do critério não certificada.",
                "Diagnósticos adicionais: use --detalhes; "
                "analisar também gera relatório e gráficos.",
            ]
        )
    linhas.append("O suporte relativo não é a probabilidade de a distribuição ser verdadeira.")
    titulo = "Classificação pelo critério" if grupo["ajustes"] else "Sem candidata comparável"
    return painel(titulo + " · " + nome_criterio(grupo), linhas)


def componentes_comparacao(resultado, largura, limite, detalhes):
    componentes = []
    elegiveis = sum(len(grupo["ajustes"]) for grupo in resultado["classificacoes"])
    contagens = Counter(decisao(tentativa) for tentativa in resultado["tentativas"])
    configuracao = resultado["configuracao"]
    tempo_limite = configuracao.get("tempo_limite")
    prazo = (
        "Sem limite de tempo"
        if tempo_limite is None
        else f"Prazo por tentativa: {formatar_numero(tempo_limite)} segundos"
    )
    componentes.append(
        painel(
            "Balanço do processamento",
            [
                f"{formatar_contagem(len(resultado['tentativas']))} tentativas · "
                f"{formatar_contagem(elegiveis)} comparáveis",
                " · ".join(f"{rotulo}: {quantidade}" for rotulo, quantidade in contagens.items()),
                prazo,
                "Comparável = participa da ordenação; não significa ajuste "
                "estatisticamente adequado.",
            ],
        )
    )
    for grupo in resultado["classificacoes"]:
        componentes.extend(componentes_ranking(grupo, largura, limite))
        if detalhes:
            for ajuste in grupo["ajustes"]:
                componentes.append(
                    painel("Parâmetros e diagnósticos", bloco_semantico(ajuste, ajuste))
                )
    componentes.extend(componentes_auditoria(resultado["tentativas"], largura))
    componentes.append(
        painel(
            "Como interpretar as métricas",
            [
                "Setas junto aos valores: ↑ maior é melhor; ↓ menor é melhor para a métrica.",
                "Parâmetros, tempo, contagens e valores-p não são pontuações de qualidade.",
                "AIC: equilíbrio entre ajuste e complexidade; menor é melhor dentro "
                "do mesmo grupo.",
                "Diferença: pontuação menos a menor pontuação do grupo; zero "
                "identifica a primeira.",
                "Suporte: peso relativo de Akaike, normalizado entre as candidatas "
                "elegíveis (somente AIC).",
                "KS: maior distância entre a distribuição empírica e a ajustada; menor é melhor.",
                "Exemplo: KS 0,081 = diferença máxima de 8,1 pontos percentuais na acumulada.",
                "KS não é probabilidade nem possui corte automático nesta seleção. "
                "Parâmetros estimados exigem calibração do valor-p.",
                "Limites numéricos geram ressalvas; não comprovam irregularidade "
                "nem excluem por si só.",
                "AIC de modelos contínuos e discretos não é comparável diretamente.",
            ],
            "blue",
        )
    )
    return componentes


def apresentar_classificacao(
    resultado, limite=0, detalhes=False, largura=None, embutido=False, cor=False
):
    largura = largura or largura_terminal()
    configuracao = resultado["configuracao"]
    contexto = [f"Amostra: {formatar_contagem(configuracao['tamanho_amostral'])} observações"]
    if resultado.get("amostra"):
        contexto.extend(
            [
                "Arquivo: " + resultado["amostra"]["arquivo"],
                "Feature: " + resultado["amostra"]["coluna"],
            ]
        )
    if resultado.get("interrompida"):
        contexto.insert(0, "EXECUÇÃO INTERROMPIDA · resultados parciais")
    componentes = [] if embutido else [painel("DISTRIBUTION LAB · Comparação", contexto)]
    componentes.extend(componentes_comparacao(resultado, largura, limite, detalhes))
    if not embutido:
        componentes.append(Text("Conclusão da análise", style="bold cyan"))
        for grupo in resultado["classificacoes"]:
            componentes.append(componentes_conclusao(grupo))
            if grupo.get("selecao_modelos"):
                componentes.append(
                    painel(
                        "Modelos individuais · menor esforço observado",
                        linhas_selecao(grupo, grupo["selecao_modelos"]),
                    )
                )
    return renderizar(componentes, largura, cor)


def apresentar_analise(resultado, limite=0, detalhes=False, largura=None, cor=False):
    largura = largura or largura_terminal()
    perfil = resultado["perfil"]
    selecionadas = [
        (nome, coluna)
        for nome, coluna in resultado["colunas"].items()
        if coluna["estado"] != "ignorada"
    ]
    contexto = [
        "Arquivo: " + perfil["arquivo"],
        f"Dataset: {formatar_contagem(perfil['linhas'])} observações · "
        f"{formatar_contagem(perfil['colunas'])} colunas",
        f"Features selecionadas: {len(selecionadas)}",
    ]
    if resultado.get("interrompida"):
        contexto.insert(0, "EXECUÇÃO INTERROMPIDA · relatório parcial")
    componentes = [painel("DISTRIBUTION LAB · Análise", contexto)]
    for nome, coluna in selecionadas:
        linhas = [
            "Feature: " + nome,
            "Situação: " + NOMES_COLUNAS.get(coluna["estado"], coluna["estado"]),
        ]
        if coluna.get("resumo"):
            resumo = coluna["resumo"]
            linhas.extend(
                [
                    f"Média: {formatar_numero(resumo['media'])} · Mediana: "
                    f"{formatar_numero(resumo['mediana'])}",
                    f"Mínimo: {formatar_numero(resumo['minimo'])} · Máximo: "
                    f"{formatar_numero(resumo['maximo'])}",
                    "Desvio padrão: " + formatar_numero(resumo["desvio_padrao"]),
                ]
            )
            if "validos" in resumo:
                linhas.extend(
                    [
                        f"Válidas: {formatar_contagem(resumo['validos'])} · "
                        f"Ausentes: {formatar_contagem(resumo['ausentes'])}",
                        f"Q1: {formatar_numero(resumo['primeiro_quartil'])} · "
                        f"Q3: {formatar_numero(resumo['terceiro_quartil'])}",
                        "Observações fracionárias: " + formatar_contagem(resumo["fracionarios"]),
                    ]
                )
        componentes.append(painel("Perfil da feature", linhas))
        if coluna.get("comparacao"):
            componentes.extend(
                componentes_comparacao(coluna["comparacao"], largura, limite, detalhes)
            )
        else:
            componentes.append(
                painel(
                    "Análise indisponível",
                    [coluna.get("motivo", "Sem ajuste disponível.")],
                    "yellow",
                )
            )
    componentes.append(Text("Conclusão da análise", style="bold cyan"))
    for nome, coluna in selecionadas:
        componentes.append(Text("Feature: " + nome, style="bold"))
        if coluna.get("comparacao"):
            for grupo in coluna["comparacao"]["classificacoes"]:
                componentes.append(Text(descrever_grupo(grupo)))
                componentes.append(componentes_conclusao(grupo))
                if grupo.get("selecao_modelos"):
                    componentes.append(
                        painel(
                            "Modelos individuais · menor esforço observado",
                            linhas_selecao(grupo, grupo["selecao_modelos"]),
                        )
                    )
    for nome, pasta in resultado.get("artefatos", {}).get("features", {}).items():
        componentes.append(
            painel(
                "Arquivos para analisar em detalhes",
                [
                    "Feature: " + nome,
                    "Pasta: " + caminho_legivel(pasta),
                    "Relatório e interpretação → relatorio.md",
                    "Tabela de resultados → resultados.csv",
                    "Parâmetros e métricas completos → resultado.json",
                    *[
                        f"{rotulo_papel_modelo(modelo['papel']).capitalize()} · "
                        f"posição {modelo['posicao']} · "
                        f"{modelo['familia']} · {modelo['metodo']}/{modelo['tipo']}: "
                        f"{modelo['pdf']} · {modelo['cdf']} · {modelo['relatorio']}"
                        for modelo in resultado["artefatos"]
                        .get("modelos_individuais", {})
                        .get(nome, [])
                    ],
                    "Gráficos comparativos (na mesma pasta):",
                    "pdf.png · cdf.png · densidade.png · acumulada.png",
                    "quantis.png",
                    "probabilidades.png · sobrevivencia.png",
                    "criterios.png · serie.png",
                ],
            )
        )
    return renderizar(componentes, largura, cor)


def apresentar_catalogo(catalogo, largura=None):
    largura = largura or largura_terminal()
    linhas = [
        "Distribution Lab",
        f"Catálogo científico — provedor {catalogo['versao']}",
        f"{formatar_contagem(len(catalogo['familias']))} famílias disponíveis",
        "",
    ]
    for familia in catalogo["familias"]:
        linhas.extend(
            [
                f"{familia['identificador']} | {familia['nome']} | {familia['tipo']}",
                "  Métodos: " + ", ".join(familia["metodos"]),
                "  Parâmetros: " + ", ".join(familia["parametros"]),
            ]
        )
    return quebrar_linhas(linhas, largura)
