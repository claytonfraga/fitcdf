"""Orquestração por coluna de qualquer dataset tabular suportado."""

from collections import Counter

from distribution_lab.comparacao import comparar_distribuicoes
from distribution_lab.dados import (
    ler_dataset,
    resolver_diretorio_resultados,
    resolver_entrada_dataset,
    resumir_observacoes,
)
from distribution_lab.selecao_modelos import normalizar_politica

__all__ = ["analisar_dataset"]


def analisar_dataset(
    caminho,
    *,
    colunas=None,
    ignorar=None,
    separador=None,
    decimal=".",
    arquivo=None,
    progresso=None,
    progresso_tentativa=None,
    progresso_etapa=None,
    progresso_resumo=None,
    progresso_subetapa=None,
    diretorio_resultados=None,
    salvar_artefatos=True,
    contexto_execucao=None,
    metadados_auditoria=None,
    **opcoes_comparacao,
):
    normalizar_politica(
        opcoes_comparacao.get("tolerancias_alternativas"),
        opcoes_comparacao.get("tolerancia_ks_alternativas", 0.01),
    )
    if not colunas:
        raise ValueError("Selecione explicitamente pelo menos uma feature para análise.")
    caminho_resolvido = resolver_entrada_dataset(caminho, arquivo=arquivo)
    if progresso_etapa:
        progresso_etapa("leitura", str(caminho_resolvido))
    perfil, perfis_colunas = ler_dataset(caminho_resolvido, separador=separador, decimal=decimal)
    selecionadas = set(colunas)
    ignoradas = set(ignorar or [])
    desconhecidas = (selecionadas | ignoradas) - set(perfis_colunas)
    if desconhecidas:
        raise ValueError("Colunas não encontradas: " + ", ".join(sorted(desconhecidas)))
    if not selecionadas - ignoradas:
        raise ValueError("Nenhuma coluna selecionada para análise.")
    resultados = {}
    amostras = {}
    interrompida = False
    for nome, perfil_coluna in perfis_colunas.items():
        valores = perfil_coluna.pop("valores")
        if nome in selecionadas - ignoradas:
            amostras[nome] = valores
        resultado = {"qualidade": perfil_coluna, "observacoes_numericas": len(valores)}
        resultados[nome] = resultado
        if nome in selecionadas - ignoradas:
            resultado["resumo"] = resumir_observacoes(valores, perfil_coluna)
            if progresso_resumo:
                progresso_resumo(nome, resultado["resumo"])
        if nome not in selecionadas or nome in ignoradas:
            resultado.update(
                estado="ignorada", motivo="Coluna excluída por configuração explícita."
            )
        elif interrompida:
            resultado.update(estado="cancelada", motivo="Análise interrompida antes desta coluna.")
        elif not valores and perfil_coluna["nao_numericos"] and not perfil_coluna["nao_finitos"]:
            resultado.update(
                estado="nao_numerica", motivo="Não contém observações numéricas finitas."
            )
        elif any(perfil_coluna.values()):
            resultado.update(
                estado="dados_invalidos",
                motivo="Há ausências, textos misturados ou valores não finitos; "
                "nenhuma linha foi descartada para ajustar.",
            )
        elif len(valores) < 2:
            resultado.update(
                estado="insuficiente", motivo="São necessárias pelo menos duas observações."
            )
        elif min(valores) == max(valores):
            resultado.update(estado="constante", motivo="A coluna não tem variabilidade.")
        else:
            if progresso:
                progresso(nome)
            try:
                comparacao = comparar_distribuicoes(
                    valores,
                    progresso=progresso_tentativa,
                    progresso_subetapa=progresso_subetapa,
                    contexto_execucao={
                        **(contexto_execucao or {}),
                        "feature": nome,
                        "arquivo": str(caminho_resolvido),
                    },
                    **opcoes_comparacao,
                )
            except ValueError as condicao:
                resultado.update(estado="incompativel", motivo=str(condicao))
                continue
            resultado["comparacao"] = comparacao
            interrompida = comparacao["interrompida"]
            elegiveis = any(grupo["ajustes"] for grupo in comparacao["classificacoes"])
            resultado["estado"] = (
                "cancelada" if interrompida else "analisada" if elegiveis else "sem_ajuste_elegivel"
            )
    relatorio = {
        "perfil": perfil,
        "colunas": resultados,
        "interrompida": interrompida,
        "estados": dict(Counter(resultado["estado"] for resultado in resultados.values())),
        "aviso": "Análises univariadas independentes por coluna. Nomes não determinam "
        "domínio, papel de alvo, identificador ou lei probabilística.",
    }
    if metadados_auditoria:
        relatorio["auditoria"] = metadados_auditoria
    if salvar_artefatos:
        from distribution_lab.relatorios import salvar_relatorios

        destino_resultados = resolver_diretorio_resultados(caminho_resolvido, diretorio_resultados)
        if progresso_etapa:
            progresso_etapa("relatorios", str(destino_resultados))
        relatorio["artefatos"] = salvar_relatorios(relatorio, amostras, destino_resultados)
    return relatorio
