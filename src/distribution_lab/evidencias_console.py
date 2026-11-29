"""Tradução das decisões estruturadas em evidências auditáveis no console."""

from distribution_lab.console import formatar_contagem, formatar_numero

__all__ = ["formatar_criterio"]


def formatar_criterio(item):
    """Expõe observação, limiar e regra, preservando a precisão no JSON original."""
    codigo = item.get("codigo")
    if codigo == "fronteira_busca":
        inferior, superior = item["limites"]
        evidencia = (
            f"{item['parametro']} = {formatar_numero(item['valor'], casas=6)}; "
            f"busca [{formatar_numero(inferior, casas=6)}; "
            f"{formatar_numero(superior, casas=6)}]; "
            f"distância {formatar_numero(item['distancia'], casas=6)} "
            f"≤ tolerância {formatar_numero(item['tolerancia'], casas=6)}."
        )
    elif codigo == "contato_suporte":
        evidencia = (
            f"Extremo {item['extremo']}: observado "
            f"{formatar_numero(item['observado'], casas=6)}; "
            f"fronteira {formatar_numero(item['fronteira'], casas=6)}; "
            f"distância {formatar_numero(item['distancia'], casas=6)} "
            f"≤ tolerância {formatar_numero(item['tolerancia'], casas=6)}."
        )
    elif codigo == "suporte_inteiro":
        evidencia = (
            f"{formatar_contagem(item['observacoes_fracionarias'])} de "
            f"{formatar_contagem(item['tamanho_amostral'])} observações são fracionárias; "
            f"permitido: {formatar_contagem(item['limiar'])}."
        )
    elif codigo == "criterio_finito":
        parametros = item.get("parametros_livres")
        evidencia = (
            f"{item['criterio'].upper()} indisponível ou não finito; "
            f"{formatar_contagem(item['tamanho_amostral'])} observações; "
            f"{formatar_contagem(parametros) if parametros is not None else 'não informado'} "
            "parâmetros livres."
        )
    elif codigo == "pico_singular":
        evidencia = (
            f"Diferença logarítmica máxima "
            f"{formatar_numero(item['diferenca_log_maxima'], casas=6)} "
            f"> limiar {formatar_numero(item['limiar_log'], casas=6)}; "
            f"{formatar_contagem(item['observacoes_afetadas'])} observações afetadas; "
            f"deslocamento {formatar_numero(item['deslocamento'], casas=6)}."
        )
    elif codigo == "cauda_fora_amostra":
        evidencia = (
            f"Transição {formatar_numero(item['transicao'], casas=6)}; "
            f"amostra de {formatar_numero(item['minimo'], casas=6)} "
            f"a {formatar_numero(item['maximo'], casas=6)}."
        )
    elif codigo == "convergencia_nao_confirmada":
        evidencia = (
            f"Otimizador não confirmou convergência; "
            f"{formatar_contagem(item['avaliacoes'])} avaliações; orçamento solicitado "
            f"{formatar_contagem(item['orcamento_solicitado'])}. "
            + item.get("mensagem_otimizador", "").replace(
                "Maximum number of iterations has been exceeded.",
                "Número máximo de iterações atingido.",
            )
        )
    else:
        evidencia = item.get("evidencia", "Evidência não registrada.")
    consequencia = ""
    if "bloqueante" in item:
        consequencia = (
            " Recomendação suspensa por esta verificação."
            if item["bloqueante"]
            else " Ressalva: não exclui da comparação."
        )
    return evidencia + " Regra: " + item.get("regra", "Regra não registrada.") + consequencia
