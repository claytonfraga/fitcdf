"""Classificação estável de modelos comparáveis, sem probabilidades fictícias."""

import math

__all__ = ["classificar_ajustes", "calcular_criterios"]


def calcular_criterios(log_verossimilhanca, quantidade_parametros, tamanho_amostral):
    aic = 2 * quantidade_parametros - 2 * log_verossimilhanca
    denominador = tamanho_amostral - quantidade_parametros - 1
    return {
        "aic": aic,
        "aicc": aic + 2 * quantidade_parametros * (quantidade_parametros + 1) / denominador
        if denominador > 0
        else None,
        "bic": math.log(tamanho_amostral) * quantidade_parametros - 2 * log_verossimilhanca,
    }


def classificar_ajustes(tentativas, criterio):
    elegiveis = [
        dict(tentativa)
        for tentativa in tentativas
        if tentativa["estado"] == "ajustada"
        and tentativa.get("elegivel", True)
        and tentativa.get(criterio) is not None
        and math.isfinite(tentativa[criterio])
    ]
    elegiveis.sort(key=lambda tentativa: (tentativa[criterio], tentativa["familia"]))
    if not elegiveis:
        return []
    melhor_pontuacao = elegiveis[0][criterio]
    pesos = (
        [math.exp(-0.5 * (tentativa[criterio] - melhor_pontuacao)) for tentativa in elegiveis]
        if criterio == "aic"
        else []
    )
    soma_pesos = math.fsum(pesos)
    for posicao, tentativa in enumerate(elegiveis, start=1):
        tentativa["posicao"] = posicao
        tentativa["diferenca"] = tentativa[criterio] - melhor_pontuacao
        if pesos:
            tentativa["suporte_relativo"] = pesos[posicao - 1] / soma_pesos
    return elegiveis
