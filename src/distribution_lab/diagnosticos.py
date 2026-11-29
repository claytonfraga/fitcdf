"""Estatísticas de aderência com contratos distintos para dados discretos."""

import math
import warnings
from typing import Any

import numpy

from distribution_lab.aceleracao import calcular_distancias_gpu, selecionar_backend
from distribution_lab.catalogo import obter_distribuicao

__all__ = [
    "medir_aderencia",
    "congelar_distribuicao",
    "calibrar_aderencia",
    "analisar_kolmogorov_smirnov",
]


def congelar_distribuicao(familia, parametros):
    """Construir o modelo usando nomes públicos dos parâmetros do catálogo."""
    return obter_distribuicao(familia)(**parametros)


def calibrar_aderencia(
    observacoes,
    familia,
    parametros,
    metodo,
    semente,
    orcamento,
    limites,
    replicas,
    config_poisson=None,
    *,
    parametros_livres=None,
    acelerador="auto",
):
    """Bootstrap paramétrico composto: simular, reestimar e medir em cada réplica."""
    from distribution_lab.provedor_scipy import ajustar_familia, preparar_limites

    eh_poisson_binomial = familia.identificador == "poisson_binom"
    configuracao_poisson = config_poisson or {}
    probabilidades_conhecidas = configuracao_poisson.get("probabilidades")
    numero_ensaios = (
        configuracao_poisson.get("numero_ensaios") or len(parametros["p"])
        if eh_poisson_binomial
        else None
    )
    reestimar_poisson = eh_poisson_binomial and probabilidades_conhecidas is None
    if parametros_livres is None:
        if eh_poisson_binomial:
            parametros_livres = numero_ensaios if reestimar_poisson else 0
        else:
            distribuicao = obter_distribuicao(familia.identificador)
            limites_efetivos = preparar_limites(distribuicao, observacoes, limites)
            parametros_livres = sum(
                inferior != superior for inferior, superior in limites_efetivos.values()
            )
    resultado = medir_aderencia(
        observacoes,
        familia.identificador,
        parametros,
        familia.tipo,
        parametros_livres,
        acelerador=acelerador,
    )
    gerador = numpy.random.default_rng(semente)
    modelo = congelar_distribuicao(familia.identificador, parametros)
    simulacoes: dict[str, list[float]] = {
        nome: [] for nome in ("ks", "ad", "cvm") if resultado[nome]["estatistica"] is not None
    }
    falhas: list[dict[str, Any]] = []
    validas = 0
    for numero_replica in range(replicas):
        amostra = modelo.rvs(size=len(observacoes), random_state=gerador)
        try:
            if eh_poisson_binomial:
                # Importação local evita o ciclo com o adaptador que usa medir_aderencia.
                from distribution_lab.poisson_binomial import ajustar_poisson_binomial

                ajuste = ajustar_poisson_binomial(
                    amostra,
                    metodo,
                    semente + numero_replica + 1,
                    orcamento,
                    numero_ensaios=numero_ensaios,
                    probabilidades=probabilidades_conhecidas,
                    acelerador=acelerador,
                )
            else:
                ajuste = ajustar_familia(
                    familia,
                    amostra,
                    metodo,
                    semente + numero_replica + 1,
                    orcamento,
                    limites,
                    acelerador=acelerador,
                )
            if ajuste["estado"] != "ajustada" or not ajuste["elegivel"]:
                raise ValueError("Reestimação sem convergência ou com restrição ativa.")
            estatisticas = ajuste["diagnosticos"]
            if any(estatisticas[nome]["estatistica"] is None for nome in simulacoes):
                raise ValueError("Estatística indefinida na réplica.")
        except (ValueError, RuntimeError, FloatingPointError, OverflowError) as condicao:
            if len(falhas) < 10:
                falhas.append({"replica": numero_replica + 1, "motivo": str(condicao)})
            continue
        validas += 1
        for nome, valores in simulacoes.items():
            valores.append(estatisticas[nome]["estatistica"])
    esquema = (
        "parametrico_parametros_conhecidos"
        if eh_poisson_binomial and not reestimar_poisson
        else "parametrico_com_reestimacao"
    )
    resultado["bootstrap"] = {
        "esquema": esquema,
        "replicas_solicitadas": replicas,
        "replicas_validas": validas,
        "falhas": replicas - validas,
        "exemplos_falhas": falhas,
        "semente": semente,
        "metodo_reestimacao": None if esquema == "parametrico_parametros_conhecidos" else metodo,
        "orcamento_por_replica": orcamento,
        "limites_explicitos": limites,
        "limites_automaticos": "Probabilidades em [0, 1], com número de ensaios preservado."
        if eh_poisson_binomial
        else "Recalculados pela mesma regra usada na amostra original.",
        "hipotese": "Observações iid do modelo ajustado; arredondamento e desenho amostral "
        "complexo não são reproduzidos. Calibração aproximada sob regularidade.",
    }
    if eh_poisson_binomial:
        resultado["bootstrap"].update(
            numero_ensaios=numero_ensaios,
            probabilidades_reestimadas=reestimar_poisson,
        )
    for nome, valores in simulacoes.items():
        if (
            replicas > 0
            and validas == replicas
            and not (familia.tipo == "continuo" and resultado["empates"])
        ):
            extremas = sum(valor >= resultado[nome]["estatistica"] for valor in valores)
            valor_p = (1 + extremas) / (replicas + 1)
            resultado[nome].update(
                valor_p=valor_p,
                motivo="Bootstrap paramétrico com probabilidades conhecidas, sem reestimação."
                if esquema == "parametrico_parametros_conhecidos"
                else "Bootstrap paramétrico com reestimação em cada réplica.",
                erro_monte_carlo_aproximado=math.sqrt(valor_p * (1 - valor_p) / (replicas + 1)),
                resolucao_minima=1 / (replicas + 1),
            )
        else:
            resultado[nome]["motivo"] = (
                "Calibração não publicada: réplicas incompletas ou empates contínuos sem "
                "mecanismo de arredondamento. Réplicas com falha não são descartadas em silêncio."
            )
    return resultado


def medida_finita(valor):
    valor = float(valor)
    return {
        "estatistica": valor if math.isfinite(valor) else None,
        "valor_p": None,
        "motivo": "Sem calibração: parâmetros estimados nos dados."
        if math.isfinite(valor)
        else "A estatística não é finita; confira suporte e caudas.",
    }


def analisar_kolmogorov_smirnov(
    observacoes, familia, parametros: dict[str, Any] | None = None, tipo: str = "continuo"
) -> dict[str, Any]:
    """Calcular estatística de Kolmogorov-Smirnov, ponto crítico e desvio no CDF.

    Segue estritamente a Especificação 007 (specs/007-analise-grafica-kolmogorov-smirnov).
    """
    amostra = numpy.sort(numpy.asarray(observacoes, dtype=float))
    tamanho = len(amostra)
    if tamanho == 0:
        raise ValueError("Amostra vazia não permite calcular estatística KS.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if parametros is not None:
            modelo = congelar_distribuicao(familia, parametros)
        elif hasattr(familia, "cdf"):
            modelo = familia
        else:
            modelo = congelar_distribuicao(familia, {})

        valores, contagens = numpy.unique(amostra, return_counts=True)
        teorica_direita = numpy.asarray(modelo.cdf(valores), dtype=float)
        teorica_esquerda = (
            numpy.asarray(modelo.cdf(valores - 1), dtype=float)
            if tipo == "discreto"
            else teorica_direita
        )
        return _resumir_kolmogorov_smirnov(
            valores, contagens, teorica_direita, teorica_esquerda, tamanho
        )


def _resumir_kolmogorov_smirnov(
    valores, contagens, acumuladas_direita, acumuladas_esquerda, tamanho
):
    """Reutilizar CDFs e preservar o desempate por menor valor e lado superior."""
    empirica_direita = numpy.cumsum(contagens) / tamanho
    empirica_esquerda = empirica_direita - contagens / tamanho
    teorica_direita = numpy.clip(acumuladas_direita, 0.0, 1.0)
    teorica_esquerda = numpy.clip(acumuladas_esquerda, 0.0, 1.0)
    diferencas = numpy.column_stack(
        (
            numpy.abs(empirica_direita - teorica_direita),
            numpy.abs(empirica_esquerda - teorica_esquerda),
        )
    )
    indice_valor, indice_lado = divmod(int(numpy.argmax(diferencas)), 2)
    empirica = empirica_direita if indice_lado == 0 else empirica_esquerda
    teorica = teorica_direita if indice_lado == 0 else teorica_esquerda
    desvio = float(empirica[indice_valor] - teorica[indice_valor])
    return {
        "d_ks": float(diferencas[indice_valor, indice_lado]),
        "ponto_critico_x": float(valores[indice_valor]),
        "empirica_critica": float(empirica[indice_valor]),
        "teorica_critica": float(teorica[indice_valor]),
        "desvio_com_sinal": desvio,
        "lado_degrau": "superior" if indice_lado == 0 else "inferior",
        "direcao": "empirica_acima" if desvio >= 0.0 else "teorica_acima",
    }


def medir_aderencia(
    observacoes, familia, parametros, tipo, parametros_livres=0, progresso=None, acelerador="auto"
):
    """Medir discrepância sem usar a distribuição nula de parâmetros conhecidos."""
    amostra = numpy.sort(numpy.asarray(observacoes, dtype=float))
    tamanho = len(amostra)
    if tamanho == 0:
        raise ValueError("Amostra vazia não permite calcular estatísticas de aderência.")
    if acelerador not in {"auto", "cpu", "gpu"}:
        raise ValueError("O acelerador deve ser auto, cpu ou gpu.")

    def informar(etapa):
        if progresso:
            progresso({"etapa": etapa, "observacoes": tamanho})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelo = congelar_distribuicao(familia, parametros)
        valores, indices_valores, contagens = numpy.unique(
            amostra, return_inverse=True, return_counts=True
        )
        informar("diagnosticos_cdf")
        acumuladas_unicas = numpy.asarray(modelo.cdf(valores), dtype=float)
        acumuladas_esquerda = (
            numpy.asarray(modelo.cdf(valores - 1), dtype=float)
            if tipo == "discreto"
            else acumuladas_unicas
        )
        analise_ks = _resumir_kolmogorov_smirnov(
            valores, contagens, acumuladas_unicas, acumuladas_esquerda, tamanho
        )
        distancia = analise_ks["d_ks"]
        resultado = {
            "ks": medida_finita(distancia),
            "analise_ks": analise_ks,
            "empates": int(tamanho - len(valores)),
            "aviso": "Estatísticas descritivas; valores-p exigem calibração com reestimação. "
            "Amostras devem ter observações independentes e mecanismo de coleta documentado.",
        }
        execucao = {
            "backend": "cpu",
            "solicitado": acelerador,
            "observacoes": tamanho,
            "valores_unicos": len(valores),
            "sem_amostragem": True,
            "avaliacao_distribuicao": "cpu",
            "motivo": "CvM e AD contínuos não se aplicam a esta amostra discreta.",
        }
        if tipo == "continuo":
            informar("diagnosticos_caudas")
            acumuladas = acumuladas_unicas[indices_valores]
            log_acumuladas = numpy.asarray(modelo.logcdf(valores), dtype=float)[indices_valores]
            log_sobrevivencias = numpy.asarray(modelo.logsf(valores), dtype=float)[indices_valores]
            execucao.update(selecionar_backend(tamanho, acelerador))
            distancias_gpu = None
            if execucao["backend"] == "gpu":
                try:
                    distancias_gpu = calcular_distancias_gpu(
                        numpy.clip(acumuladas, 0.0, 1.0), log_acumuladas, log_sobrevivencias
                    )
                except Exception as condicao:
                    execucao.update(
                        backend="cpu",
                        fallback=True,
                        motivo="A redução na GPU falhou; estatísticas calculadas pela CPU.",
                        detalhes_tecnicos=f"{type(condicao).__name__}: {condicao}",
                    )
            if distancias_gpu is not None:
                cvm_val = distancias_gpu["cvm"]
                ad_val = distancias_gpu["ad"]
            else:
                posicoes = numpy.arange(1, tamanho + 1)
                cvm_val = (
                    1 / (12 * tamanho)
                    + float(
                        numpy.sum(
                            (numpy.clip(acumuladas, 0.0, 1.0) - (posicoes - 0.5) / tamanho) ** 2
                        )
                    )
                    if numpy.all(numpy.isfinite(acumuladas))
                    else float("nan")
                )
                ad_val = (
                    -tamanho
                    - numpy.sum((2 * posicoes - 1) * (log_acumuladas + log_sobrevivencias[::-1]))
                    / tamanho
                )
            resultado["cvm"] = medida_finita(cvm_val)
            resultado["ad"] = medida_finita(ad_val)
            if resultado["empates"]:
                resultado["aviso"] += " Há empates: arredondamento ou discretização não modelados."
        else:
            for nome in ("ad", "cvm"):
                resultado[nome] = {
                    "estatistica": None,
                    "valor_p": None,
                    "motivo": "Fórmula contínua inaplicável a dados discretos; "
                    "adaptação não validada.",
                }
        resultado["execucao"] = execucao
        quantidade_classes = min(10, tamanho // 5)
        if quantidade_classes >= 2:
            informar("diagnosticos_quantis")
            cortes = modelo.ppf(numpy.arange(1, quantidade_classes) / quantidade_classes)
            cortes = numpy.unique(cortes[numpy.isfinite(cortes)])
            if tipo == "discreto":
                cortes = cortes + 0.5
            bordas = numpy.concatenate(([-numpy.inf], cortes, [numpy.inf]))
            observadas = numpy.histogram(amostra, bins=bordas)[0]
            esperadas = tamanho * numpy.diff(modelo.cdf(bordas))
            positivas = esperadas > 0
            if numpy.all(positivas | (observadas == 0)) and numpy.any(positivas):
                estatistica = numpy.sum(
                    (observadas[positivas] - esperadas[positivas]) ** 2 / esperadas[positivas]
                )
                resultado["qui_quadrado"] = {
                    **medida_finita(estatistica),
                    "observadas": observadas.tolist(),
                    "esperadas": esperadas.tolist(),
                    "graus_liberdade_nominais": int(numpy.count_nonzero(positivas))
                    - 1
                    - parametros_livres,
                    "minimo_esperado": float(numpy.min(esperadas[positivas])),
                    "motivo": "Classes escolhidas pelo modelo ajustado; estatística descritiva, "
                    "sem valor-p assintótico automático.",
                }
        if "qui_quadrado" not in resultado:
            resultado["qui_quadrado"] = {
                "estatistica": None,
                "valor_p": None,
                "motivo": "Amostra ou probabilidades insuficientes para classes válidas.",
            }
    return resultado
