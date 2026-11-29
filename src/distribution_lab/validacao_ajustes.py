"""Separar domínio, suporte estimado e alertas numéricos sem certificar regularidade."""

import math

import numpy as np
from scipy import stats

from distribution_lab.weibull_truncada import FAMILIAS_WEIBULL_TRUNCADAS


def descrever_suporte(distribuicao, parametros, limites):
    nomes_forma = [nome for nome in parametros if nome not in {"loc", "scale"}]
    formas = [parametros[nome] for nome in nomes_forma]
    argumentos = {"loc": parametros["loc"]}
    if "scale" in parametros:
        argumentos["scale"] = parametros["scale"]
    extremos = distribuicao.support(*formas, **argumentos)
    livres = {nome for nome, intervalo in limites.items() if intervalo[0] != intervalo[1]}
    truncada = distribuicao.name in FAMILIAS_WEIBULL_TRUNCADAS
    padrao_constante = (
        isinstance(distribuicao, stats.rv_continuous)
        and type(distribuicao)._get_support is stats.rv_continuous._get_support
    )
    descricao = {}
    for indice, extremo in enumerate(("inferior", "superior")):
        valor = float(extremos[indice])
        relacionados = []
        if not math.isfinite(valor):
            natureza = "ilimitado"
        elif truncada:
            if extremo == "superior":
                relacionados = ["trunc_dir"] if "trunc_dir" in livres else []
            elif distribuicao.direcao == "direita":
                relacionados = ["loc"] if "loc" in livres else []
            else:
                relacionados = [nome for nome in ("loc", "trunc_esq") if nome in livres]
            natureza = "estimado" if relacionados else "fixo"
        else:
            if "loc" in livres:
                relacionados.append("loc")
            padronizado = (valor - parametros["loc"]) / parametros.get("scale", 1.0)
            if "scale" in livres and padronizado != 0:
                relacionados.append("scale")
            if relacionados:
                natureza = "estimado"
            elif padrao_constante or not (livres & set(nomes_forma)):
                natureza = "fixo"
            else:
                # Uma forma pode alterar o suporte fora da vizinhança ajustada.
                # Ausência de variação local não prova suporte fixo global.
                natureza = "indeterminado"
        descricao[extremo] = {
            "valor": valor if math.isfinite(valor) else None,
            "natureza": natureza,
            "parametros_relacionados": relacionados,
        }
    return descricao


def avaliar_restricoes(distribuicao, amostra, parametros, limites, tipo, log_probabilidades):
    criterios = []
    suporte = descrever_suporte(distribuicao, parametros, limites)
    for nome, valor in parametros.items():
        inferior, superior = limites[nome]
        if inferior == superior:
            continue
        distancia = min(abs(valor - inferior), abs(superior - valor))
        tolerancia = 1e-4 * (superior - inferior)
        if distancia <= tolerancia:
            criterios.append(
                {
                    "codigo": "fronteira_busca",
                    "severidade": "aviso",
                    "bloqueante": False,
                    "regra": "Proximidade relativa ao limite da busca é triagem numérica; "
                    "investigar sensibilidade a outros limites, sem excluir automaticamente.",
                    "evidencia": "Parâmetro próximo de um limite da busca configurada.",
                    "atendido": False,
                    "parametro": nome,
                    "valor": valor,
                    "limites": [inferior, superior],
                    "distancia": distancia,
                    "tolerancia": tolerancia,
                }
            )
    tolerancia_suporte = 1e-4 * max(float(np.ptp(amostra)), 1.0)
    if tipo == "continuo":
        for extremo, observado in (
            ("inferior", float(np.min(amostra))),
            ("superior", float(np.max(amostra))),
        ):
            descricao = suporte[extremo]
            fronteira = descricao["valor"]
            if descricao["natureza"] in {"fixo", "ilimitado"}:
                continue
            if fronteira is not None and abs(observado - fronteira) <= tolerancia_suporte:
                criterios.append(
                    {
                        "codigo": "contato_suporte",
                        "severidade": "aviso",
                        "bloqueante": False,
                        "regra": "Proximidade a extremo estimado ou de dependência indeterminada "
                        "exige análise da parametrização; não comprova irregularidade nem exclui.",
                        "evidencia": "Conferir regularidade do critério de informação "
                        "nesta família.",
                        "atendido": False,
                        "natureza": descricao["natureza"],
                        "extremo": extremo,
                        "observado": observado,
                        "fronteira": fronteira,
                        "distancia": abs(observado - fronteira),
                        "tolerancia": tolerancia_suporte,
                    }
                )
        formas = [valor for nome, valor in parametros.items() if nome not in {"loc", "scale"}]
        argumentos = {"loc": parametros["loc"], "scale": parametros["scale"]}
        deslocamento = 1e-7 * max(float(np.ptp(amostra)), 1.0)
        vizinhas = np.maximum(
            distribuicao.logpdf(amostra - deslocamento, *formas, **argumentos),
            distribuicao.logpdf(amostra + deslocamento, *formas, **argumentos),
        )
        finitas = np.isfinite(vizinhas)
        diferencas = log_probabilidades[finitas] - vizinhas[finitas]
        if np.any(diferencas > math.log(100)):
            criterios.append(
                {
                    "codigo": "pico_singular",
                    "severidade": "erro",
                    "bloqueante": True,
                    "regra": "Suspender recomendação quando a densidade na observação supera "
                    "100 vezes a maior densidade nos vizinhos. É precaução operacional heurística, "
                    "não prova de singularidade matemática.",
                    "evidencia": "Variação local extrema da densidade requer investigação.",
                    "atendido": False,
                    "diferenca_log_maxima": float(np.max(diferencas)),
                    "limiar_log": math.log(100),
                    "deslocamento": deslocamento,
                    "observacoes_afetadas": int(np.sum(diferencas > math.log(100))),
                }
            )
    if distribuicao.name == "crystalball":
        transicao = parametros["loc"] - parametros["beta"] * parametros["scale"]
        minimo, maximo = float(np.min(amostra)), float(np.max(amostra))
        if transicao < minimo or transicao > maximo:
            criterios.append(
                {
                    "codigo": "cauda_fora_amostra",
                    "severidade": "aviso",
                    "bloqueante": False,
                    "regra": "Transição fora da faixa observada limita a informação sobre a cauda; "
                    "não demonstra equivalência exata com a Normal nem não identificação.",
                    "evidencia": "A transição entre núcleo e cauda está fora da amostra.",
                    "atendido": False,
                    "transicao": transicao,
                    "minimo": minimo,
                    "maximo": maximo,
                }
            )
    return criterios, suporte
