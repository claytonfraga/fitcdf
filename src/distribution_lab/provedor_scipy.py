"""Adaptação de parâmetros, objetivos e resultados do provedor científico."""

import math
import time
import warnings

import numpy as np
from scipy import optimize, stats

from distribution_lab.catalogo import obter_distribuicao
from distribution_lab.classificacao import calcular_criterios
from distribution_lab.diagnosticos import medir_aderencia
from distribution_lab.validacao_ajustes import avaliar_restricoes
from distribution_lab.weibull_truncada import FAMILIAS_WEIBULL_TRUNCADAS

__all__ = ["ajustar_familia", "preparar_limites"]


def media_log_espacamentos(acumuladas, contagens):
    """Calcular a média logarítmica negativa com as duas bordas e empates agrupados."""
    espacamentos = np.diff(np.concatenate(([0.0], acumuladas, [1.0])))
    if not np.all(np.isfinite(espacamentos) & (espacamentos > 0)):
        return float("inf")
    multiplicidades = np.append(contagens, 1)
    log_espacamentos = np.log(espacamentos) - np.log(multiplicidades)
    return -float(np.average(log_espacamentos, weights=multiplicidades))


def preparar_limites(distribuicao, observacoes, limites_fornecidos):
    amplitude = max(float(np.ptp(observacoes)), float(np.std(observacoes)), 1.0)
    minimo = float(np.min(observacoes))
    maximo = float(np.max(observacoes))
    maior_modulo = max(abs(minimo), abs(maximo), 1.0)
    limites = {}
    informacoes = distribuicao._param_info()
    nomes_validos = {parametro.name for parametro in informacoes}
    if set(limites_fornecidos) - nomes_validos:
        raise ValueError("O arquivo de limites contém parâmetro desconhecido nesta família.")
    nome_dist = getattr(distribuicao, "name", "")
    eh_weibull_truncada = nome_dist in FAMILIAS_WEIBULL_TRUNCADAS
    if eh_weibull_truncada and not getattr(distribuicao, "tres_parametros", True) and minimo <= 0.0:
        raise ValueError(
            "A Weibull de 2 parâmetros truncada exige observações estritamente positivas (loc=0)."
        )
    for parametro in informacoes:
        inferior, superior = parametro.domain
        if parametro.name == "loc":
            if eh_weibull_truncada and getattr(distribuicao, "tres_parametros", False):
                intervalo = (minimo - 2.0 * amplitude, minimo - 1e-5 * amplitude)
            else:
                intervalo = (
                    (0.0, 0.0)
                    if (
                        isinstance(distribuicao, stats.rv_discrete)
                        or (math.isfinite(distribuicao.a) and distribuicao.a >= 0)
                    )
                    else (minimo - 2 * amplitude, maximo + 2 * amplitude)
                )
        elif parametro.name == "scale":
            intervalo = (amplitude * 1e-6, amplitude * 100)
        elif parametro.name == "trunc_esq":
            if getattr(distribuicao, "tres_parametros", False):
                intervalo = (minimo - 2.0 * amplitude, minimo)
            else:
                intervalo = (0.0, minimo)
        elif parametro.name == "trunc_dir":
            intervalo = (maximo, maximo + 5.0 * amplitude)
        elif eh_weibull_truncada and parametro.name == "c":
            intervalo = (0.05, 50.0)
        else:
            limite_generico = max(100.0, 2 * maior_modulo) if parametro.integrality else 100.0
            intervalo = (max(inferior, -limite_generico), min(superior, limite_generico))
        if parametro.name in limites_fornecidos:
            intervalo = tuple(limites_fornecidos[parametro.name])
        intervalo = (max(inferior, intervalo[0]), min(superior, intervalo[1]))
        if parametro.integrality:
            intervalo = (math.ceil(intervalo[0]), math.floor(intervalo[1]))
        if intervalo[0] > intervalo[1] or not all(math.isfinite(valor) for valor in intervalo):
            raise ValueError("Limites incompatíveis com o domínio do parâmetro.")
        limites[parametro.name] = tuple(float(valor) for valor in intervalo)
    return limites


def ajustar_familia(
    familia,
    observacoes,
    metodo,
    semente,
    orcamento,
    limites_fornecidos,
    progresso=None,
    acelerador="auto",
):
    distribuicao = obter_distribuicao(familia.identificador)
    amostra = np.asarray(observacoes, dtype=float)
    limites = preparar_limites(distribuicao, amostra, limites_fornecidos)
    nomes_parametros = tuple(limites)
    valores_unicos, contagens_unicas = np.unique(amostra, return_counts=True)

    def informar_subetapa(etapa, **dados):
        if progresso:
            progresso(
                {
                    "etapa": etapa,
                    "familia": familia.identificador,
                    "nome": familia.nome,
                    "metodo": metodo,
                    **dados,
                }
            )

    informar_subetapa(
        "preparacao_limites", limites=dict(limites), parametros_previstos=list(nomes_parametros)
    )
    parametros_livres = sum(inferior != superior for inferior, superior in limites.values())
    gerador = np.random.default_rng(semente)
    tamanho_populacao = max(1, min(8, orcamento // (2 * max(1, parametros_livres))))
    iteracoes = max(1, orcamento // max(5, tamanho_populacao * parametros_livres) - 1)
    ultimo_resultado = None
    eh_weibull_truncada = familia.identificador in FAMILIAS_WEIBULL_TRUNCADAS
    espacamentos_continuos = metodo == "espacamentos" and familia.tipo == "continuo"

    avaliacoes_contadas = 0
    ultima_notificacao = time.monotonic()

    def otimizar(objetivo, bounds, *, integrality=None, x0=None):
        nonlocal ultimo_resultado

        def objetivo_contado(candidatos):
            nonlocal avaliacoes_contadas, ultima_notificacao
            avaliacoes_contadas += 1
            if not eh_weibull_truncada and (metodo == "verossimilhanca" or espacamentos_continuos):
                parametros_candidatos = dict(zip(nomes_parametros, candidatos, strict=True))
                formas_candidatas = [
                    parametros_candidatos[nome]
                    for nome in nomes_parametros
                    if nome not in {"loc", "scale"}
                ]
                argumentos_candidatos = {"loc": parametros_candidatos["loc"]}
                if familia.tipo == "continuo":
                    argumentos_candidatos["scale"] = parametros_candidatos["scale"]
                if espacamentos_continuos:
                    acumuladas = distribuicao.cdf(
                        valores_unicos, *formas_candidatas, **argumentos_candidatos
                    )
                    valor = media_log_espacamentos(acumuladas, contagens_unicas)
                else:
                    funcao = (
                        distribuicao.logpdf if familia.tipo == "continuo" else distribuicao.logpmf
                    )
                    logs = funcao(valores_unicos, *formas_candidatas, **argumentos_candidatos)
                    finitos = np.isfinite(logs)
                    # Penalização de busca para pontos sem log finito.
                    valor = -float(np.dot(contagens_unicas[finitos], logs[finitos]))
                    valor += (
                        float(np.sum(contagens_unicas[~finitos]))
                        * np.log(np.finfo(float).max)
                        * 100
                    )
            else:
                valor = objetivo(candidatos)
            if progresso and time.monotonic() - ultima_notificacao >= 1:
                informar_subetapa(
                    "estimacao", avaliacoes=avaliacoes_contadas, orcamento_solicitado=orcamento
                )
                ultima_notificacao = time.monotonic()
            return valor

        ultimo_resultado = optimize.differential_evolution(
            objetivo_contado,
            bounds=bounds,
            integrality=integrality,
            rng=gerador,
            maxiter=iteracoes,
            popsize=tamanho_populacao,
            polish=eh_weibull_truncada,
            tol=1e-5,
        )
        return ultimo_resultado

    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        informar_subetapa("estimacao" if parametros_livres else "parametros_fixados")
        if parametros_livres == 0:
            parametros_estimados = {nome: intervalo[0] for nome, intervalo in limites.items()}
            convergiu = True
            objetivo = None
            mensagem = "Parâmetros fornecidos: avaliação sem estimação."
        elif metodo in {"verossimilhanca", "espacamentos"} and not eh_weibull_truncada:
            if (
                familia.identificador == "norm"
                and metodo == "verossimilhanca"
                and not limites_fornecidos
            ):
                parametros_estimados = {
                    "loc": float(np.mean(amostra)),
                    "scale": float(np.std(amostra)),
                }
                convergiu = True
                objetivo = None
                mensagem = "Solução analítica."
            else:
                resultado = stats.fit(
                    distribuicao,
                    amostra,
                    bounds=limites,
                    method="mle" if metodo == "verossimilhanca" else "mse",
                    optimizer=otimizar,
                )
                parametros_estimados = dict(resultado.params._asdict())
                convergiu = bool(resultado.success)
                objetivo = float(ultimo_resultado.fun) if ultimo_resultado is not None else None
                mensagem = (
                    "Convergência numérica atingida."
                    if convergiu
                    else "O otimizador não confirmou convergência no orçamento informado."
                )
        else:
            ordenadas = np.sort(amostra)
            probabilidades = np.linspace(0.1, 0.9, max(3, parametros_livres + 1))
            quantis_amostrais = np.quantile(amostra, probabilidades)
            escala_amostra = max(float(np.std(amostra)), 1.0)
            momentos_amostrais = [
                float(np.mean((amostra / escala_amostra) ** ordem))
                for ordem in range(1, parametros_livres + 1)
            ]
            reparametrizar_3p_esq = (
                familia.identificador == "weibull_3p_trunc_esq"
                and "trunc_esq" not in limites_fornecidos
            )
            limites_busca = dict(limites)
            if reparametrizar_3p_esq:
                # trunc_esq = loc + u·(min(x) − loc), u ∈ [0, 1], garante loc ≤ t_L ≤ min(x).
                limites_busca["trunc_esq"] = (0.0, 1.0)
            # Parâmetros fixos (limite inferior = superior) ficam fora do vetor otimizado.
            nomes_livres = [
                nome
                for nome in nomes_parametros
                if limites_busca[nome][0] != limites_busca[nome][1]
            ]
            bounds_otimizador = [limites_busca[nome] for nome in nomes_livres]

            def decodificar_parametros(valores_livres):
                completos = {nome: float(limites_busca[nome][0]) for nome in nomes_parametros}
                completos.update(
                    {nome: float(v) for nome, v in zip(nomes_livres, valores_livres, strict=True)}
                )
                if reparametrizar_3p_esq:
                    completos["trunc_esq"] = completos["loc"] + completos["trunc_esq"] * (
                        float(ordenadas[0]) - completos["loc"]
                    )
                vals = [completos[nome] for nome in nomes_parametros]
                return vals[:-2], vals[-2], vals[-1]

            def avaliar_objetivo(valores_parametros):
                formas_cand, localizacao, escala = decodificar_parametros(valores_parametros)
                if escala <= 0:
                    return float("inf")
                if metodo in {"momentos", "quantis", "distancia"}:
                    inferior, superior = distribuicao.support(
                        *formas_cand, loc=localizacao, scale=escala
                    )
                    if not (inferior <= ordenadas[0] and ordenadas[-1] <= superior):
                        return float("inf")
                if metodo == "verossimilhanca":
                    logs = distribuicao.logpdf(
                        valores_unicos, *formas_cand, loc=localizacao, scale=escala
                    )
                    if not np.all(np.isfinite(logs)):
                        return float("inf")
                    resultado_objetivo = -float(np.dot(contagens_unicas, logs))
                elif metodo == "espacamentos":
                    cdfs = distribuicao.cdf(
                        valores_unicos, *formas_cand, loc=localizacao, scale=escala
                    )
                    resultado_objetivo = media_log_espacamentos(cdfs, contagens_unicas)
                elif metodo == "quantis":
                    quantis_teoricos = distribuicao.ppf(
                        probabilidades, *formas_cand, loc=localizacao, scale=escala
                    )
                    resultado_objetivo = np.mean(
                        ((quantis_teoricos - quantis_amostrais) / escala_amostra) ** 2
                    )
                elif metodo == "momentos":
                    momentos_teoricos = [
                        distribuicao.moment(ordem, *formas_cand, loc=localizacao, scale=escala)
                        / escala_amostra**ordem
                        for ordem in range(1, parametros_livres + 1)
                    ]
                    resultado_objetivo = np.sum(
                        (np.asarray(momentos_teoricos) - momentos_amostrais) ** 2
                    )
                else:
                    acumuladas = distribuicao.cdf(
                        ordenadas, *formas_cand, loc=localizacao, scale=escala
                    )
                    resultado_objetivo = 1 / (12 * len(amostra)) + np.sum(
                        (acumuladas - (np.arange(1, len(amostra) + 1) - 0.5) / len(amostra)) ** 2
                    )
                return (
                    float(resultado_objetivo) if np.isfinite(resultado_objetivo) else float("inf")
                )

            resultado = otimizar(avaliar_objetivo, bounds_otimizador)
            formas_fin, loc_fin, esc_fin = decodificar_parametros(resultado.x)
            valores_finais = [*formas_fin, loc_fin, esc_fin]
            parametros_estimados = dict(zip(nomes_parametros, valores_finais, strict=False))
            convergiu = bool(resultado.success)
            objetivo = float(resultado.fun)
            mensagem = (
                "Convergência numérica atingida."
                if convergiu
                else "O otimizador não confirmou convergência no orçamento informado."
            )

        parametros_estimados = {nome: float(valor) for nome, valor in parametros_estimados.items()}
        informar_subetapa("parametros_obtidos", parametros=dict(parametros_estimados))
        formas = [
            parametros_estimados[nome] for nome in nomes_parametros if nome not in {"loc", "scale"}
        ]
        argumentos = {"loc": parametros_estimados["loc"]}
        if familia.tipo == "continuo":
            argumentos["scale"] = parametros_estimados["scale"]
        log_probabilidades = (
            distribuicao.logpdf if familia.tipo == "continuo" else distribuicao.logpmf
        )(amostra, *formas, **argumentos)
        log_verossimilhanca = float(np.sum(log_probabilidades))
        if not math.isfinite(log_verossimilhanca):
            raise ValueError("O ajuste não atribui probabilidade finita a toda a amostra.")
        if espacamentos_continuos and parametros_livres == 0:
            objetivo = media_log_espacamentos(
                distribuicao.cdf(valores_unicos, *formas, **argumentos), contagens_unicas
            )
        acumuladas = distribuicao.cdf(np.sort(amostra), *formas, **argumentos)
        distancia = float(
            1 / (12 * len(amostra))
            + np.sum((acumuladas - (np.arange(1, len(amostra) + 1) - 0.5) / len(amostra)) ** 2)
        )
    parametros_estimados = {nome: float(valor) for nome, valor in parametros_estimados.items()}
    avisos_texto = list(dict.fromkeys(str(aviso.message) for aviso in avisos))[:5]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        criterios_decisao, suporte = avaliar_restricoes(
            distribuicao, amostra, parametros_estimados, limites, familia.tipo, log_probabilidades
        )
    avisos_texto = ["O provedor emitiu avisos numéricos."] if avisos_texto else []
    avisos_texto.extend(item["evidencia"] for item in criterios_decisao)
    if not convergiu:
        criterios_decisao.append(
            {
                "codigo": "convergencia_nao_confirmada",
                "severidade": "erro",
                "bloqueante": True,
                "regra": "O otimizador deve confirmar convergência; objetivo finito não basta.",
                "evidencia": "O otimizador não confirmou término bem-sucedido.",
                "atendido": False,
                "avaliacoes": int(ultimo_resultado.nfev) if ultimo_resultado is not None else 0,
                "orcamento_solicitado": orcamento,
                "mensagem_otimizador": str(ultimo_resultado.message)
                if ultimo_resultado is not None
                else "",
            }
        )
    informar_subetapa("diagnosticos", parametros=dict(parametros_estimados))
    return {
        "estado": "ajustada" if convergiu else "falhou",
        "motivo": mensagem,
        "parametros": parametros_estimados,
        "parametros_livres": parametros_livres,
        "limites": limites,
        "log_verossimilhanca": log_verossimilhanca,
        "objetivo": objetivo if objetivo is not None and math.isfinite(objetivo) else None,
        "distancia": distancia if familia.tipo == "continuo" and math.isfinite(distancia) else None,
        "avaliacoes": int(ultimo_resultado.nfev) if ultimo_resultado is not None else 0,
        "avisos": avisos_texto,
        "criterios_decisao": criterios_decisao,
        "otimizacao": {
            "solucao_analitica": ultimo_resultado is None,
            "sucesso_otimizador": bool(ultimo_resultado.success)
            if ultimo_resultado is not None
            else None,
            "orcamento_solicitado": orcamento,
            "observacoes": len(amostra),
            "valores_unicos": len(valores_unicos),
        },
        "elegivel": convergiu and not any(item["bloqueante"] for item in criterios_decisao),
        "suporte": suporte,
        "regularidade": {
            "estado": "nao_certificada",
            "motivos": [
                "A verificação numérica não certifica regularidade do AIC ou adequação absoluta."
            ],
        },
        "diagnosticos": medir_aderencia(
            amostra,
            familia.identificador,
            parametros_estimados,
            familia.tipo,
            parametros_livres,
            progresso=lambda evento: informar_subetapa(**evento),
            acelerador=acelerador,
        ),
        **calcular_criterios(log_verossimilhanca, parametros_livres, len(amostra)),
    }
