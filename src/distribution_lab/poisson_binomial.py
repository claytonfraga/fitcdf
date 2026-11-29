"""Poisson-binomial com ensaios conhecidos e probabilidades vetoriais explícitas.

A lei descreve a soma de Bernoulli independentes com probabilidades distintas.
O número de ensaios não é inferido do maior total observado. O limite de 64
ensaios é uma restrição computacional da estimação vetorial deste adaptador,
não uma propriedade matemática da distribuição.
"""

import math
import warnings

import numpy as np
from scipy import optimize, stats

from distribution_lab.classificacao import calcular_criterios
from distribution_lab.diagnosticos import medir_aderencia

__all__ = ["ajustar_poisson_binomial"]

MAXIMO_ENSAIOS_ESTIMADOS = 64
MAXIMO_PROBABILIDADES_FORNECIDAS = 10000


def recusar_ajuste(estado, motivo, codigo):
    return {
        "estado": estado,
        "motivo": motivo,
        "elegivel": False,
        "avisos": [],
        "criterios_decisao": [
            {
                "codigo": codigo,
                "regra": motivo,
                "evidencia": motivo,
                "atendido": False,
                "bloqueante": True,
                "severidade": "erro",
            }
        ],
    }


def ajustar_poisson_binomial(
    observacoes,
    metodo,
    semente,
    orcamento,
    numero_ensaios=None,
    probabilidades=None,
    progresso=None,
    *,
    acelerador="auto",
):
    """Avaliar probabilidades conhecidas ou estimar um vetor de dimensão informada."""
    try:
        amostra = np.asarray(observacoes, dtype=float)
    except (ValueError, TypeError):
        return recusar_ajuste(
            "incompativel",
            "A Poisson-binomial exige contagens numéricas inteiras.",
            "dados_poisson_binomial",
        )
    if (
        amostra.ndim != 1
        or amostra.size == 0
        or not np.all(np.isfinite(amostra))
        or np.any(amostra < 0)
        or np.any(amostra != np.floor(amostra))
    ):
        return recusar_ajuste(
            "incompativel",
            "A Poisson-binomial exige uma amostra não vazia de "
            "contagens inteiras, finitas e não negativas; nada é arredondado.",
            "dados_poisson_binomial",
        )
    if metodo != "verossimilhanca":
        return recusar_ajuste(
            "metodo_indisponivel",
            "Este adaptador Poisson-binomial implementa somente "
            "máxima verossimilhança; o método solicitado não foi implementado.",
            "metodo_poisson_binomial",
        )
    if numero_ensaios is not None and (
        isinstance(numero_ensaios, bool)
        or not isinstance(numero_ensaios, (int, np.integer))
        or numero_ensaios < 1
    ):
        return recusar_ajuste(
            "configuracao_necessaria",
            "Informe um número inteiro positivo de ensaios.",
            "ensaios_poisson_binomial",
        )
    fornecidas = probabilidades is not None
    if fornecidas:
        try:
            vetor_probabilidades = np.asarray(probabilidades, dtype=float)
        except (ValueError, TypeError):
            return recusar_ajuste(
                "configuracao_necessaria",
                "Forneça um vetor numérico de probabilidades.",
                "probabilidades_poisson_binomial",
            )
        if (
            vetor_probabilidades.ndim != 1
            or vetor_probabilidades.size == 0
            or vetor_probabilidades.size > MAXIMO_PROBABILIDADES_FORNECIDAS
            or not np.all(np.isfinite(vetor_probabilidades))
            or np.any((vetor_probabilidades < 0) | (vetor_probabilidades > 1))
        ):
            return recusar_ajuste(
                "configuracao_necessaria",
                "Forneça de 1 a 10.000 probabilidades finitas "
                "entre 0 e 1; 10.000 é o limite computacional para avaliação neste adaptador.",
                "probabilidades_poisson_binomial",
            )
        if numero_ensaios is not None and numero_ensaios != vetor_probabilidades.size:
            return recusar_ajuste(
                "configuracao_necessaria",
                "O número de ensaios não corresponde ao "
                "comprimento do vetor de probabilidades fornecido.",
                "ensaios_poisson_binomial",
            )
        numero_ensaios = int(vetor_probabilidades.size)
    elif numero_ensaios is None:
        return recusar_ajuste(
            "configuracao_necessaria",
            "Informe o número de ensaios ou um vetor de "
            "probabilidades conhecido; o número de ensaios não é inferível da coluna "
            "de totais e não é definido pelo maior valor observado.",
            "ensaios_poisson_binomial",
        )
    elif numero_ensaios > MAXIMO_ENSAIOS_ESTIMADOS:
        return recusar_ajuste(
            "configuracao_necessaria",
            "A estimação vetorial está limitada a 64 ensaios "
            "por custo computacional. Esse não é um limite matemático da distribuição; "
            "vetores conhecidos maiores podem ser avaliados sem estimação.",
            "custo_poisson_binomial",
        )
    if np.any(amostra > numero_ensaios):
        return recusar_ajuste(
            "incompativel",
            "Há uma contagem superior ao número de ensaios informado; "
            "o suporte da Poisson-binomial vai de zero ao número de ensaios.",
            "suporte_poisson_binomial",
        )

    def informar(etapa, **dados):
        if progresso:
            progresso(
                {
                    "etapa": etapa,
                    "familia": "poisson_binom",
                    "nome": "Poisson-binomial",
                    "metodo": metodo,
                    "numero_ensaios": int(numero_ensaios),
                    "probabilidades_fornecidas": fornecidas,
                    **dados,
                }
            )

    limites = {
        "p": [vetor_probabilidades.tolist(), vetor_probabilidades.tolist()]
        if fornecidas
        else [0.0, 1.0],
        "loc": [0.0, 0.0],
    }
    informar("preparacao_limites", limites=limites, parametros_previstos=["p", "loc"])
    valores, contagens = np.unique(amostra, return_counts=True)
    resultado_otimizador = None
    if not fornecidas:
        if not isinstance(orcamento, int) or orcamento < max(5, numero_ensaios):
            return recusar_ajuste(
                "configuracao_necessaria",
                "A estimação exige um orçamento inteiro de pelo menos cinco avaliações "
                "e não inferior ao número de probabilidades estimadas.",
                "orcamento_poisson_binomial",
            )
        if not isinstance(semente, int) or semente < 0:
            return recusar_ajuste(
                "configuracao_necessaria",
                "A semente deve ser um inteiro não negativo.",
                "semente_poisson_binomial",
            )
        informar("estimacao")

        def objetivo(probabilidades_candidatas):
            log_massas = stats.poisson_binom.logpmf(valores, probabilidades_candidatas)
            return (
                -float(np.dot(contagens, log_massas))
                if np.all(np.isfinite(log_massas))
                else math.inf
            )

        multiplicador_populacao = max(1, min(8, orcamento // (2 * numero_ensaios)))
        tamanho_populacao = max(5, multiplicador_populacao * numero_ensaios)
        iteracoes = max(0, orcamento // tamanho_populacao - 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            resultado_otimizador = optimize.differential_evolution(
                objetivo,
                bounds=[(0.0, 1.0)] * numero_ensaios,
                rng=np.random.default_rng(semente),
                popsize=multiplicador_populacao,
                maxiter=iteracoes,
                polish=False,
                tol=1e-7,
            )
        vetor_probabilidades = np.sort(resultado_otimizador.x)
    parametros = {"p": vetor_probabilidades.tolist(), "loc": 0}
    informar("parametros_obtidos", parametros=parametros)
    log_massas = stats.poisson_binom.logpmf(valores, vetor_probabilidades)
    if not np.all(np.isfinite(log_massas)):
        return recusar_ajuste(
            "falhou",
            "As probabilidades não atribuem massa positiva finita a todas as contagens observadas.",
            "verossimilhanca_poisson_binomial",
        )
    log_verossimilhanca = float(np.dot(contagens, log_massas))
    parametros_livres = 0 if fornecidas else int(numero_ensaios)
    sucesso = fornecidas or (
        resultado_otimizador is not None and bool(resultado_otimizador.success)
    )
    mensagem = (
        "Probabilidades conhecidas avaliadas sem estimação."
        if fornecidas
        else "Convergência numérica informada pelo otimizador."
        if sucesso
        else "O otimizador não confirmou convergência no orçamento informado."
    )
    ressalva = (
        "Permutações das probabilidades produzem a mesma distribuição dos totais; "
        "os componentes estimados não identificam ensaios individuais. "
        "A regularidade para inferência e critérios de informação não foi certificada."
    )
    criterios = (
        [
            {
                "codigo": "identificacao_poisson_binomial",
                "regra": "A interpretação do vetor "
                "deve respeitar equivalência por permutação dos ensaios.",
                "evidencia": ressalva,
                "bloqueante": False,
                "severidade": "aviso",
                "atendido": False,
            }
        ]
        if not fornecidas
        else []
    )
    if not sucesso:
        criterios.append(
            {
                "codigo": "convergencia_poisson_binomial",
                "regra": "O otimizador deve "
                "informar término bem-sucedido; objetivo finito não comprova convergência.",
                "evidencia": mensagem,
                "bloqueante": True,
                "severidade": "erro",
                "atendido": False,
            }
        )
    informar("diagnosticos", parametros=parametros)
    diagnosticos = medir_aderencia(
        amostra, "poisson_binom", parametros, "discreto", parametros_livres, acelerador=acelerador
    )
    if fornecidas:
        diagnosticos["ks"]["motivo"] = "Estatística discreta descritiva; valor-p não calibrado."
    return {
        "estado": "ajustada" if sucesso else "falhou",
        "motivo": mensagem,
        "parametros": parametros,
        "parametros_livres": parametros_livres,
        "numero_ensaios": int(numero_ensaios),
        "limites": limites,
        "log_verossimilhanca": log_verossimilhanca,
        "objetivo": -log_verossimilhanca,
        "distancia": None,
        "elegivel": sucesso,
        "diagnosticos": diagnosticos,
        "avaliacoes": int(resultado_otimizador.nfev) if resultado_otimizador is not None else 0,
        "avisos": [ressalva] if not fornecidas else [],
        "criterios_decisao": criterios,
        "regularidade": {
            "estado": "nao_certificada",
            "motivos": [ressalva] if not fornecidas else [],
        },
        "otimizacao": {
            "solucao_analitica": False,
            "probabilidades_fornecidas": fornecidas,
            "sucesso_otimizador": bool(resultado_otimizador.success)
            if resultado_otimizador is not None
            else None,
            "orcamento_solicitado": orcamento,
        },
        **calcular_criterios(log_verossimilhanca, parametros_livres, len(amostra)),
    }
