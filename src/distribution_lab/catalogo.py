"""Catálogo versionado das famílias univariadas do provedor científico e extensões."""

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
import scipy
from scipy import stats

from distribution_lab.weibull_truncada import FAMILIAS_WEIBULL_TRUNCADAS

__all__ = [
    "FamiliaDistribuicao",
    "listar_familias_disponiveis",
    "instantaneo_catalogo",
    "obter_distribuicao",
]

NOMES_CONHECIDOS = {
    "alpha": "Alfa",
    "anglit": "Anglit",
    "arcsine": "Arco-seno",
    "argus": "ARGUS",
    "betabinom": "Beta-binomial",
    "betanbinom": "Beta-binomial negativa",
    "betaprime": "Beta prima",
    "boltzmann": "Boltzmann",
    "bradford": "Bradford",
    "burr": "Burr III",
    "burr12": "Burr XII",
    "chi": "Qui",
    "cosine": "Cosseno",
    "crystalball": "Crystal Ball",
    "dgamma": "Gama dupla",
    "dlaplace": "Laplace discreta",
    "dpareto_lognorm": "Dupla Pareto-lognormal",
    "dweibull": "Weibull dupla",
    "erlang": "Erlang",
    "exponnorm": "Normal modificada exponencialmente",
    "exponpow": "Potência exponencial",
    "exponweib": "Weibull exponenciada",
    "f": "F de Fisher-Snedecor",
    "fatiguelife": "Birnbaum–Saunders",
    "fisk": "Log-logística de Fisk",
    "foldcauchy": "Cauchy dobrada",
    "foldnorm": "Normal dobrada",
    "gausshyper": "Hipergeométrica de Gauss",
    "genexpon": "Exponencial generalizada",
    "gengamma": "Gama generalizada",
    "genhalflogistic": "Meia-logística generalizada",
    "genhyperbolic": "Hiperbólica generalizada",
    "invweibull": "Weibull inversa de Fréchet",
    "norm": "Normal",
    "expon": "Exponencial",
    "lognorm": "Lognormal",
    "gamma": "Gama",
    "beta": "Beta",
    "weibull_min": "Weibull mínima",
    "weibull_max": "Weibull máxima",
    "weibull_2p_trunc_esq": "Weibull 2P truncada à esquerda",
    "weibull_2p_trunc_dir": "Weibull 2P truncada à direita",
    "weibull_3p_trunc_esq": "Weibull 3P truncada à esquerda",
    "weibull_3p_trunc_dir": "Weibull 3P truncada à direita",
    "uniform": "Uniforme",
    "poisson": "Poisson",
    "binom": "Binomial",
    "nbinom": "Binomial negativa",
    "geom": "Geométrica",
    "bernoulli": "Bernoulli",
    "t": "t de Student",
    "chi2": "Qui-quadrado",
    "cauchy": "Cauchy",
    "laplace": "Laplace",
    "logistic": "Logística",
    "gumbel_r": "Gumbel de máximos",
    "gumbel_l": "Gumbel de mínimos",
    "genextreme": "Valores extremos generalizada",
    "genpareto": "Pareto generalizada",
}


@dataclass(frozen=True)
class FamiliaDistribuicao:
    identificador: str
    nome: str
    tipo: str
    parametros: tuple[str, ...]
    parametros_inteiros: tuple[str, ...]
    metodos: tuple[str, ...]
    observacao: str

    def como_dicionario(self):
        return asdict(self)


def obter_distribuicao(identificador: str):
    if identificador in FAMILIAS_WEIBULL_TRUNCADAS:
        return FAMILIAS_WEIBULL_TRUNCADAS[identificador]
    return getattr(stats, identificador)


@lru_cache(maxsize=1)
def listar_familias_disponiveis() -> tuple[FamiliaDistribuicao, ...]:
    familias = {}
    for atributo in dir(stats):
        distribuicao = getattr(stats, atributo)
        if not isinstance(distribuicao, (stats.rv_continuous, stats.rv_discrete)):
            continue
        tipo = "continuo" if isinstance(distribuicao, stats.rv_continuous) else "discreto"
        informacoes = distribuicao._param_info()
        familias[distribuicao.name] = FamiliaDistribuicao(
            distribuicao.name,
            NOMES_CONHECIDOS.get(distribuicao.name, distribuicao.name),
            tipo,
            tuple(parametro.name for parametro in informacoes),
            tuple(parametro.name for parametro in informacoes if parametro.integrality),
            ("verossimilhanca",)
            if distribuicao.name == "poisson_binom"
            else ("verossimilhanca", "espacamentos")
            if tipo == "discreto"
            else ("verossimilhanca", "momentos", "quantis", "distancia", "espacamentos"),
            (
                "Poisson-binomial exige número de ensaios ou vetor de probabilidades "
                "informado; não inferido da coluna."
            )
            if distribuicao.name == "poisson_binom"
            else "Busca limitada e explícita; suporte e convergência verificados no ajuste.",
        )
    for identificador, dist_trunc in FAMILIAS_WEIBULL_TRUNCADAS.items():
        info_trunc = dist_trunc._param_info()
        familias[identificador] = FamiliaDistribuicao(
            identificador,
            dist_trunc.nome,
            "continuo",
            tuple(parametro.name for parametro in info_trunc),
            (),
            ("verossimilhanca", "momentos", "quantis", "distancia", "espacamentos"),
            "Weibull condicionada ao suporte truncado [R7, R8, R9].",
        )
    return tuple(familias[nome] for nome in sorted(familias))


def instantaneo_catalogo():
    return {
        "provedor": "SciPy + Extensões Analíticas",
        "versao": scipy.__version__,
        "versao_numpy": np.__version__,
        "familias": [familia.como_dicionario() for familia in listar_familias_disponiveis()],
    }
