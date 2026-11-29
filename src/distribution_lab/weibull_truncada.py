"""Distribuições Weibull truncadas (2P e 3P, à esquerda e à direita) [R7, R8, R9]."""

import math
from dataclasses import dataclass

import numpy as np
from scipy import special

__all__ = ["FAMILIAS_WEIBULL_TRUNCADAS", "obter_weibull_truncada"]


@dataclass(frozen=True)
class InfoParametro:
    name: str
    integrality: bool = False
    domain: tuple[float, float] = (-math.inf, math.inf)


class ModeloWeibullTruncadaCongelado:
    """Modelo parametrizado congelado compatível com a interface rv_frozen do SciPy."""

    def __init__(self, distribuicao, c, limiar, loc=0.0, scale=1.0):
        self.distribuicao = distribuicao
        self.c = float(c)
        self.limiar = float(limiar)
        self.loc = float(loc)
        self.scale = float(scale)

    def pdf(self, x):
        return self.distribuicao.pdf(x, self.c, self.limiar, loc=self.loc, scale=self.scale)

    def logpdf(self, x):
        return self.distribuicao.logpdf(x, self.c, self.limiar, loc=self.loc, scale=self.scale)

    def cdf(self, x):
        return self.distribuicao.cdf(x, self.c, self.limiar, loc=self.loc, scale=self.scale)

    def logcdf(self, x):
        return self.distribuicao.logcdf(x, self.c, self.limiar, loc=self.loc, scale=self.scale)

    def sf(self, x):
        return self.distribuicao.sf(x, self.c, self.limiar, loc=self.loc, scale=self.scale)

    def logsf(self, x):
        return self.distribuicao.logsf(x, self.c, self.limiar, loc=self.loc, scale=self.scale)

    def ppf(self, q):
        return self.distribuicao.ppf(q, self.c, self.limiar, loc=self.loc, scale=self.scale)

    def support(self):
        return self.distribuicao.support(self.c, self.limiar, loc=self.loc, scale=self.scale)

    def rvs(self, size=1, random_state=None):
        return self.distribuicao.rvs(
            self.c,
            self.limiar,
            loc=self.loc,
            scale=self.scale,
            size=size,
            random_state=random_state,
        )


class DistribuicaoWeibullTruncada:
    """Implementação analítica das famílias Weibull 2P e 3P truncadas à esquerda ou à direita.

    Referências primárias:
    - Mittal, M. M.; Dahiya, R. C. (1989), DOI 10.1080/03610928908830020 [R7]
    - McEwen, R. P.; Parresol, B. R. (1991), DOI 10.1080/03610929108830570 [R8]
    - Crénin, F. (2015), DOI 10.2139/ssrn.2690255 [R9]
    """

    def __init__(self, identificador: str, nome: str, direcao: str, tres_parametros: bool):
        self.name = identificador
        self.nome = nome
        self.direcao = direcao  # "esquerda" ou "direita"
        self.tres_parametros = tres_parametros
        self.nome_limiar = "trunc_esq" if direcao == "esquerda" else "trunc_dir"
        self.a = -math.inf if tres_parametros else 0.0
        self.b = math.inf

    def _param_info(self) -> list[InfoParametro]:
        dominio_limiar = (-math.inf, math.inf) if self.tres_parametros else (0.0, math.inf)
        dominio_loc = (-math.inf, math.inf) if self.tres_parametros else (0.0, 0.0)
        return [
            InfoParametro("c", False, (0.0, math.inf)),
            InfoParametro(self.nome_limiar, False, dominio_limiar),
            InfoParametro("loc", False, dominio_loc),
            InfoParametro("scale", False, (0.0, math.inf)),
        ]

    def __call__(self, c=None, **parametros):
        if c is None:
            c = parametros.pop("c")
        limiar = parametros.pop(self.nome_limiar)
        loc = parametros.pop("loc", 0.0)
        scale = parametros.pop("scale", 1.0)
        return ModeloWeibullTruncadaCongelado(self, c, limiar, loc=loc, scale=scale)

    def support(self, c, limiar, loc=0.0, scale=1.0):
        loc_f = float(loc)
        limiar_f = float(limiar)
        if self.direcao == "esquerda":
            return (max(loc_f, limiar_f), math.inf)
        return (loc_f, limiar_f)

    def _validar_escalares(self, c, limiar, loc, scale):
        c_f, lim_f, loc_f, sc_f = float(c), float(limiar), float(loc), float(scale)
        if not (
            math.isfinite(c_f)
            and math.isfinite(lim_f)
            and math.isfinite(loc_f)
            and math.isfinite(sc_f)
            and c_f > 0.0
            and sc_f > 0.0
        ):
            return False
        if not self.tres_parametros and lim_f < 0.0:
            return False
        if self.direcao == "esquerda":
            return lim_f >= loc_f
        return lim_f > loc_f

    def logpdf(self, x, c, limiar, loc=0.0, scale=1.0):
        arr = np.asarray(x, dtype=float)
        escalar = arr.ndim == 0
        arr_1d = np.atleast_1d(arr)
        saida = np.full(arr_1d.shape, -np.inf, dtype=float)
        if not self._validar_escalares(c, limiar, loc, scale):
            return float(saida[0]) if escalar else saida
        c_f, lim_f, loc_f, sc_f = float(c), float(limiar), float(loc), float(scale)
        if self.direcao == "esquerda":
            inferior = max(loc_f, lim_f)
            mask = (arr_1d >= inferior) & (arr_1d > loc_f)
            if np.any(mask):
                z = (arr_1d[mask] - loc_f) / sc_f
                z_l = max(0.0, (lim_f - loc_f) / sc_f)
                saida[mask] = (
                    math.log(c_f)
                    - math.log(sc_f)
                    + (c_f - 1.0) * np.log(z)
                    - (np.power(z, c_f) - (z_l**c_f))
                )
        else:
            z_r = (lim_f - loc_f) / sc_f
            denom = -math.expm1(-(z_r**c_f))
            if denom <= 0.0 or not math.isfinite(denom):
                return float(saida[0]) if escalar else saida
            log_denom = math.log(denom)
            mask = (arr_1d > loc_f) & (arr_1d <= lim_f)
            if np.any(mask):
                z = (arr_1d[mask] - loc_f) / sc_f
                saida[mask] = (
                    math.log(c_f)
                    - math.log(sc_f)
                    + (c_f - 1.0) * np.log(z)
                    - np.power(z, c_f)
                    - log_denom
                )
        return float(saida[0]) if escalar else saida

    def pdf(self, x, c, limiar, loc=0.0, scale=1.0):
        return np.exp(self.logpdf(x, c, limiar, loc=loc, scale=scale))

    def cdf(self, x, c, limiar, loc=0.0, scale=1.0):
        arr = np.asarray(x, dtype=float)
        escalar = arr.ndim == 0
        arr_1d = np.atleast_1d(arr)
        saida = np.zeros(arr_1d.shape, dtype=float)
        if not self._validar_escalares(c, limiar, loc, scale):
            return float("nan") if escalar else np.full(arr_1d.shape, np.nan)
        c_f, lim_f, loc_f, sc_f = float(c), float(limiar), float(loc), float(scale)
        if self.direcao == "esquerda":
            inferior = max(loc_f, lim_f)
            mask = arr_1d > inferior
            if np.any(mask):
                z = (arr_1d[mask] - loc_f) / sc_f
                z_l = max(0.0, (lim_f - loc_f) / sc_f)
                diff = np.maximum(0.0, np.power(z, c_f) - (z_l**c_f))
                saida[mask] = -np.expm1(-diff)
        else:
            z_r = (lim_f - loc_f) / sc_f
            denom = -math.expm1(-(z_r**c_f))
            if denom <= 0.0:
                return float("nan") if escalar else np.full(arr_1d.shape, np.nan)
            saida[arr_1d >= lim_f] = 1.0
            mask = (arr_1d > loc_f) & (arr_1d < lim_f)
            if np.any(mask):
                z = (arr_1d[mask] - loc_f) / sc_f
                saida[mask] = np.clip(-np.expm1(-np.power(z, c_f)) / denom, 0.0, 1.0)
        return float(saida[0]) if escalar else saida

    def sf(self, x, c, limiar, loc=0.0, scale=1.0):
        return 1.0 - self.cdf(x, c, limiar, loc=loc, scale=scale)

    def logcdf(self, x, c, limiar, loc=0.0, scale=1.0):
        valores = np.clip(self.cdf(x, c, limiar, loc=loc, scale=scale), 1e-300, 1.0)
        return np.log(valores)

    def logsf(self, x, c, limiar, loc=0.0, scale=1.0):
        valores = np.clip(self.sf(x, c, limiar, loc=loc, scale=scale), 1e-300, 1.0)
        return np.log(valores)

    def ppf(self, q, c, limiar, loc=0.0, scale=1.0):
        arr = np.asarray(q, dtype=float)
        escalar = arr.ndim == 0
        arr_1d = np.clip(np.atleast_1d(arr), 0.0, 1.0 - 1e-15)
        if not self._validar_escalares(c, limiar, loc, scale):
            return float("nan") if escalar else np.full(arr_1d.shape, np.nan)
        c_f, lim_f, loc_f, sc_f = float(c), float(limiar), float(loc), float(scale)
        if self.direcao == "esquerda":
            z_l = max(0.0, (lim_f - loc_f) / sc_f)
            quantis = loc_f + sc_f * np.power((z_l**c_f) - np.log1p(-arr_1d), 1.0 / c_f)
        else:
            z_r = (lim_f - loc_f) / sc_f
            f_zr = -math.expm1(-(z_r**c_f))
            quantis = loc_f + sc_f * np.power(-np.log1p(-arr_1d * f_zr), 1.0 / c_f)
        return float(quantis[0]) if escalar else quantis

    def moment(self, ordem, c, limiar, loc=0.0, scale=1.0):
        nos, pesos = special.roots_legendre(32)
        probabilidades = 0.5 * (nos + 1.0)
        quantis = self.ppf(probabilidades, c, limiar, loc=loc, scale=scale)
        return float(0.5 * np.sum(pesos * np.power(quantis, int(ordem))))

    def rvs(self, c, limiar, loc=0.0, scale=1.0, size=1, random_state=None):
        gerador = (
            random_state
            if isinstance(random_state, np.random.Generator)
            else np.random.default_rng(random_state)
        )
        uniformes = gerador.uniform(1e-12, 1.0 - 1e-12, size=size)
        return self.ppf(uniformes, c, limiar, loc=loc, scale=scale)


FAMILIAS_WEIBULL_TRUNCADAS: dict[str, DistribuicaoWeibullTruncada] = {
    "weibull_2p_trunc_esq": DistribuicaoWeibullTruncada(
        "weibull_2p_trunc_esq",
        "Weibull 2P truncada à esquerda",
        direcao="esquerda",
        tres_parametros=False,
    ),
    "weibull_2p_trunc_dir": DistribuicaoWeibullTruncada(
        "weibull_2p_trunc_dir",
        "Weibull 2P truncada à direita",
        direcao="direita",
        tres_parametros=False,
    ),
    "weibull_3p_trunc_esq": DistribuicaoWeibullTruncada(
        "weibull_3p_trunc_esq",
        "Weibull 3P truncada à esquerda",
        direcao="esquerda",
        tres_parametros=True,
    ),
    "weibull_3p_trunc_dir": DistribuicaoWeibullTruncada(
        "weibull_3p_trunc_dir",
        "Weibull 3P truncada à direita",
        direcao="direita",
        tres_parametros=True,
    ),
}


def obter_weibull_truncada(identificador: str) -> DistribuicaoWeibullTruncada | None:
    return FAMILIAS_WEIBULL_TRUNCADAS.get(identificador)
