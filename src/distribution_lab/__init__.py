"""Independent distribution inference tools."""

from distribution_lab.analise import analisar_dataset
from distribution_lab.catalogo import instantaneo_catalogo, listar_familias_disponiveis
from distribution_lab.comparacao import comparar_distribuicoes
from distribution_lab.dados import (
    ler_dataset,
    normalizar_nome_dataset,
    resolver_diretorio_resultados,
    resolver_entrada_dataset,
    resumir_observacoes,
)
from distribution_lab.inference import (
    estimate_parameters,
    evaluate_model_adequacy,
    predict_quantiles,
)
from distribution_lab.plotagem import plotar_distribuicoes
from distribution_lab.uncertainty import resample_parameter_uncertainty

__version__ = "0.4.0"
__all__ = [
    "__version__",
    "analisar_dataset",
    "comparar_distribuicoes",
    "estimate_parameters",
    "evaluate_model_adequacy",
    "instantaneo_catalogo",
    "ler_dataset",
    "listar_familias_disponiveis",
    "normalizar_nome_dataset",
    "plotar_distribuicoes",
    "predict_quantiles",
    "resample_parameter_uncertainty",
    "resolver_diretorio_resultados",
    "resolver_entrada_dataset",
    "resumir_observacoes",
]
