"""Fachada pública oficial do pacote fitcdf."""

from distribution_lab import (
    __version__,
    analisar_dataset,
    comparar_distribuicoes,
    estimate_parameters,
    evaluate_model_adequacy,
    instantaneo_catalogo,
    ler_dataset,
    listar_familias_disponiveis,
    normalizar_nome_dataset,
    plotar_distribuicoes,
    predict_quantiles,
    resample_parameter_uncertainty,
    resolver_diretorio_resultados,
    resolver_entrada_dataset,
    resumir_observacoes,
)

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
