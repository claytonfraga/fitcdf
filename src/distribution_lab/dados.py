"""Leitura tabular e perfil estrutural sem conhecimento de domínio."""

import csv
import math
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "ler_dataset",
    "normalizar_nome_dataset",
    "resolver_diretorio_resultados",
    "resolver_entrada_dataset",
    "resumir_observacoes",
]


def normalizar_nome_dataset(caminho_arquivo: str | Path) -> str:
    """Derivar identificador seguro a partir do nome-base do arquivo do dataset."""
    nome_bruto = Path(caminho_arquivo).stem
    nome_ascii = unicodedata.normalize("NFKD", nome_bruto).encode("ascii", "ignore").decode("ascii")
    nome_sanitizado = re.sub(r"[^a-zA-Z0-9_-]+", "_", nome_ascii)
    nome_colapsado = re.sub(r"_+", "_", nome_sanitizado).strip("_-")
    return nome_colapsado or "dataset"


def resolver_entrada_dataset(caminho: str | Path, *, arquivo: str | None = None) -> Path:
    """Resolver caminho de entrada aceitando arquivo CSV ou pasta contendo dataset."""
    origem = Path(caminho)
    if not origem.exists():
        raise FileNotFoundError(f"Caminho do dataset não encontrado: '{origem}'.")
    if origem.is_file():
        if arquivo is not None:
            caminho_arquivo = Path(arquivo)
            if (
                caminho_arquivo != Path(origem.name)
                and caminho_arquivo.resolve() != origem.resolve()
            ):
                raise ValueError(
                    "A opção 'arquivo' só deve ser usada quando o caminho informado "
                    "for uma pasta de dataset."
                )
        return origem
    if origem.is_dir():
        if arquivo is not None:
            caminho_arquivo = Path(arquivo)
            if caminho_arquivo.is_absolute():
                raise ValueError(
                    "A opção 'arquivo' deve ser um caminho relativo dentro da pasta do dataset."
                )
            candidato = origem / caminho_arquivo
            if not candidato.resolve().is_relative_to(origem.resolve()):
                raise ValueError("A opção 'arquivo' não pode escapar da pasta do dataset.")
            if not candidato.exists() or not candidato.is_file():
                raise FileNotFoundError(
                    f"Arquivo de dataset não encontrado na pasta '{origem}': '{arquivo}'."
                )
            return candidato
        arquivos_csv = sorted(
            (item for item in origem.iterdir() if item.is_file() and item.suffix.lower() == ".csv"),
            key=lambda item: item.name,
        )
        if len(arquivos_csv) == 1:
            return arquivos_csv[0]
        if len(arquivos_csv) == 0:
            raise ValueError(
                f"Nenhum arquivo CSV encontrado na pasta '{origem}'. "
                "Informe um arquivo CSV ou uma pasta contendo o dataset."
            )
        nomes_encontrados = ", ".join(item.name for item in arquivos_csv)
        raise ValueError(
            f"A pasta '{origem}' contém múltiplos arquivos CSV ({nomes_encontrados}). "
            "Informe o caminho completo do arquivo ou use --arquivo."
        )
    raise ValueError(f"Caminho de entrada inválido: '{origem}'.")


def resolver_diretorio_resultados(
    caminho_dataset: str | Path,
    diretorio_resultados: str | Path | None = None,
    *,
    diretorio_execucao: str | Path | None = None,
    arquivo: str | None = None,
) -> Path:
    """Resolver pasta de resultados; por padrão usa <diretorio_execucao>/fit_results_<nome>."""
    if diretorio_resultados is not None:
        if isinstance(diretorio_resultados, str) and not diretorio_resultados.strip():
            raise ValueError("Informe um caminho válido para a pasta de resultados.")
        return Path(diretorio_resultados)
    origem = Path(caminho_dataset)
    caminho_csv = resolver_entrada_dataset(origem, arquivo=arquivo) if origem.is_dir() else origem
    nome_dataset = normalizar_nome_dataset(caminho_csv)
    base_execucao = Path(diretorio_execucao) if diretorio_execucao is not None else Path.cwd()
    return base_execucao / f"fit_results_{nome_dataset}"


def resumir_observacoes(valores, qualidade=None):
    """Estatísticas descritivas dos números finitos; qualidade permanece explícita."""
    qualidade = qualidade or {}
    nao_finitos = sum(not math.isfinite(valor) for valor in valores)
    valores = [valor for valor in valores if math.isfinite(valor)]
    quantidade = len(valores)
    resumo = {
        "validos": quantidade,
        "ausentes": qualidade.get("ausentes", 0),
        "nao_numericos": qualidade.get("nao_numericos", 0),
        "nao_finitos": qualidade.get("nao_finitos", 0) + nao_finitos,
        "fracionarios": sum(not float(valor).is_integer() for valor in valores),
        "unicos": len(set(valores)),
        "zeros": sum(valor == 0 for valor in valores),
        "negativos": sum(valor < 0 for valor in valores),
        "media": statistics.fmean(valores) if quantidade else None,
        "mediana": statistics.median(valores) if quantidade else None,
        "desvio_padrao": statistics.stdev(valores) if quantidade >= 2 else None,
        "minimo": min(valores) if quantidade else None,
        "maximo": max(valores) if quantidade else None,
        "primeiro_quartil": float(np.quantile(valores, 0.25)) if quantidade else None,
        "terceiro_quartil": float(np.quantile(valores, 0.75)) if quantidade else None,
    }
    resumo["total"] = quantidade + sum(
        resumo[chave] for chave in ("ausentes", "nao_numericos", "nao_finitos")
    )
    return resumo


def ler_dataset(caminho, *, separador=None, decimal=".", arquivo=None):
    if decimal not in {".", ","}:
        raise ValueError("O separador decimal deve ser ponto ou vírgula.")
    caminho_resolvido = resolver_entrada_dataset(caminho, arquivo=arquivo)
    with caminho_resolvido.open(encoding="utf-8-sig", newline="") as arquivo_csv:
        amostra = arquivo_csv.read(65536)
        arquivo_csv.seek(0)
        if separador is None:
            try:
                separador = csv.Sniffer().sniff(amostra, delimiters=",;\t|").delimiter
            except csv.Error:
                separador = ","
        if len(separador) != 1 or separador == decimal:
            raise ValueError("Use um separador de campos distinto do separador decimal.")
        leitor = csv.reader(arquivo_csv, delimiter=separador)
        cabecalho = next(leitor, [])
        if not cabecalho or any(not nome.strip() for nome in cabecalho):
            raise ValueError("O dataset precisa de cabeçalho com nomes de colunas não vazios.")
        repetidas = [nome for nome, quantidade in Counter(cabecalho).items() if quantidade > 1]
        if repetidas:
            raise ValueError("Colunas duplicadas no cabeçalho: " + ", ".join(repetidas))
        colunas: dict[str, dict[str, Any]] = {
            nome: {"valores": [], "ausentes": 0, "nao_numericos": 0, "nao_finitos": 0}
            for nome in cabecalho
        }
        quantidade_linhas = 0
        linhas_vazias = 0
        for indice_linha, campos in enumerate(leitor, start=2):
            if not campos:
                linhas_vazias += 1
                continue
            if len(campos) != len(cabecalho):
                raise ValueError(
                    f"Quantidade de campos incompatível com o cabeçalho na linha {indice_linha}."
                )
            quantidade_linhas += 1
            for nome, campo in zip(cabecalho, campos, strict=True):
                perfil = colunas[nome]
                texto = campo.strip()
                if not texto:
                    perfil["ausentes"] += 1
                    continue
                try:
                    valor = float(texto.replace(decimal, "."))
                except ValueError:
                    perfil["nao_numericos"] += 1
                    continue
                if not math.isfinite(valor):
                    perfil["nao_finitos"] += 1
                else:
                    perfil["valores"].append(valor)
    if quantidade_linhas == 0:
        raise ValueError("O dataset não contém observações.")
    return {
        "arquivo": str(caminho_resolvido),
        "nome_dataset": normalizar_nome_dataset(caminho_resolvido),
        "linhas": quantidade_linhas,
        "colunas": len(cabecalho),
        "linhas_vazias": linhas_vazias,
        "separador": separador,
        "decimal": decimal,
    }, colunas
