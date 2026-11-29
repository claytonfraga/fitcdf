"""GPU opcional para reduções; estimação e CDFs do SciPy continuam na CPU.

Importar este módulo não importa CuPy nem cria contexto CUDA. Isso permite
inspecionar hardware no processo principal antes de criar os trabalhadores.
"""

import csv
import importlib
import importlib.util
import os
import shutil
import statistics

# Consulta local com argumentos fixos, sem shell ou entrada do usuário.
import subprocess  # nosec B404
import time
from typing import Any

import numpy as np

__all__ = [
    "detectar_aceleracao_sem_inicializar_cuda",
    "selecionar_backend",
    "calcular_distancias_gpu",
]

# Corte operacional conservador, não benchmark universal. Acima dele, auto
# ainda exige medição no processo/dispositivo atual incluindo transferências.
LIMIAR_AUTO_GPU = 1_000_000
_RUNTIME_POR_PROCESSO: dict[int, dict[str, Any]] = {}
_BENCHMARK_POR_PROCESSO: dict[tuple[int, int], dict[str, float]] = {}


def detectar_aceleracao_sem_inicializar_cuda():
    """Consultar NVML via nvidia-smi sem confundir GPU visível com CUDA utilizável."""
    resultado: dict[str, Any] = {
        "gpu_detectada": False,
        "cupy_instalado": importlib.util.find_spec("cupy") is not None,
        "cuda_inicializada": False,
        "dispositivos": [],
        "ajuste": "cpu",
        "escopo_gpu": "Somente reduções CvM/AD após CDF e log-CDF calculadas na CPU.",
    }
    executavel = shutil.which("nvidia-smi")
    if executavel is None:
        resultado["motivo"] = "nvidia-smi não encontrado; processamento pela CPU."
        return resultado
    try:
        # Executável resolvido; argumentos constantes e ausência de shell.
        consulta = subprocess.run(  # nosec B603
            [
                executavel,
                "--query-gpu=index,name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as condicao:
        resultado["motivo"] = "Não foi possível consultar a GPU; processamento pela CPU."
        resultado["detalhes_tecnicos"] = str(condicao)
        return resultado
    if consulta.returncode:
        resultado["motivo"] = "A consulta da GPU falhou; processamento pela CPU."
        resultado["detalhes_tecnicos"] = (consulta.stderr or consulta.stdout).strip()
        return resultado
    for campos in csv.reader(consulta.stdout.splitlines()):
        if len(campos) != 5:
            continue
        indice, nome, memoria_total, memoria_livre, driver = (campo.strip() for campo in campos)
        resultado["dispositivos"].append(
            {
                "indice": indice,
                "nome": nome,
                "memoria_total_mib": memoria_total,
                "memoria_livre_mib": memoria_livre,
                "driver": driver,
            }
        )
    resultado["gpu_detectada"] = bool(resultado["dispositivos"])
    resultado["motivo"] = (
        "GPU visível no sistema; CUDA ainda não foi inicializada nem validada."
        if resultado["gpu_detectada"]
        else "Nenhuma GPU informada pelo sistema; processamento pela CPU."
    )
    return resultado


def _obter_runtime_gpu():
    identificador_processo = os.getpid()
    estado = _RUNTIME_POR_PROCESSO.get(identificador_processo)
    if estado is not None:
        if estado.get("erro"):
            raise RuntimeError(estado["erro"])
        return estado["cupy"], estado["dispositivo"]
    if _RUNTIME_POR_PROCESSO:
        raise RuntimeError(
            "Tentativa de inicialização CUDA herdada por fork; use CPU ou processo novo."
        )
    try:
        cupy = importlib.import_module("cupy")
        if cupy.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("O runtime CUDA não informou dispositivo utilizável.")
        dispositivo = cupy.cuda.runtime.getDeviceProperties(0)["name"]
        if isinstance(dispositivo, bytes):
            dispositivo = dispositivo.decode("utf-8", errors="replace")
        # Uma operação real distingue metadados do driver de execução disponível.
        cupy.zeros(1, dtype=cupy.float64).sum().item()
        cupy.cuda.get_current_stream().synchronize()
    except Exception as condicao:
        mensagem = f"CUDA indisponível neste processo: {type(condicao).__name__}: {condicao}"
        _RUNTIME_POR_PROCESSO[identificador_processo] = {"erro": mensagem}
        raise RuntimeError(mensagem) from condicao
    _RUNTIME_POR_PROCESSO[identificador_processo] = {
        "cupy": cupy,
        "dispositivo": str(dispositivo),
    }
    return cupy, str(dispositivo)


def calcular_distancias_gpu(acumuladas, log_acumuladas, log_sobrevivencias):
    """CvM e AD em float64; entradas alinhadas à amostra ordenada crescente.

    A inversão das sobrevivências para a fórmula AD ocorre aqui. Nenhuma CDF,
    estimação de parâmetros ou calibração de valor-p é transferida para a GPU.
    """
    acumuladas = np.asarray(acumuladas, dtype=np.float64)
    log_acumuladas = np.asarray(log_acumuladas, dtype=np.float64)
    log_sobrevivencias = np.asarray(log_sobrevivencias, dtype=np.float64)
    vetores = (acumuladas, log_acumuladas, log_sobrevivencias)
    if any(vetor.ndim != 1 for vetor in vetores) or len(acumuladas) == 0:
        raise ValueError("As probabilidades devem ser vetores não vazios de uma dimensão.")
    if any(len(vetor) != len(acumuladas) for vetor in vetores):
        raise ValueError("Os três vetores de probabilidades devem ter o mesmo tamanho.")
    if not np.all(np.isfinite(acumuladas)) or np.any((acumuladas < 0) | (acumuladas > 1)):
        raise ValueError("As probabilidades acumuladas devem estar entre zero e um e ser finitas.")
    if any(np.any(np.isnan(vetor)) or np.any(vetor > 0) for vetor in vetores[1:]):
        raise ValueError("Log-probabilidades devem ser não positivas e não conter NaN.")
    cupy, dispositivo = _obter_runtime_gpu()
    tamanho = len(acumuladas)
    acumuladas_gpu = cupy.asarray(acumuladas, dtype=cupy.float64)
    log_acumuladas_gpu = cupy.asarray(log_acumuladas, dtype=cupy.float64)
    log_sobrevivencias_gpu = cupy.asarray(log_sobrevivencias, dtype=cupy.float64)
    posicoes_gpu = cupy.arange(1, tamanho + 1, dtype=cupy.float64)
    distancia_cvm = 1 / (12 * tamanho) + cupy.sum(
        (acumuladas_gpu - (posicoes_gpu - 0.5) / tamanho) ** 2
    )
    distancia_ad = (
        -tamanho
        - cupy.sum((2 * posicoes_gpu - 1) * (log_acumuladas_gpu + log_sobrevivencias_gpu[::-1]))
        / tamanho
    )
    valores = cupy.asnumpy(cupy.stack((distancia_cvm, distancia_ad)))
    return {
        "cvm": float(valores[0]),
        "ad": float(valores[1]),
        "backend": "gpu",
        "dispositivo": dispositivo,
    }


def _medir_beneficio_gpu(tamanho_amostral):
    """Comparar trabalho completo aquecido, incluindo as três transferências."""
    chave = (os.getpid(), tamanho_amostral)
    if chave in _BENCHMARK_POR_PROCESSO:
        return _BENCHMARK_POR_PROCESSO[chave]
    acumuladas = np.linspace(0.000001, 0.999999, tamanho_amostral)
    log_acumuladas = np.log(acumuladas)
    log_sobrevivencias = np.log1p(-acumuladas)
    posicoes = np.arange(1, tamanho_amostral + 1)
    referencia_cvm = 1 / (12 * tamanho_amostral) + np.sum(
        (acumuladas - (posicoes - 0.5) / tamanho_amostral) ** 2
    )
    referencia_ad = (
        -tamanho_amostral
        - np.sum((2 * posicoes - 1) * (log_acumuladas + log_sobrevivencias[::-1]))
        / tamanho_amostral
    )
    aquecimento = calcular_distancias_gpu(acumuladas, log_acumuladas, log_sobrevivencias)
    if not np.allclose(
        [aquecimento["cvm"], aquecimento["ad"]],
        [referencia_cvm, referencia_ad],
        rtol=1e-10,
        atol=1e-7,
    ):
        raise RuntimeError("As reduções GPU divergiram da referência CPU no teste local.")
    tempos_cpu = []
    tempos_gpu = []
    for _repeticao in range(3):
        inicio = time.perf_counter()
        1 / (12 * tamanho_amostral) + np.sum(
            (acumuladas - (posicoes - 0.5) / tamanho_amostral) ** 2
        )
        (
            -tamanho_amostral
            - np.sum((2 * posicoes - 1) * (log_acumuladas + log_sobrevivencias[::-1]))
            / tamanho_amostral
        )
        tempos_cpu.append(time.perf_counter() - inicio)
        inicio = time.perf_counter()
        calcular_distancias_gpu(acumuladas, log_acumuladas, log_sobrevivencias)
        tempos_gpu.append(time.perf_counter() - inicio)
    resultado = {
        "cpu_segundos": statistics.median(tempos_cpu),
        "gpu_segundos": statistics.median(tempos_gpu),
    }
    _BENCHMARK_POR_PROCESSO[chave] = resultado
    return resultado


def selecionar_backend(tamanho_amostral, preferencia="auto"):
    """Auto só escolhe GPU se uma medição local mostrar redução de pelo menos 20%."""
    if not isinstance(tamanho_amostral, int) or tamanho_amostral < 1:
        raise ValueError("O tamanho amostral deve ser inteiro positivo.")
    if preferencia not in {"auto", "cpu", "gpu"}:
        raise ValueError("O acelerador deve ser auto, cpu ou gpu.")
    resultado: dict[str, Any] = {
        "backend": "cpu",
        "solicitado": preferencia,
        "dispositivo": None,
        "limiar_auto": LIMIAR_AUTO_GPU,
        "benchmark": None,
        "escopo": "Reduções CvM/AD; estimação e CDFs permanecem na CPU.",
    }
    if preferencia == "cpu":
        resultado["motivo"] = "CPU solicitada explicitamente."
        return resultado
    if preferencia == "auto" and tamanho_amostral < LIMIAR_AUTO_GPU:
        resultado["motivo"] = (
            "CPU por política conservadora para vetores menores que 1.000.000 de observações; "
            "transferências e inicialização CUDA podem superar o custo das reduções. "
            "Não foi realizado benchmark GPU nesta seleção."
        )
        return resultado
    try:
        _cupy, dispositivo = _obter_runtime_gpu()
        if preferencia == "auto":
            benchmark = _medir_beneficio_gpu(tamanho_amostral)
            resultado["benchmark"] = benchmark
            if benchmark["gpu_segundos"] >= 0.8 * benchmark["cpu_segundos"]:
                resultado["motivo"] = "A medição local não mostrou ganho GPU de pelo menos 20%."
                return resultado
    except Exception as condicao:
        resultado["motivo"] = "GPU não utilizável; processamento pela CPU."
        resultado["detalhes_tecnicos"] = str(condicao)
        return resultado
    resultado.update(
        backend="gpu",
        dispositivo=dispositivo,
        motivo="GPU solicitada explicitamente e runtime validado."
        if preferencia == "gpu"
        else "A medição local mostrou ganho GPU superior a 20% nas reduções.",
    )
    return resultado
