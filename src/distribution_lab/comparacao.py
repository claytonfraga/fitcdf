"""Execução isolada de tentativas, limites reais e contabilidade completa."""

import hashlib
import math
import multiprocessing
import os
import signal
import struct
import time
import uuid
import zlib
from collections import Counter, deque
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any

from threadpoolctl import threadpool_limits

from distribution_lab.catalogo import (
    FamiliaDistribuicao,
    instantaneo_catalogo,
    listar_familias_disponiveis,
)
from distribution_lab.classificacao import classificar_ajustes
from distribution_lab.diagnosticos import calibrar_aderencia
from distribution_lab.poisson_binomial import ajustar_poisson_binomial
from distribution_lab.provedor_scipy import ajustar_familia
from distribution_lab.selecao_modelos import avaliar_alternativas, normalizar_politica

__all__ = ["comparar_distribuicoes"]


def encerrar_processo(processo):
    """Encerrar sem espera ilimitada, inclusive quando SIGTERM é ignorado."""
    if processo.pid is None:
        return {"encerramento": "nao_iniciado", "encerramento_confirmado": True}
    processo.join(timeout=0.05)
    acao = "concluido"
    if processo.is_alive():
        acao = "terminate"
        processo.terminate()
        processo.join(timeout=0.3)
    if processo.is_alive():
        acao = "kill"
        processo.kill()
        processo.join(timeout=1)
    return {"encerramento": acao, "encerramento_confirmado": not processo.is_alive()}


def resolver_tempo_limite(solicitado):
    if solicitado is None:
        return 600.0
    if not math.isfinite(solicitado) or solicitado <= 0:
        raise ValueError("O tempo limite deve ser positivo e finito; teto: 600 segundos.")
    return min(float(solicitado), 600.0)


METODOS = ("verossimilhanca", "momentos", "quantis", "distancia", "espacamentos")


def resolver_trabalhadores(trabalhadores):
    if trabalhadores is None:
        disponiveis = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else (os.cpu_count() or 1)
        )
        return min(8, disponiveis)
    if not isinstance(trabalhadores, int) or not 1 <= trabalhadores <= 32:
        raise ValueError("Use de 1 a 32 trabalhadores.")
    return trabalhadores


def executar_tentativa(
    conexao,
    familia,
    observacoes,
    metodo,
    semente,
    orcamento,
    limites,
    replicas_aderencia=0,
    acelerador="auto",
    ensaios_poisson_binomial=None,
    probabilidades_poisson_binomial=None,
):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "pthread_sigmask"):
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})

    inicio_tentativa = time.monotonic()
    marcos: list[dict[str, Any]] = []

    def informar_subetapa(evento):
        decorrido = time.monotonic() - inicio_tentativa
        if not marcos or marcos[-1]["etapa"] != evento["etapa"]:
            marcos.append({"etapa": evento["etapa"], "inicio": decorrido})
        conexao.send({"tipo_evento": "subetapa", **evento, "decorrido_segundos": decorrido})

    try:
        with threadpool_limits(limits=1):
            if familia.identificador == "poisson_binom":
                resultado = ajustar_poisson_binomial(
                    observacoes,
                    metodo,
                    semente,
                    orcamento,
                    numero_ensaios=ensaios_poisson_binomial,
                    probabilidades=probabilidades_poisson_binomial,
                    progresso=informar_subetapa,
                    acelerador=acelerador,
                )
            else:
                resultado = ajustar_familia(
                    familia,
                    observacoes,
                    metodo,
                    semente,
                    orcamento,
                    limites,
                    progresso=informar_subetapa,
                    acelerador=acelerador,
                )
        if replicas_aderencia and resultado["estado"] == "ajustada" and resultado["elegivel"]:
            informar_subetapa(
                {
                    "familia": familia.identificador,
                    "nome": familia.nome,
                    "metodo": metodo,
                    "etapa": "bootstrap",
                    "replicas_solicitadas": replicas_aderencia,
                }
            )
            with threadpool_limits(limits=1):
                resultado["diagnosticos"] = calibrar_aderencia(
                    observacoes,
                    familia,
                    resultado["parametros"],
                    metodo,
                    semente,
                    orcamento,
                    limites,
                    replicas_aderencia,
                    config_poisson={
                        "numero_ensaios": ensaios_poisson_binomial,
                        "probabilidades": probabilidades_poisson_binomial,
                    }
                    if familia.identificador == "poisson_binom"
                    else None,
                    parametros_livres=resultado["parametros_livres"],
                    acelerador=acelerador,
                )
    except Exception as condicao:
        resultado = {
            "estado": "falhou",
            "motivo": str(condicao)[:1000]
            if isinstance(condicao, ValueError)
            else "O provedor não conseguiu ajustar esta família; consulte os detalhes técnicos.",
            "elegivel": False,
            "detalhes_tecnicos": str(condicao)[:1000],
        }
    fim_tentativa = time.monotonic() - inicio_tentativa
    resultado["tempos_etapas"] = [
        {
            "etapa": marco["etapa"],
            "duracao_segundos": (
                marcos[indice + 1]["inicio"] if indice + 1 < len(marcos) else fim_tentativa
            )
            - marco["inicio"],
        }
        for indice, marco in enumerate(marcos)
    ]
    try:
        conexao.send(resultado)
    finally:
        conexao.close()


def comparar_distribuicoes(
    observacoes,
    *,
    familias=None,
    tipo="ambos",
    metodo="verossimilhanca",
    criterio="aic",
    trabalhadores=2,
    tempo_limite=None,
    semente=20261028,
    orcamento=6000,
    limites=None,
    excluidas=None,
    progresso=None,
    replicas_aderencia=0,
    progresso_subetapa=None,
    acelerador="auto",
    ensaios_poisson_binomial=None,
    probabilidades_poisson_binomial=None,
    registrar_evento=None,
    contexto_execucao=None,
    tolerancias_alternativas=None,
    tolerancia_ks_alternativas=0.01,
):
    if len(observacoes) < 2 or not all(math.isfinite(valor) for valor in observacoes):
        raise ValueError("Informe pelo menos duas observações finitas, sem valores ausentes.")
    if min(observacoes) == max(observacoes):
        raise ValueError("A amostra é constante; a comparação automática exige variabilidade.")
    if tipo not in {"continuo", "discreto", "ambos"}:
        raise ValueError("Tipo de dado desconhecido.")
    observacoes_inteiras = all(float(valor).is_integer() for valor in observacoes)
    if metodo not in (*METODOS, "todos") or criterio not in {"aic", "aicc", "bic"}:
        raise ValueError("Método ou critério de classificação desconhecido.")
    politica_alternativas = normalizar_politica(
        tolerancias_alternativas, tolerancia_ks_alternativas
    )
    trabalhadores = resolver_trabalhadores(trabalhadores)
    if acelerador not in {"auto", "cpu", "gpu"}:
        raise ValueError("O acelerador deve ser auto, cpu ou gpu.")
    prazo_solicitado = tempo_limite
    tempo_limite = resolver_tempo_limite(tempo_limite)
    if orcamento < 100 or not isinstance(semente, int) or semente < 0:
        raise ValueError(
            "Use orçamento de pelo menos 100 avaliações e semente inteira não negativa."
        )
    if not isinstance(replicas_aderencia, int) or replicas_aderencia < 0:
        raise ValueError("O número de réplicas de aderência deve ser inteiro não negativo.")
    catalogo = listar_familias_disponiveis()
    identificadores = {familia.identificador for familia in catalogo}
    identificadores_selecionados = set(familias) if familias else identificadores
    excluidas = set(excluidas or [])
    desconhecidas = (
        identificadores_selecionados | excluidas | set(limites or {})
    ) - identificadores
    if desconhecidas:
        raise ValueError("Famílias desconhecidas: " + ", ".join(sorted(desconhecidas)))
    for configuracao in (limites or {}).values():
        if not isinstance(configuracao, dict):
            raise ValueError("Cada família deve definir um objeto com limites por parâmetro.")
        for intervalo in configuracao.values():
            if (
                not isinstance(intervalo, (list, tuple))
                or len(intervalo) != 2
                or not all(
                    isinstance(valor, (int, float)) and math.isfinite(valor) for valor in intervalo
                )
                or intervalo[0] > intervalo[1]
            ):
                raise ValueError("Cada limite deve conter dois números finitos em ordem crescente.")
    selecionadas = [
        familia
        for familia in catalogo
        if familia.identificador in identificadores_selecionados - excluidas
        and (tipo == "ambos" or familia.tipo == tipo)
    ]
    if not selecionadas:
        raise ValueError("Nenhuma família selecionada; confira tipo, inclusões e exclusões.")
    metodos = METODOS if metodo == "todos" else (metodo,)
    fila = deque((familia, metodo_atual) for familia in selecionadas for metodo_atual in metodos)
    total = len(fila)
    tentativas = []
    ativos: list[tuple[BaseProcess, Connection, FamiliaDistribuicao, str, float]] = []
    interrompida = False
    registros_ativos: dict[tuple[str, str], dict[str, Any]] = {}
    resumo_amostra = hashlib.sha256(
        b"".join(struct.pack("!d", float(valor)) for valor in observacoes)
    ).hexdigest()

    def auditar(evento, **dados):
        if registrar_evento:
            registrar_evento(evento, **{**(contexto_execucao or {}), **dados})

    # O relógio do CLI usa uma thread. Não fazer fork do pai com locks ativos.
    # Um servidor novo pré-carrega somente o provedor numérico, com BLAS limitado.
    metodos_disponiveis = multiprocessing.get_all_start_methods()
    metodo_processos = "forkserver" if "forkserver" in metodos_disponiveis else "spawn"
    for variavel in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variavel] = "1"
    contexto = (
        multiprocessing.get_context("forkserver")
        if metodo_processos == "forkserver"
        else multiprocessing.get_context("spawn")
    )
    if metodo_processos == "forkserver":
        contexto.set_forkserver_preload(["numpy", "scipy.stats"])

    def registrar(familia, metodo_atual, resultado):
        contexto_tentativa = registros_ativos.get((familia.identificador, metodo_atual), {})
        resultado.setdefault(
            "id_tentativa", contexto_tentativa.get("id_tentativa", uuid.uuid4().hex)
        )
        resultado.setdefault("pid", contexto_tentativa.get("pid"))
        resultado.update(
            {
                "familia": familia.identificador,
                "nome": familia.nome,
                "tipo": familia.tipo,
                "metodo": metodo_atual,
            }
        )
        auditar(
            "tentativa_fim",
            familia=familia.identificador,
            metodo=metodo_atual,
            **{
                chave: resultado[chave]
                for chave in (
                    "estado",
                    "motivo",
                    "duracao_segundos",
                    "ultima_etapa",
                    "id_tentativa",
                    "pid",
                )
                if chave in resultado
            },
        )
        tentativas.append(resultado)
        if progresso:
            progresso(len(tentativas), total, resultado)

    try:
        while fila or ativos:
            while fila and len(ativos) < trabalhadores:
                familia, metodo_atual = fila.popleft()
                if familia.tipo == "discreto" and not observacoes_inteiras:
                    registrar(
                        familia,
                        metodo_atual,
                        {
                            "estado": "incompativel",
                            "motivo": "A família tem suporte inteiro e a amostra contém "
                            "valores não inteiros; nenhuma observação foi arredondada.",
                            "criterios_decisao": [
                                {
                                    "codigo": "suporte_inteiro",
                                    "bloqueante": True,
                                    "severidade": "erro",
                                    "regra": "Esta família exige observações inteiras: "
                                    "a contagem de valores fracionários deve ser zero.",
                                    "evidencia": "A amostra contém observações fracionárias; "
                                    "os dados foram preservados sem arredondamento.",
                                    "atendido": False,
                                    "observacoes_fracionarias": sum(
                                        not float(valor).is_integer() for valor in observacoes
                                    ),
                                    "tamanho_amostral": len(observacoes),
                                    "limiar": 0,
                                }
                            ],
                        },
                    )
                    continue
                if metodo_atual not in familia.metodos:
                    registrar(
                        familia,
                        metodo_atual,
                        {
                            "estado": "metodo_indisponivel",
                            "motivo": familia.observacao
                            if not familia.metodos
                            else "Método ainda não validado para esta família e natureza de dado.",
                        },
                    )
                    continue
                leitura, escrita = contexto.Pipe(duplex=False)
                semente_familia = semente + zlib.crc32(
                    (familia.identificador + metodo_atual).encode()
                )
                processo: BaseProcess = contexto.Process(
                    target=executar_tentativa,
                    args=(
                        escrita,
                        familia,
                        observacoes,
                        metodo_atual,
                        semente_familia,
                        orcamento,
                        (limites or {}).get(familia.identificador, {}),
                        replicas_aderencia,
                        acelerador,
                        ensaios_poisson_binomial,
                        probabilidades_poisson_binomial,
                    ),
                )
                inicio = time.monotonic()
                ativos.append((processo, leitura, familia, metodo_atual, inicio))
                mascara_anterior = (
                    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
                    if hasattr(signal, "pthread_sigmask")
                    else None
                )
                try:
                    processo.start()
                except PermissionError:
                    if metodo_processos != "forkserver":
                        raise
                    # Alguns ambientes restringem os sockets locais do forkserver.
                    # Spawn preserva o isolamento sem fazer fork do pai com threads.
                    ativos.pop()
                    leitura.close()
                    fila.appendleft((familia, metodo_atual))
                    contexto = multiprocessing.get_context("spawn")
                    metodo_processos = "spawn"
                    continue
                finally:
                    escrita.close()
                    if mascara_anterior is not None:
                        signal.pthread_sigmask(signal.SIG_SETMASK, mascara_anterior)
                chave = (familia.identificador, metodo_atual)
                registros_ativos[chave] = {
                    "id_tentativa": uuid.uuid4().hex,
                    "pid": processo.pid,
                    "semente": semente_familia,
                    "tamanho_amostral": len(observacoes),
                    "sha256_amostra": resumo_amostra,
                    "orcamento": orcamento,
                    "limites": (limites or {}).get(familia.identificador, {}),
                    "replicas_aderencia": replicas_aderencia,
                    "acelerador": acelerador,
                    "trabalhadores": trabalhadores,
                    "limite_solicitado_segundos": prazo_solicitado,
                    "limite_segundos": tempo_limite,
                    "ultima_etapa": "inicializacao",
                }
                auditar(
                    "tentativa_inicio",
                    familia=familia.identificador,
                    metodo=metodo_atual,
                    **registros_ativos[chave],
                )
            for item in list(ativos):
                processo, leitura, familia, metodo_atual, inicio = item
                decorrido = time.monotonic() - inicio
                resultado: dict[str, Any] | None = None
                chave = (familia.identificador, metodo_atual)
                registro = registros_ativos[chave]
                if decorrido >= tempo_limite:
                    encerramento = encerrar_processo(processo)
                    auditar(
                        "timeout",
                        familia=familia.identificador,
                        metodo=metodo_atual,
                        duracao_segundos=decorrido,
                        motivo="limite_por_tentativa",
                        **registro,
                        **encerramento,
                    )
                    resultado = {
                        "estado": "tempo_esgotado",
                        "motivo": f"Prazo de {tempo_limite:g} segundos excedido na etapa "
                        f"{registro['ultima_etapa']}; tentativa encerrada e fila mantida.",
                        "elegivel": False,
                        **encerramento,
                    }
                elif leitura.poll():
                    try:
                        resultado = leitura.recv()
                        if resultado.get("tipo_evento") == "subetapa":
                            registro["ultima_etapa"] = resultado["etapa"]
                            if "avaliacoes" in resultado:
                                registro["avaliacoes"] = resultado["avaliacoes"]
                            auditar(
                                "subetapa",
                                familia=familia.identificador,
                                metodo=metodo_atual,
                                **registro,
                            )
                            if progresso_subetapa:
                                progresso_subetapa(resultado)
                            continue
                    except EOFError:
                        resultado = {
                            "estado": "falhou",
                            "motivo": "O trabalhador encerrou sem resultado.",
                        }
                elif not processo.is_alive():
                    resultado = {
                        "estado": "falhou",
                        "motivo": "O trabalhador encerrou sem resultado.",
                    }
                if resultado is not None:
                    encerramento_final = encerrar_processo(processo)
                    if not encerramento_final["encerramento_confirmado"]:
                        raise RuntimeError(
                            "Não foi possível confirmar o encerramento do trabalhador."
                        )
                    resultado.update(id_tentativa=registro["id_tentativa"], pid=registro["pid"])
                    leitura.close()
                    resultado["duracao_segundos"] = decorrido
                    resultado["ultima_etapa"] = registro["ultima_etapa"]
                    registrar(familia, metodo_atual, resultado)
                    ativos.remove(item)
            if ativos:
                time.sleep(0.005)
    except KeyboardInterrupt:
        interrompida = True
        concluidas = {(tentativa["familia"], tentativa["metodo"]) for tentativa in tentativas}
        for familia in selecionadas:
            for metodo_atual in metodos:
                if (familia.identificador, metodo_atual) not in concluidas:
                    registrar(
                        familia,
                        metodo_atual,
                        {"estado": "cancelada", "motivo": "Análise interrompida pelo usuário."},
                    )
    finally:
        for processo, leitura, _familia, _metodo_atual, _inicio in ativos:
            encerramento = encerrar_processo(processo)
            auditar("limpeza_trabalhador", pid=processo.pid, **encerramento)
            leitura.close()
    tentativas.sort(key=lambda resultado: (resultado["metodo"], resultado["familia"]))
    classificacoes = []
    for metodo_atual in metodos:
        for natureza in ("continuo", "discreto"):
            grupo = [
                resultado
                for resultado in tentativas
                if resultado["tipo"] == natureza and resultado["metodo"] == metodo_atual
            ]
            if not grupo:
                continue
            ordenacao = (
                criterio
                if metodo_atual == "verossimilhanca"
                else ("objetivo" if metodo_atual == "espacamentos" else "distancia")
            )
            for tentativa in grupo:
                valor_criterio = tentativa.get(ordenacao)
                if tentativa["estado"] == "ajustada" and (
                    valor_criterio is None or not math.isfinite(valor_criterio)
                ):
                    tentativa["elegivel"] = False
                    tentativa.setdefault("avisos", []).append(
                        "O critério de ordenação é indefinido para este ajuste; "
                        "confira tamanho amostral e parâmetros livres."
                    )
                    tentativa.setdefault("criterios_decisao", []).append(
                        {
                            "codigo": "criterio_finito",
                            "bloqueante": True,
                            "severidade": "erro",
                            "regra": "O critério de ordenação deve ser um número finito.",
                            "evidencia": "O critério solicitado está indefinido ou não é finito.",
                            "atendido": False,
                            "criterio": ordenacao,
                            "tamanho_amostral": len(observacoes),
                            "parametros_livres": tentativa.get("parametros_livres"),
                        }
                    )
            classificacoes.append(
                {
                    "tipo": natureza,
                    "metodo": metodo_atual,
                    "criterio": ordenacao,
                    "ajustes": classificar_ajustes(grupo, ordenacao),
                }
            )
    for classificacao in classificacoes:
        classificacao["selecao_modelos"] = avaliar_alternativas(
            classificacao, tolerancias_alternativas, tolerancia_ks_alternativas
        )
        auditar(
            "selecao_modelos",
            metodo=classificacao["metodo"],
            tipo=classificacao["tipo"],
            selecao=classificacao["selecao_modelos"],
        )
    return {
        "interrompida": interrompida,
        "catalogo": instantaneo_catalogo(),
        "configuracao": {
            "tipo": tipo,
            "avaliacao_tipo": {
                "politica": "avaliar_ambas" if tipo == "ambos" else "filtro_explicito",
                "observacoes_inteiras": observacoes_inteiras,
                "natureza_inferida": False,
                "comparacao_cruzada_aic": False,
            },
            "metodo": metodo,
            "criterio": criterio,
            "semente": semente,
            "politica_alternativas": politica_alternativas,
            "tolerancias_alternativas_solicitadas": tolerancias_alternativas,
            "tempo_limite": tempo_limite,
            "tempo_limite_solicitado": prazo_solicitado,
            "orcamento": orcamento,
            "trabalhadores": trabalhadores,
            "tamanho_amostral": len(observacoes),
            "replicas_aderencia": replicas_aderencia,
            "acelerador": acelerador,
            "execucao": {
                "modelo": "multiprocessing",
                "contexto": metodo_processos,
                "processos": trabalhadores,
                "threads_numericas_por_processo": 1,
                "ajuste": "cpu",
            },
        },
        "resumo": {
            "catalogadas": len(catalogo),
            "selecionadas": len(selecionadas),
            "nao_selecionadas": len(catalogo) - len(selecionadas),
            "ajustes_elegiveis": sum(len(grupo["ajustes"]) for grupo in classificacoes),
            "tentativas": total,
            "estados": dict(Counter(resultado["estado"] for resultado in tentativas)),
        },
        "classificacoes": classificacoes,
        "tentativas": tentativas,
        "aviso": "Classificação condicionada aos candidatos e aos limites de busca; "
        "não é probabilidade de o modelo ser verdadeiro. Famílias contínuas e discretas "
        "têm rankings separados: densidade e massa não permitem comparação direta de AIC. "
        "Métricas finitas não comprovam a natureza dos dados nem a adequação do modelo.",
    }
