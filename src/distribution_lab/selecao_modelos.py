"""Seleção auditável de alternativas por aderência e esforço observado."""

import math

AVISO_SELECAO = (
    "Proximidade de critério e KS é operacional: não demonstra equivalência das distribuições "
    "nem adequação absoluta. Menor tempo e menos avaliações referem-se a esta execução; "
    "não medem dificuldade matemática ou desempenho universal."
)
CRITERIOS = {"aic", "aicc", "bic", "objetivo", "distancia"}


def _numero(valor, inteiro=False):
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor):
        return None
    if inteiro and (valor < 0 or not float(valor).is_integer()):
        return None
    return valor


def normalizar_politica(tolerancias=None, tolerancia_ks=0.01):
    if tolerancias is not None and not isinstance(tolerancias, dict):
        raise ValueError("Tolerâncias de alternativas devem ser um mapa por critério.")
    efetivas = {"aic": 2.0, "aicc": 2.0}
    for criterio, valor in (tolerancias or {}).items():
        if criterio not in CRITERIOS or _numero(valor) is None or valor < 0:
            raise ValueError("Use critérios conhecidos e tolerâncias finitas não negativas.")
        efetivas[criterio] = float(valor)
    if _numero(tolerancia_ks) is None or not 0 <= tolerancia_ks <= 1:
        raise ValueError("A tolerância KS das alternativas deve estar entre zero e um.")
    return {"tolerancias_criterio": efetivas, "tolerancia_ks": float(tolerancia_ks)}


def _diferenca(primeiro, segundo):
    if primeiro is None or segundo is None:
        return None
    valor = abs(primeiro - segundo)
    return valor if math.isfinite(valor) else None


def _proximo(valor, tolerancia):
    return (
        valor is not None
        and tolerancia is not None
        and (valor <= tolerancia or math.isclose(valor, tolerancia, rel_tol=1e-12, abs_tol=1e-15))
    )


def _ks(ajuste):
    valor = _numero((ajuste.get("diagnosticos", {}).get("ks") or {}).get("estatistica"))
    return valor if valor is not None and 0 <= valor <= 1 else None


def _comparar(candidata, superior, criterio, limite, tolerancia_ks, posicao_superior):
    tempo_candidata = _numero(candidata.get("duracao_segundos"))
    tempo_superior = _numero(superior.get("duracao_segundos"))
    avaliacoes_candidata = _numero(candidata.get("avaliacoes"), inteiro=True)
    avaliacoes_superior = _numero(superior.get("avaliacoes"), inteiro=True)
    parametros_candidata = _numero(candidata.get("parametros_livres"), inteiro=True)
    parametros_superior = _numero(superior.get("parametros_livres"), inteiro=True)
    delta = _diferenca(_numero(candidata.get(criterio)), _numero(superior.get(criterio)))
    diferenca_ks = _diferenca(_ks(candidata), _ks(superior))
    return {
        "superior": superior["familia"],
        "posicao_superior": posicao_superior,
        "delta_criterio": delta,
        "diferenca_ks": diferenca_ks,
        "tempo_candidata": tempo_candidata,
        "tempo_superior": tempo_superior,
        "avaliacoes_candidata": avaliacoes_candidata,
        "avaliacoes_superior": avaliacoes_superior,
        "parametros_candidata": parametros_candidata,
        "parametros_superior": parametros_superior,
        "criterio_proximo": _proximo(delta, limite),
        "ks_proximo": _proximo(diferenca_ks, tolerancia_ks),
        "tempo_menor": (
            tempo_candidata is not None
            and tempo_superior is not None
            and 0 < tempo_candidata < tempo_superior
        ),
        "avaliacoes_menores": (
            avaliacoes_candidata is not None
            and avaliacoes_superior is not None
            and avaliacoes_candidata < avaliacoes_superior
        ),
        "parametros_nao_maiores": (
            parametros_candidata is not None
            and parametros_superior is not None
            and parametros_candidata <= parametros_superior
        ),
    }


def avaliar_alternativas(grupo, tolerancias=None, tolerancia_ks=0.01):
    politica = normalizar_politica(tolerancias, tolerancia_ks)
    criterio = grupo["criterio"]
    limite = politica["tolerancias_criterio"].get(criterio)
    candidatos = []
    mensagens = {
        "criterio_proximo": "Critério não próximo de todas as posições superiores ou indisponível.",
        "ks_proximo": "KS não próximo de todas as posições superiores ou indisponível.",
        "tempo_menor": "Tempo não estritamente menor que todas as superiores ou indisponível.",
        "avaliacoes_menores": (
            "Avaliações não estritamente menores que todas as superiores ou indisponíveis."
        ),
        "parametros_nao_maiores": (
            "Mais parâmetros livres que alguma superior ou contagem indisponível."
        ),
    }
    for indice, candidata in enumerate(grupo["ajustes"][:4]):
        comparacoes = [
            _comparar(candidata, superior, criterio, limite, tolerancia_ks, posicao + 1)
            for posicao, superior in enumerate(grupo["ajustes"][:indice])
        ]
        motivos = [
            mensagem
            for chave, mensagem in mensagens.items()
            if any(not comparacao[chave] for comparacao in comparacoes)
        ]
        if indice and limite is None:
            motivos.insert(0, "Tolerância não configurada para este critério.")
        selecionado = not motivos
        candidatos.append(
            {
                "familia": candidata["familia"],
                "posicao": indice + 1,
                "papel": "vencedora" if indice == 0 else "alternativa",
                "selecionado": selecionado,
                "motivos": motivos
                or (
                    ["Primeira colocada elegível pelo critério deste grupo."]
                    if indice == 0
                    else ["Todas as condições operacionais foram satisfeitas."]
                ),
                "comparacoes": comparacoes,
            }
        )
    return {
        "criterio": criterio,
        "tolerancia_criterio": limite,
        "tolerancia_ks": politica["tolerancia_ks"],
        "aviso": AVISO_SELECAO,
        "candidatos": candidatos,
    }


def interpretar_tolerancias(valores):
    tolerancias = {}
    for valor in valores:
        try:
            criterio, numero = valor.split("=", 1)
            if criterio in tolerancias:
                raise ValueError("Critério repetido.")
            tolerancias[criterio] = float(numero)
        except ValueError as condicao:
            raise ValueError(
                "Informe cada tolerância como CRITERIO=VALOR, sem repetir critérios."
            ) from condicao
    normalizar_politica(tolerancias)
    return tolerancias
