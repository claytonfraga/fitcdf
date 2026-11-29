"""Significado de parâmetros e métricas, compartilhado por console, Markdown e JSON."""

__all__ = [
    "SIGNIFICADO_METRICAS",
    "SIGNIFICADO_PARAMETROS",
    "descrever_metricas_modelo",
    "descrever_parametros_modelo",
    "obter_significado_parametro",
]

# Somente significados válidos independentemente da família ficam neste mapa.
SIGNIFICADO_PARAMETROS = {
    "loc": (
        "Localização (loc)",
        "Deslocamento horizontal da distribuição; não representa necessariamente sua média.",
    ),
    "scale": (
        "Escala (scale)",
        "Fator positivo de escala horizontal; não representa necessariamente o desvio padrão.",
    ),
    "trunc_esq": (
        "Limiar de truncamento à esquerda",
        "A distribuição observada é condicionada a valores acima deste limiar.",
    ),
    "trunc_dir": (
        "Limiar de truncamento à direita",
        "A distribuição observada é condicionada a valores abaixo deste limiar.",
    ),
}

SIGNIFICADOS_POR_FAMILIA = {
    "norm": {
        "loc": ("Média da Normal (loc)", "Média e centro de simetria da distribuição Normal."),
        "scale": ("Desvio padrão da Normal (scale)", "Desvio padrão da distribuição Normal."),
    },
    "expon": {
        "loc": ("Origem da Exponencial (loc)", "Limite inferior da distribuição Exponencial."),
        "scale": ("Escala da Exponencial (scale)", "Inverso da taxa da distribuição Exponencial."),
    },
    "weibull_min": {
        "c": (
            "Forma da Weibull (c)",
            "Expoente de forma da Weibull: abaixo de 1 a taxa de falha decresce; "
            "em 1 é constante; acima de 1 cresce.",
        ),
        "loc": ("Origem da Weibull (loc)", "Limite inferior da Weibull não truncada."),
        "scale": (
            "Escala da Weibull (scale)",
            "Distância da origem ao quantil de aproximadamente 63,2% da Weibull não truncada.",
        ),
    },
    "weibull_max": {
        "c": ("Forma da Weibull refletida (c)", "Expoente de forma da Weibull refletida."),
        "loc": ("Limite superior da Weibull refletida (loc)", "Extremo superior do suporte."),
    },
    "dweibull": {
        "c": ("Forma da Weibull dupla (c)", "Expoente de forma da Weibull contínua bilateral."),
    },
    "invweibull": {
        "c": ("Forma da Weibull inversa (c)", "Controla a cauda da Weibull inversa ou Fréchet."),
    },
    "exponweib": {
        "a": ("Potência da acumulada (a)", "Eleva a função acumulada da Weibull a esta potência."),
        "c": ("Forma da Weibull de base (c)", "Expoente da Weibull usada na acumulada de base."),
    },
    "genhyperbolic": {
        "p": (
            "Parâmetro de cauda (p)",
            "Parâmetro de cauda da hiperbólica generalizada; pode ser negativo.",
        ),
        "a": (
            "Parâmetro de forma (a)",
            "Controla a forma em conjunto com o parâmetro de assimetria.",
        ),
        "b": (
            "Parâmetro de assimetria (b)",
            "Controla a assimetria, sujeito à restrição conjunta com a.",
        ),
    },
    "crystalball": {
        "beta": (
            "Transição entre núcleo e cauda (beta)",
            "Distância padronizada até a transição entre núcleo gaussiano "
            "e cauda em lei de potência.",
        ),
        "m": (
            "Expoente da cauda (m)",
            "Expoente da lei de potência da cauda; deve ser maior que 1.",
        ),
    },
    "bradford": {
        "c": ("Forma de Bradford (c)", "Controla o decaimento da densidade no intervalo limitado."),
    },
    "burr": {
        "c": ("Primeira forma de Burr III (c)", "Expoente de forma específico da Burr III."),
        "d": ("Segunda forma de Burr III (d)", "Potência de forma específica da Burr III."),
    },
    "burr12": {
        "c": ("Primeira forma de Burr XII (c)", "Expoente de forma específico da Burr XII."),
        "d": ("Segunda forma de Burr XII (d)", "Controla a potência da sobrevivência da Burr XII."),
    },
    "fisk": {
        "c": ("Forma da log-logística (c)", "Expoente de forma da distribuição log-logística."),
    },
    "genextreme": {
        "c": (
            "Forma de valores extremos (c)",
            "Controla cauda e suporte na convenção de sinal do SciPy.",
        ),
    },
    "genhalflogistic": {
        "c": (
            "Forma da meia-logística generalizada (c)",
            "Controla forma e suporte desta família.",
        ),
    },
    "fatiguelife": {
        "c": ("Forma de Birnbaum–Saunders (c)", "Parâmetro de forma da distribuição de fadiga."),
    },
    "gamma": {
        "a": ("Forma da Gama (a)", "Parâmetro positivo de forma da distribuição Gama."),
    },
    "gengamma": {
        "a": (
            "Primeira forma da Gama generalizada (a)",
            "Parâmetro positivo da Gama generalizada.",
        ),
        "c": ("Expoente da Gama generalizada (c)", "Expoente de transformação, diferente de zero."),
    },
    "beta": {
        "a": ("Primeira forma da Beta (a)", "Expoente associado à extremidade inferior da Beta."),
        "b": ("Segunda forma da Beta (b)", "Expoente associado à extremidade superior da Beta."),
    },
    "betaprime": {
        "a": ("Primeira forma da Beta prima (a)", "Parâmetro positivo de forma da Beta prima."),
        "b": (
            "Segunda forma da Beta prima (b)",
            "Parâmetro positivo que controla a cauda superior.",
        ),
    },
    "alpha": {
        "a": (
            "Forma da distribuição Alfa (a)",
            "Parâmetro da distribuição Alfa do SciPy, distinta da alfa-estável.",
        ),
    },
    "argus": {
        "chi": (
            "Forma da ARGUS (chi)",
            "Controla a forma da densidade ARGUS no intervalo limitado.",
        ),
    },
    "lognorm": {
        "s": ("Desvio padrão em log-escala (s)", "Desvio padrão de log(X - loc) na lognormal."),
    },
    "exponnorm": {
        "K": (
            "Razão de escalas (K)",
            "Razão entre a escala exponencial e o desvio padrão do núcleo normal.",
        ),
        "loc": (
            "Média do núcleo normal (loc)",
            "Média do componente normal; não é a média da soma.",
        ),
        "scale": (
            "Desvio padrão do núcleo normal (scale)",
            "Desvio padrão do componente normal; não é o desvio padrão da soma.",
        ),
    },
    "erlang": {
        "a": ("Forma inteira da Erlang (a)", "Número inteiro positivo de estágios exponenciais."),
    },
    "t": {
        "df": (
            "Graus de liberdade (df)",
            "Graus de liberdade que controlam as caudas da t de Student.",
        ),
    },
    "chi": {
        "df": (
            "Graus de liberdade da Qui (df)",
            "Graus de liberdade positivos da distribuição Qui.",
        ),
    },
    "chi2": {
        "df": (
            "Graus de liberdade do Qui-quadrado (df)",
            "Graus de liberdade positivos do Qui-quadrado.",
        ),
    },
    "f": {
        "dfn": ("Graus de liberdade do numerador (dfn)", "Graus de liberdade do numerador da F."),
        "dfd": (
            "Graus de liberdade do denominador (dfd)",
            "Graus de liberdade do denominador da F.",
        ),
    },
    "poisson": {
        "mu": ("Média da Poisson (mu)", "Número médio de ocorrências da distribuição Poisson."),
    },
}

for familia_bernoulli in ("bernoulli", "binom", "nbinom", "geom"):
    SIGNIFICADOS_POR_FAMILIA.setdefault(familia_bernoulli, {})["p"] = (
        "Probabilidade de sucesso (p)",
        "Probabilidade de sucesso de um ensaio de Bernoulli.",
    )
for familia_weibull_truncada in (
    "weibull_2p_trunc_esq",
    "weibull_2p_trunc_dir",
    "weibull_3p_trunc_esq",
    "weibull_3p_trunc_dir",
):
    SIGNIFICADOS_POR_FAMILIA[familia_weibull_truncada] = {
        "c": (
            "Forma da Weibull de base (c)",
            "Forma da Weibull antes do condicionamento pelo truncamento.",
        ),
        "loc": (
            "Origem da Weibull de base (loc)",
            "Origem da Weibull antes do truncamento; pode diferir do limite observado.",
        ),
        "scale": (
            "Escala da Weibull de base (scale)",
            "Escala antes do truncamento; não é necessariamente um quantil "
            "da distribuição condicionada.",
        ),
    }


def obter_significado_parametro(nome, familia=None):
    """Resolver semântica por família; letras isoladas não definem significado."""
    especificos = SIGNIFICADOS_POR_FAMILIA.get(familia, {})
    return (
        especificos.get(nome)
        or SIGNIFICADO_PARAMETROS.get(nome)
        or (
            f"Parâmetro ({nome})",
            "Parâmetro específico desta família no SciPy; significado não catalogado.",
        )
    )


SIGNIFICADO_METRICAS = {
    "log_verossimilhanca": (
        "Log-verossimilhança (log L)",
        "Soma de log f(xᵢ|θ̂) na amostra; maior (menos negativo) indica ajuste bruto melhor, "
        "sem penalizar complexidade.",
    ),
    "parametros_livres": (
        "Parâmetros livres (k)",
        "Quantidade de parâmetros estimados nos dados; parâmetros fixados não contam.",
    ),
    "aic": (
        "AIC = 2k − 2·log L",
        "Perda relativa de informação de Kullback–Leibler penalizada por k; menor é melhor [R10].",
    ),
    "aicc": (
        "AICc = AIC + 2k(k+1)/(n−k−1)",
        "AIC corrigido para amostras pequenas; indefinido se n ≤ k+1; menor é melhor [R10].",
    ),
    "bic": (
        "BIC = k·ln(n) − 2·log L",
        "Critério de Schwarz; penaliza mais a complexidade que o AIC; menor é melhor [R10].",
    ),
    "diferenca": (
        "Δ = critério − mínimo",
        "Distância para o 1º colocado: Δ<2 suporte substancial; 4–7 bem menor; "
        ">10 essencialmente nenhum [R10].",
    ),
    "suporte_relativo": (
        "Peso de Akaike (wᵢ)",
        "exp(−Δᵢ/2)/Σexp(−Δⱼ/2): suporte relativo entre os candidatos avaliados; "
        "não é probabilidade de o modelo ser verdadeiro [R10].",
    ),
    "ks": (
        "Kolmogorov–Smirnov (D)",
        "Maior distância vertical |Fₙ(x) − F̂(x)| entre ECDF e CDF ajustada; de 0 a 1; "
        "menor é melhor; sem valor-p com parâmetros estimados [R5].",
    ),
    "cvm": (
        "Cramér–von Mises (W²)",
        "Distância quadrática integrada entre ECDF e CDF ajustada em toda a amostra; "
        "menor é melhor [R2].",
    ),
    "ad": (
        "Anderson–Darling (A²)",
        "Como W², mas com peso maior nas caudas; sensível a desvios nos extremos; "
        "menor é melhor [R2].",
    ),
    "qui_quadrado": (
        "Qui-quadrado (χ²)",
        "Σ(Oⱼ − Eⱼ)²/Eⱼ em classes equiprováveis do modelo; menor indica contagens "
        "mais próximas; descritivo, sem valor-p automático.",
    ),
    "avaliacoes": (
        "Avaliações do otimizador",
        "Número de avaliações da função-objetivo até a parada do otimizador.",
    ),
    "duracao_segundos": (
        "Duração (s)",
        "Tempo de relógio gasto pelo processo isolado que ajustou esta família.",
    ),
}


def descrever_parametros_modelo(parametros, limites, familia=None):
    """Listar cada parâmetro com rótulo, significado, valor, limites e natureza."""
    limites = limites or {}
    descricoes = []
    for nome, valor in (parametros or {}).items():
        rotulo, significado = obter_significado_parametro(nome, familia)
        intervalo = limites.get(nome)
        fixo = bool(intervalo) and intervalo[0] == intervalo[1]
        descricoes.append(
            {
                "parametro": nome,
                "rotulo": rotulo,
                "significado": significado,
                "valor": valor,
                "limites": list(intervalo) if intervalo else None,
                "natureza": "fixo" if fixo else "livre",
            }
        )
    return descricoes


def descrever_metricas_modelo(tentativa, ajuste_ranking=None):
    """Listar cada métrica calculada com rótulo, valor e significado."""
    ajuste_ranking = ajuste_ranking or {}
    diagnosticos = tentativa.get("diagnosticos") or {}
    valores = {
        chave: tentativa.get(chave)
        for chave in (
            "log_verossimilhanca",
            "parametros_livres",
            "aic",
            "aicc",
            "bic",
            "avaliacoes",
            "duracao_segundos",
        )
    }
    valores["diferenca"] = ajuste_ranking.get("diferenca")
    valores["suporte_relativo"] = ajuste_ranking.get("suporte_relativo")
    for chave in ("ks", "cvm", "ad", "qui_quadrado"):
        valores[chave] = (diagnosticos.get(chave) or {}).get("estatistica")
    return [
        {"chave": chave, "rotulo": rotulo, "valor": valores.get(chave), "significado": texto}
        for chave, (rotulo, texto) in SIGNIFICADO_METRICAS.items()
    ]
