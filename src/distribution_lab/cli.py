"""Comandos em português para catálogo e comparação automática."""

import argparse
import csv
import json
import sys
import time
import unicodedata
from pathlib import Path

from distribution_lab import __version__
from distribution_lab.aceleracao import detectar_aceleracao_sem_inicializar_cuda
from distribution_lab.acompanhamento import AcompanhamentoConsole
from distribution_lab.analise import analisar_dataset
from distribution_lab.apresentacao import (
    NOMES_METODOS,
    apresentar_analise,
    apresentar_catalogo,
    apresentar_classificacao,
)
from distribution_lab.catalogo import instantaneo_catalogo
from distribution_lab.comparacao import (
    METODOS,
    comparar_distribuicoes,
    resolver_tempo_limite,
    resolver_trabalhadores,
)
from distribution_lab.console import (
    formatar_duracao,
    formatar_parametro,
    largura_terminal,
    quebrar_linhas,
)
from distribution_lab.dados import (
    ler_dataset,
    resolver_diretorio_resultados,
    resolver_entrada_dataset,
    resumir_observacoes,
)
from distribution_lab.interface_console import (
    apresentar_resumo_dados,
    apresentar_subetapa,
    apresentar_tentativa,
    painel,
    permitir_cor,
    renderizar,
)
from distribution_lab.observabilidade import AuditoriaExecucao
from distribution_lab.plotagem import (
    MAXIMO_FAMILIAS,
    carregar_tentativas_de_resultado,
    plotar_distribuicoes,
)
from distribution_lab.relatorios import gerar_csv_resultados
from distribution_lab.selecao_modelos import interpretar_tolerancias

__all__ = ["main"]


class InterpretadorPortugues(argparse.ArgumentParser):
    def __init__(self, *argumentos, **opcoes):
        super().__init__(*argumentos, **opcoes)
        self._positionals.title = "Comandos e argumentos"
        self._optionals.title = "Opções"
        for acao in self._actions:
            if isinstance(acao, argparse._HelpAction):
                acao.help = "Mostrar esta ajuda e encerrar."

    def format_usage(self):
        return super().format_usage().replace("usage:", "Uso:")

    def format_help(self):
        return super().format_help().replace("usage:", "Uso:")

    def error(self, mensagem):
        self.print_usage(sys.stderr)
        self.exit(
            2,
            "Erro: argumentos inválidos ou incompletos. "
            "Consulte --help para opções e valores permitidos.\n",
        )


def adicionar_opcoes_comparacao(interpretador):
    interpretador.add_argument(
        "--tolerancia-criterio-alternativas",
        action="append",
        default=[],
        metavar="CRITERIO=VALOR",
        help="Proximidade para alternativas 2–4; repetível. "
        "Padrão: aic=2, aicc=2; demais critérios exigem configuração explícita.",
    )
    interpretador.add_argument(
        "--tolerancia-ks-alternativas",
        type=float,
        default=0.01,
        help="Diferença absoluta máxima entre KS das alternativas e superiores; padrão: 0.01.",
    )
    interpretador.add_argument(
        "--log", type=Path, help="Log JSONL de auditoria; padrão: logs/<execução>.jsonl."
    )
    interpretador.add_argument(
        "--replicas-aderencia",
        type=int,
        default=0,
        help="Réplicas de bootstrap com reestimação para valores-p; padrão: 0 (descritivo).",
    )
    interpretador.add_argument(
        "--tipo",
        choices=["continuo", "discreto", "ambos"],
        default="ambos",
        help="Filtro opcional; padrão: ambos, com rankings contínuo e discreto separados.",
    )
    interpretador.add_argument(
        "--familias",
        nargs="+",
        default=["todas"],
        help="Identificadores separados por espaço ou vírgula; padrão: todas.",
    )
    interpretador.add_argument(
        "--excluir", nargs="+", default=[], help="Famílias a excluir da análise."
    )
    interpretador.add_argument(
        "--metodo",
        choices=[*METODOS, "todos"],
        default="verossimilhanca",
        help="Critério de estimação; padrão: verossimilhanca.",
    )
    interpretador.add_argument(
        "--ordenar-por",
        choices=["aic", "aicc", "bic"],
        default="aic",
        help="Ranking de verossimilhança; padrão: aic.",
    )
    interpretador.add_argument(
        "--limite",
        type=int,
        default=0,
        help="Posições exibidas por ranking; padrão: 0 (mostrar todas do melhor ao pior).",
    )
    interpretador.add_argument(
        "--detalhes", action="store_true", help="Mostrar parâmetros, limites e todas as falhas."
    )
    interpretador.add_argument(
        "--tempo-limite",
        type=float,
        default=None,
        help="Segundos por tentativa, incluindo diagnósticos; padrão e teto: 600 (10 minutos).",
    )
    interpretador.add_argument(
        "--trabalhadores",
        type=int,
        default=None,
        help="Processos simultâneos, de 1 a 32; padrão: automático, até 8 CPUs.",
    )
    interpretador.add_argument(
        "--orcamento", type=int, default=6000, help="Avaliações por tentativa; padrão: 6000."
    )
    interpretador.add_argument(
        "--semente", type=int, default=20261028, help="Semente reproduzível do gerador aleatório."
    )
    interpretador.add_argument(
        "--limites", type=Path, help="JSON: família -> parâmetro -> [inferior, superior]."
    )
    interpretador.add_argument(
        "--acelerador",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Diagnósticos: GPU quando utilizável; fallback CPU explicado. "
        "Estimação SciPy usa CPU.",
    )
    interpretador.add_argument(
        "--ensaios-poisson-binomial",
        type=int,
        help="Número conhecido de ensaios para estimar probabilidades da Poisson-binomial.",
    )
    interpretador.add_argument(
        "--probabilidades-poisson-binomial",
        type=Path,
        help="JSON com vetor conhecido de probabilidades por ensaio, sem estimá-las.",
    )
    interpretador.add_argument(
        "--sem-progresso", action="store_true", help="Desativar progresso em stderr."
    )


def construir_interpretador():
    interpretador = InterpretadorPortugues(
        prog="distribution-lab",
        description="Análise de datasets sem domínio fixo e comparação de distribuições.",
        epilog=(
            "Exemplo: distribution-lab analisar minha_pasta_dataset --colunas medida "
            "(gera ./fit_results_<nomedataset>)"
        ),
    )
    interpretador.add_argument(
        "--versao", "--version", action="version", version=__version__, help="Mostrar a versão."
    )
    comandos = interpretador.add_subparsers(dest="comando", required=True, title="Comandos")
    catalogo = comandos.add_parser("catalogo", help="Listar famílias e métodos disponíveis.")
    catalogo.add_argument(
        "--tipo",
        choices=["continuo", "discreto", "ambos"],
        default="ambos",
        help="Filtrar por natureza dos dados.",
    )
    comparacao = comandos.add_parser(
        "comparar", aliases=["compare"], help="Ajustar todas as famílias e apresentar o ranking."
    )
    comparacao.add_argument(
        "entrada",
        type=Path,
        help="Pasta do dataset ou caminho do arquivo CSV UTF-8 com cabeçalho.",
    )
    comparacao.add_argument(
        "--arquivo",
        help="Nome do arquivo CSV dentro da pasta do dataset quando a entrada for uma pasta.",
    )
    comparacao.add_argument(
        "--coluna", "--column", required=True, help="Coluna numérica da amostra."
    )
    adicionar_opcoes_comparacao(comparacao)
    analise = comandos.add_parser(
        "analisar", help="Analisar um dataset sem esquema de domínio fixo."
    )
    analise.add_argument(
        "entrada",
        type=Path,
        help="Pasta do dataset ou caminho do arquivo CSV com cabeçalho.",
    )
    analise.add_argument(
        "--arquivo",
        help="Nome do arquivo CSV dentro da pasta do dataset quando a entrada for uma pasta.",
    )
    analise.add_argument(
        "--colunas",
        "--coluna",
        nargs="+",
        required=True,
        help="Features a analisar; seleção explícita obrigatória.",
    )
    analise.add_argument(
        "--ignorar-colunas",
        nargs="+",
        default=[],
        help="Excluir identificadores, alvos ou outras colunas explicitamente.",
    )
    analise.add_argument(
        "--separador",
        help="Separador de campos; padrão: detectar vírgula, ponto e vírgula, "
        "tabulação ou barra vertical.",
    )
    analise.add_argument(
        "--decimal", choices=[".", ","], default=".", help="Separador decimal; padrão: ponto."
    )
    adicionar_opcoes_comparacao(analise)
    analise.add_argument(
        "--resultados",
        type=Path,
        default=None,
        help=(
            "Pasta para salvar relatórios e gráficos; "
            "se omitida, usa ./fit_results_<nomedataset> na pasta atual."
        ),
    )
    for comando in (catalogo, comparacao, analise):
        comando.add_argument(
            "--formato",
            choices=["console", "json", "csv"],
            default="console",
            help="Formato de saída; padrão: console.",
        )
        comando.add_argument("--saida", type=Path, help="Arquivo de saída; padrão: console.")
        comando.add_argument(
            "--substituir",
            action="store_true",
            help="Autorizar substituição do arquivo de saída existente.",
        )
        comando.add_argument(
            "--sem-cor",
            action="store_true",
            help="Desativar cores; também respeita NO_COLOR e redirecionamento.",
        )
    plotagem = comandos.add_parser(
        "plotar",
        help="Plotar PDF/CDF de distribuições escolhidas sobre os dados reais.",
        epilog=(
            "Exemplo: distribution-lab plotar minha_pasta_dataset --coluna valor "
            "--familias weibull_min weibull_2p_trunc_esq lognorm "
            "(gera ./fit_results_<nomedataset>)"
        ),
    )
    plotagem.add_argument(
        "entrada",
        type=Path,
        help="Pasta do dataset ou caminho do arquivo CSV com cabeçalho.",
    )
    plotagem.add_argument(
        "--arquivo",
        help="Nome do arquivo CSV dentro da pasta do dataset quando a entrada for uma pasta.",
    )
    plotagem.add_argument("--coluna", required=True, help="Feature numérica a plotar.")
    plotagem.add_argument(
        "--familias",
        nargs="+",
        required=True,
        help=f"Até {MAXIMO_FAMILIAS} identificadores separados por espaço ou vírgula.",
    )
    plotagem.add_argument(
        "--resultado",
        type=Path,
        help="resultado.json do analisar: reutiliza parâmetros sem reajustar.",
    )
    plotagem.add_argument(
        "--tipo",
        choices=["continuo", "discreto"],
        default="continuo",
        help="Natureza dos dados; padrão: continuo.",
    )
    plotagem.add_argument(
        "--metodo",
        choices=list(METODOS),
        default="verossimilhanca",
        help="Critério de estimação quando houver ajuste; padrão: verossimilhanca.",
    )
    plotagem.add_argument("--separador", help="Separador de campos; padrão: detectar.")
    plotagem.add_argument("--decimal", choices=[".", ","], default=".", help="Separador decimal.")
    plotagem.add_argument("--trabalhadores", type=int, default=2, help="Processos simultâneos.")
    plotagem.add_argument("--orcamento", type=int, default=6000, help="Avaliações por tentativa.")
    plotagem.add_argument("--semente", type=int, default=20261028, help="Semente reproduzível.")
    plotagem.add_argument(
        "--tempo-limite",
        type=float,
        default=None,
        help="Prazo em segundos por tentativa; padrão e teto: 600.",
    )
    plotagem.add_argument("--log", type=Path, help="Log JSONL; padrão: logs/<execução>.jsonl.")
    plotagem.add_argument("--limites", type=Path, help="JSON de limites por família.")
    plotagem.add_argument(
        "--resultados",
        type=Path,
        default=None,
        help=(
            "Pasta para salvar relatórios e gráficos; "
            "se omitida, usa ./fit_results_<nomedataset> na pasta atual."
        ),
    )
    plotagem.add_argument(
        "--formato-imagem",
        choices=["png", "pdf", "svg"],
        default="png",
        help="Formato das figuras; padrão: png (200 DPI).",
    )
    plotagem.add_argument(
        "--sem-marcacao-ks",
        action="store_true",
        help="Omitir a marcação visual da distância KS no gráfico da CDF.",
    )
    plotagem.add_argument("--sem-progresso", action="store_true", help="Sem progresso em stderr.")
    return interpretador


def separar_identificadores(valores):
    return [
        identificador for valor in valores for identificador in valor.split(",") if identificador
    ]


def ler_observacoes(caminho, coluna):
    caminho_csv = Path(caminho)
    with caminho_csv.open(encoding="utf-8-sig", newline="") as arquivo_csv:
        amostra = arquivo_csv.read(65536)
        arquivo_csv.seek(0)
        try:
            separador = csv.Sniffer().sniff(amostra, delimiters=",;\t|").delimiter
        except csv.Error:
            separador = ","
        leitor = csv.DictReader(arquivo_csv, delimiter=separador)
        if coluna not in (leitor.fieldnames or []):
            raise ValueError(f"A coluna '{coluna}' não existe no cabeçalho do CSV.")
        observacoes = []
        for numero_linha, registro in enumerate(leitor, start=2):
            try:
                observacoes.append(float(registro[coluna]))
            except (ValueError, TypeError):
                raise ValueError(
                    f"Valor ausente ou não numérico na linha {numero_linha}, coluna '{coluna}'."
                ) from None
    return observacoes


def escrever_saida(texto, caminho=None, substituir=False):
    if caminho:
        with caminho.open("w" if substituir else "x", encoding="utf-8") as arquivo:
            arquivo.write(texto + "\n")
    else:
        codificacao = getattr(sys.stdout, "encoding", None) or "utf-8"
        try:
            texto.encode(codificacao)
        except UnicodeEncodeError:
            texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
        print(texto)


def executar_plotagem(opcoes):
    """Ajustar (ou reutilizar) e plotar somente as distribuições escolhidas."""
    auditoria = None
    try:
        auditoria = AuditoriaExecucao(opcoes.log)
        caminho_csv = resolver_entrada_dataset(opcoes.entrada, arquivo=opcoes.arquivo)
        destino_resultados = resolver_diretorio_resultados(caminho_csv, opcoes.resultados)
        auditoria.registrar(
            "configuracao",
            arquivo=str(caminho_csv),
            feature=opcoes.coluna,
            metodo=opcoes.metodo,
            reutilizando_resultado=bool(opcoes.resultado),
        )
        familias = separar_identificadores(opcoes.familias)
        if not familias or "todas" in familias:
            raise ValueError("Informe as famílias explicitamente; 'todas' não é aceito em plotar.")
        if len(familias) > MAXIMO_FAMILIAS:
            raise ValueError(f"Use no máximo {MAXIMO_FAMILIAS} famílias por gráfico.")
        _perfil, colunas = ler_dataset(
            caminho_csv, separador=opcoes.separador, decimal=opcoes.decimal
        )
        if opcoes.coluna not in colunas:
            raise ValueError(f"A coluna '{opcoes.coluna}' não existe no cabeçalho do CSV.")
        coluna = colunas[opcoes.coluna]
        if coluna["ausentes"] or coluna["nao_numericos"] or coluna["nao_finitos"]:
            raise ValueError(
                f"A coluna '{opcoes.coluna}' tem valores ausentes, textuais ou não finitos; "
                "nenhuma linha é descartada silenciosamente."
            )
        observacoes = coluna["valores"]
        ausentes: list[str] = []
        if opcoes.resultado:
            if not opcoes.sem_progresso:
                print(
                    f"[Etapa 1/2] Reutilizando parâmetros de '{opcoes.resultado}'...",
                    file=sys.stderr,
                    flush=True,
                )
            comparacao, tentativas, ausentes = carregar_tentativas_de_resultado(
                opcoes.resultado, familias
            )
        else:
            if not opcoes.sem_progresso:
                print(
                    f"[Etapa 1/2] Ajustando {len(familias)} famílias escolhidas para "
                    f"'{opcoes.coluna}' (n={len(observacoes)})...",
                    file=sys.stderr,
                    flush=True,
                )
            limites = (
                json.loads(opcoes.limites.read_text(encoding="utf-8")) if opcoes.limites else {}
            )
            comparacao = comparar_distribuicoes(
                observacoes,
                familias=familias,
                tipo=opcoes.tipo,
                metodo=opcoes.metodo,
                trabalhadores=opcoes.trabalhadores,
                tempo_limite=opcoes.tempo_limite,
                orcamento=opcoes.orcamento,
                semente=opcoes.semente,
                limites=limites,
                registrar_evento=auditoria.registrar,
                contexto_execucao={"arquivo": str(caminho_csv), "feature": opcoes.coluna},
            )
            if comparacao["interrompida"]:
                auditoria.registrar("execucao_interrompida")
                print("Plotagem interrompida pelo usuário.", file=sys.stderr)
                return 130
            tentativas = comparacao["tentativas"]
        if not opcoes.sem_progresso:
            print(
                f"[Etapa 2/2] Desenhando PDF e CDF em '{destino_resultados}/'...",
                file=sys.stderr,
                flush=True,
            )
        saida = plotar_distribuicoes(
            observacoes,
            opcoes.coluna,
            comparacao,
            tentativas,
            formato=opcoes.formato_imagem,
            ausentes=ausentes,
            marcar_ks=not bool(opcoes.sem_marcacao_ks),
            caminho_dataset=caminho_csv,
            diretorio_resultados=destino_resultados,
        )
        auditoria.registrar(
            "execucao_fim", arquivos=saida["arquivos"], codigo_saida=0 if saida["plotadas"] else 3
        )
    except KeyboardInterrupt:
        if auditoria:
            auditoria.registrar("execucao_interrompida")
        print("Plotagem interrompida pelo usuário.", file=sys.stderr)
        return 130
    except (ValueError, OSError, csv.Error, json.JSONDecodeError) as condicao:
        if auditoria:
            auditoria.registrar("execucao_erro", tipo=type(condicao).__name__, motivo=str(condicao))
        print("Erro: " + str(condicao), file=sys.stderr)
        return 2
    finally:
        if auditoria:
            auditoria.fechar()
    regua = "=" * 88
    linhas = [
        regua,
        "  DISTRIBUTION LAB — PLOTAGEM DE DISTRIBUIÇÕES ESCOLHIDAS",
        regua,
        f"  Feature: {opcoes.coluna}  |  n = {len(observacoes)}",
        "",
        f"  {'#':>2}  {'Distribuição':<36} {'AIC':>12} {'KS':>8}  Parâmetros",
    ]
    for indice, tentativa in enumerate(saida["plotadas"], 1):
        diagnosticos = tentativa.get("diagnosticos") or {}
        ks = (diagnosticos.get("ks") or {}).get("estatistica")
        parametros = ", ".join(
            f"{chave}={formatar_parametro(valor)}"
            for chave, valor in tentativa["parametros"].items()
        )
        aic = tentativa.get("aic")
        linhas.append(
            f"  {indice:>2}  {tentativa.get('nome', tentativa['familia'])[:36]:<36} "
            f"{(f'{aic:.3f}' if aic is not None else '—'):>12} "
            f"{(f'{ks:.3f}' if ks is not None else '—'):>8}  {parametros}"
        )
    for tentativa in saida["falhas"]:
        linhas.append(f"   -  {tentativa['familia']}: não plotada — {tentativa.get('motivo')}")
    for familia in ausentes:
        linhas.append(f"   -  {familia}: ausente do resultado informado — ignorada")
    linhas.extend(["", "  Arquivos gerados:"])
    linhas.extend(f"    {chave:<10}: {caminho}" for chave, caminho in saida["arquivos"].items())
    linhas.append("  Log de auditoria: " + str(auditoria.caminho.resolve()))
    linhas.append(regua)
    escrever_saida(quebrar_linhas(linhas, largura_terminal()))
    return 0 if saida["plotadas"] else 3


def main(arguments=None) -> int:
    argumentos = list(sys.argv[1:] if arguments is None else arguments)
    if argumentos and argumentos[0] in {"describe", "estimate", "bootstrap"}:
        from distribution_lab.cli_compatibilidade import main as executar_compatibilidade

        print(
            "Aviso: comando de compatibilidade da versão inicial; "
            "use comparar para o novo fluxo em português.",
            file=sys.stderr,
        )
        return executar_compatibilidade(argumentos)
    opcoes = construir_interpretador().parse_args(argumentos)
    if opcoes.comando == "plotar":
        return executar_plotagem(opcoes)
    auditoria = None
    monitor = AcompanhamentoConsole(
        sys.stderr,
        habilitado=not getattr(opcoes, "sem_progresso", True),
        sem_cor=getattr(opcoes, "sem_cor", False),
    )
    try:
        if opcoes.saida and opcoes.saida.exists() and not opcoes.substituir:
            raise ValueError(
                "O arquivo de saída já existe; use --substituir para autorizar sua substituição."
            )
        if opcoes.comando == "catalogo":
            resultado = instantaneo_catalogo()
            if opcoes.tipo != "ambos":
                resultado["familias"] = [
                    familia for familia in resultado["familias"] if familia["tipo"] == opcoes.tipo
                ]
            texto = apresentar_catalogo(resultado)
            codigo_saida = 0
        else:
            if opcoes.comando == "compare":
                print(
                    "Aviso: use comparar; o alias compare será removido em versão futura.",
                    file=sys.stderr,
                )
            auditoria = AuditoriaExecucao(opcoes.log)
            caminho_csv = resolver_entrada_dataset(opcoes.entrada, arquivo=opcoes.arquivo)
            destino_resultados = (
                resolver_diretorio_resultados(caminho_csv, opcoes.resultados)
                if opcoes.comando == "analisar"
                else None
            )
            auditoria.registrar(
                "configuracao",
                arquivo=str(caminho_csv),
                metodo=opcoes.metodo,
                criterio=opcoes.ordenar_por,
                limite_solicitado_segundos=opcoes.tempo_limite,
                limite_segundos=resolver_tempo_limite(opcoes.tempo_limite),
            )
            monitor.texto("Log de auditoria: " + str(auditoria.caminho.resolve()))
            if opcoes.limite < 0:
                raise ValueError("O limite de exibição deve ser zero ou positivo.")
            observacoes = (
                None
                if opcoes.comando == "analisar"
                else ler_observacoes(caminho_csv, opcoes.coluna)
            )
            familias = separar_identificadores(opcoes.familias)
            if "todas" in familias and familias != ["todas"]:
                raise ValueError("Use todas isoladamente ou informe os identificadores desejados.")
            limites = (
                json.loads(opcoes.limites.read_text(encoding="utf-8")) if opcoes.limites else {}
            )
            if not isinstance(limites, dict):
                raise ValueError("O arquivo de limites deve conter um objeto JSON por família.")

            nome_feature_atual = ""

            def informar_resumo(nome, resumo):
                nonlocal nome_feature_atual
                nome_feature_atual = nome
                monitor.feature = nome
                if not opcoes.sem_progresso:
                    monitor.emitir(
                        apresentar_resumo_dados(
                            nome,
                            resumo,
                            largura_terminal(sys.stderr),
                            cor=permitir_cor(sys.stderr, opcoes.sem_cor),
                        ),
                    )
                    prazo = f"{resolver_tempo_limite(opcoes.tempo_limite):g} segundos por tentativa"
                    monitor.texto(
                        "Estimação: "
                        + NOMES_METODOS.get(opcoes.metodo, "Todos os métodos")
                        + " · Ordenação: "
                        + opcoes.ordenar_por.upper()
                        + " · "
                        + prazo
                    )

            def informar_subetapa(evento):
                monitor.registrar_etapa(evento)
                if not opcoes.sem_progresso:
                    if evento.get("etapa") == "estimacao" and "avaliacoes" in evento:
                        return
                    monitor.emitir(
                        apresentar_subetapa(
                            {**evento, "feature": nome_feature_atual},
                            largura_terminal(sys.stderr),
                            cor=permitir_cor(sys.stderr, opcoes.sem_cor),
                        ),
                    )

            def informar_progresso(concluidas, total, tentativa):
                if opcoes.sem_progresso:
                    return
                mensagem = apresentar_tentativa(
                    concluidas,
                    total,
                    tentativa,
                    largura_terminal(sys.stderr),
                    cor=permitir_cor(sys.stderr, opcoes.sem_cor),
                )
                monitor.emitir(mensagem)
                monitor.registrar_tentativa(concluidas, total, tentativa, opcoes.ordenar_por)
                diagnosticos_execucao = tentativa.get("diagnosticos", {}).get("execucao", {})
                if diagnosticos_execucao.get("backend") == "gpu":
                    monitor.texto(
                        "GPU em uso nos diagnósticos: "
                        + str(diagnosticos_execucao.get("dispositivo"))
                    )

            configuracao = dict(
                tolerancias_alternativas=interpretar_tolerancias(
                    opcoes.tolerancia_criterio_alternativas
                ),
                tolerancia_ks_alternativas=opcoes.tolerancia_ks_alternativas,
                registrar_evento=auditoria.registrar,
                contexto_execucao={
                    "arquivo": str(caminho_csv),
                    "feature": getattr(opcoes, "coluna", None),
                },
                familias=None if familias == ["todas"] else familias,
                tipo=opcoes.tipo,
                metodo=opcoes.metodo,
                criterio=opcoes.ordenar_por,
                trabalhadores=resolver_trabalhadores(opcoes.trabalhadores),
                tempo_limite=opcoes.tempo_limite,
                orcamento=opcoes.orcamento,
                semente=opcoes.semente,
                limites=limites,
                excluidas=separar_identificadores(opcoes.excluir),
                replicas_aderencia=opcoes.replicas_aderencia,
                acelerador=opcoes.acelerador,
                ensaios_poisson_binomial=opcoes.ensaios_poisson_binomial,
                probabilidades_poisson_binomial=json.loads(
                    opcoes.probabilidades_poisson_binomial.read_text(encoding="utf-8")
                )
                if opcoes.probabilidades_poisson_binomial
                else None,
            )
            inicio_total = monitor.inicio
            hardware = (
                detectar_aceleracao_sem_inicializar_cuda() if opcoes.acelerador != "cpu" else {}
            )
            monitor.texto(
                f"Execução: multiprocessing · {configuracao['trabalhadores']} processos · "
                "1 thread numérica por processo · Estimação: CPU"
            )
            monitor.texto(
                "GPU nos diagnósticos: "
                + opcoes.acelerador
                + ". "
                + hardware.get("motivo", "CPU solicitada.")
            )
            monitor.texto("Tempo decorrido: " + formatar_duracao(monitor.segundos_decorridos))
            if opcoes.comando == "analisar":

                def informar_etapa(etapa, detalhe=""):
                    if opcoes.sem_progresso:
                        return
                    if etapa == "leitura":
                        monitor.texto("Distribution Lab\n\n1/3 Leitura e validação")
                        monitor.texto("Arquivo: " + detalhe)
                    elif etapa == "relatorios":
                        monitor.texto("\n3/3 Salvando relatório, tabelas e gráficos")
                        monitor.texto("Pasta de resultados: " + detalhe)

                def informar_coluna(nome):
                    if not opcoes.sem_progresso:
                        monitor.texto("\n2/3 Comparação de distribuições")
                        monitor.texto("Feature: " + nome)

                resultado = analisar_dataset(
                    caminho_csv,
                    colunas=separar_identificadores(opcoes.colunas) if opcoes.colunas else None,
                    ignorar=separar_identificadores(opcoes.ignorar_colunas),
                    separador=opcoes.separador,
                    decimal=opcoes.decimal,
                    progresso=informar_coluna,
                    progresso_tentativa=informar_progresso,
                    progresso_etapa=informar_etapa,
                    progresso_resumo=informar_resumo,
                    progresso_subetapa=informar_subetapa,
                    diretorio_resultados=destino_resultados,
                    metadados_auditoria={
                        "id_execucao": auditoria.identificador,
                        "arquivo": str(auditoria.caminho.resolve()),
                    },
                    **configuracao,
                )
                if not opcoes.sem_progresso:
                    monitor.texto(
                        "\nProcessamento concluído em "
                        + formatar_duracao(time.monotonic() - inicio_total)
                        + "."
                    )
                texto = apresentar_analise(
                    resultado,
                    limite=opcoes.limite,
                    detalhes=opcoes.detalhes,
                    cor=permitir_cor(sys.stdout, opcoes.sem_cor) and not opcoes.saida,
                )
                codigo_saida = 0 if resultado["estados"].get("analisada", 0) else 3
            else:
                if not opcoes.sem_progresso:
                    monitor.texto("Distribution Lab\n\nComparação de distribuições")
                    monitor.texto("Arquivo: " + str(caminho_csv))
                    monitor.texto("Feature: " + opcoes.coluna)
                informar_resumo(opcoes.coluna, resumir_observacoes(observacoes))
                resultado = comparar_distribuicoes(
                    observacoes,
                    progresso=informar_progresso,
                    progresso_subetapa=informar_subetapa,
                    **configuracao,
                )
                if not opcoes.sem_progresso:
                    monitor.texto(
                        "\nComparação concluída em "
                        + formatar_duracao(time.monotonic() - inicio_total)
                        + "."
                    )
                resultado["amostra"] = {"arquivo": str(caminho_csv), "coluna": opcoes.coluna}
                texto = apresentar_classificacao(
                    resultado,
                    limite=opcoes.limite,
                    detalhes=opcoes.detalhes,
                    cor=permitir_cor(sys.stdout, opcoes.sem_cor) and not opcoes.saida,
                )
                codigo_saida = (
                    0 if any(grupo["ajustes"] for grupo in resultado["classificacoes"]) else 3
                )
            if resultado["interrompida"]:
                print(
                    "Análise interrompida. Relatório parcial preservado; trabalhadores encerrados.",
                    file=sys.stderr,
                )
                codigo_saida = 130
        if auditoria:
            resultado["auditoria"] = {
                "id_execucao": auditoria.identificador,
                "arquivo": str(auditoria.caminho.resolve()),
            }
            auditoria.registrar(
                "execucao_fim",
                codigo_saida=codigo_saida,
                duracao_segundos=monitor.segundos_decorridos,
                interrompida=resultado.get("interrompida", False),
            )
        if opcoes.formato == "json":
            texto = json.dumps(
                {
                    "versao_esquema": "3.0" if opcoes.comando == "analisar" else "2.0",
                    "resultado": resultado,
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        elif opcoes.formato == "csv":
            if opcoes.comando in {"comparar", "compare"}:
                texto = gerar_csv_resultados(resultado)
            elif opcoes.comando == "analisar":
                tabelas = [
                    gerar_csv_resultados(col["comparacao"])
                    for col in resultado.get("colunas", {}).values()
                    if "comparacao" in col
                ]
                texto = "\n\n".join(tabelas)
        monitor.fechar()
        if opcoes.comando != "catalogo":
            if opcoes.formato == "console":
                titulo = "ANÁLISE INTERROMPIDA" if codigo_saida == 130 else "ANÁLISE CONCLUÍDA"
                texto += "\n" + renderizar(
                    [
                        painel(
                            titulo,
                            [
                                "Tempo decorrido: " + formatar_duracao(monitor.segundos_decorridos),
                                "Log de auditoria: " + str(auditoria.caminho.resolve())
                                if auditoria
                                else "",
                                "Processamento encerrado; consulte a conclusão "
                                "e os arquivos indicados acima.",
                            ],
                        )
                    ],
                    largura_terminal(),
                    cor=permitir_cor(sys.stdout, opcoes.sem_cor) and not opcoes.saida,
                )
            else:
                monitor.texto(
                    "Processamento encerrado. Tempo decorrido: "
                    + formatar_duracao(monitor.segundos_decorridos)
                )
        escrever_saida(texto, opcoes.saida, opcoes.substituir)
        return codigo_saida
    except KeyboardInterrupt:
        if auditoria:
            auditoria.registrar(
                "execucao_interrompida", duracao_segundos=monitor.segundos_decorridos
            )
        monitor.fechar()
        print("Análise interrompida. Os trabalhadores foram encerrados.", file=sys.stderr)
        return 130
    except (ValueError, OSError, TypeError, OverflowError, csv.Error) as condicao:
        if auditoria:
            auditoria.registrar("execucao_erro", tipo=type(condicao).__name__, motivo=str(condicao))
        monitor.fechar()
        mensagem = (
            str(condicao)
            if isinstance(condicao, (ValueError, FileNotFoundError))
            else "Não foi possível ler ou gravar os dados; confira formato, caminho e permissões."
        )
        if opcoes.formato == "json":
            erro = {"erro": mensagem}
            if getattr(opcoes, "detalhes", False):
                erro["detalhes_tecnicos"] = f"{type(condicao).__name__}: {condicao}"
            print(json.dumps(erro, ensure_ascii=False), file=sys.stderr)
        else:
            print("Erro: " + mensagem, file=sys.stderr)
            if getattr(opcoes, "detalhes", False):
                print(f"Detalhe técnico: {type(condicao).__name__}: {condicao}", file=sys.stderr)
        return 2

    finally:
        monitor.fechar()
        if auditoria:
            auditoria.fechar()
