"""Histórico estático, relógio isolado e liderança provisória por grupo científico."""

import math
import os
import threading
import time
import unicodedata

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

from distribution_lab.console import (
    formatar_duracao,
    formatar_numero,
    identificar_modelo,
    largura_terminal,
    quebrar_linhas,
)
from distribution_lab.interface_console import (
    NOMES_METODOS,
    NOMES_SUBETAPAS,
    painel,
    permitir_cor,
    renderizar,
)


class AcompanhamentoConsole:
    def __init__(self, fluxo, habilitado=True, sem_cor=False):
        self.fluxo = fluxo
        self.habilitado = habilitado
        self.cor = permitir_cor(fluxo, sem_cor)
        self.animar = bool(habilitado and fluxo.isatty() and os.environ.get("TERM") != "dumb")
        self.inicio = time.monotonic()
        self.trava = threading.RLock()
        self.parar = threading.Event()
        self.feature = ""
        self.ativos = {}
        self.lideres = {}
        self.concluidas = 0
        self.total = 0
        self.pontos = 0
        self.encerrado = False
        self.thread = None
        self.ultima_publicacao = self.inicio
        self.console = Console(
            file=fluxo,
            force_terminal=self.animar,
            no_color=not self.cor,
            color_system="standard" if self.cor else None,
            markup=False,
            highlight=False,
            emoji=False,
        )
        self.viewport_reduzido = False
        self.live = None
        if self.animar:
            self.live = Live(
                console=self.console,
                auto_refresh=False,
                transient=True,
                redirect_stdout=False,
                redirect_stderr=False,
                vertical_overflow="ellipsis",
            )
            self.live.start()
        if habilitado:
            self.thread = threading.Thread(target=self._relogio, name="relogio-cli", daemon=True)
            self.thread.start()

    def emitir(self, texto):
        if not self.habilitado:
            return
        with self.trava:
            codificacao = getattr(self.fluxo, "encoding", None) or "utf-8"
            try:
                texto.encode(codificacao)
            except UnicodeEncodeError:
                texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
            if self.live is not None:
                self._atualizar_painel()
                self.console.print(Text.from_ansi(texto), soft_wrap=False)
            else:
                print(texto, file=self.fluxo, flush=True)

    def texto(self, texto):
        self.emitir(quebrar_linhas([texto], largura_terminal(self.fluxo)))

    def registrar_etapa(self, evento):
        with self.trava:
            chave = (evento.get("familia", ""), evento.get("metodo", ""))
            if chave[0]:
                self.ativos[chave] = dict(evento)

    def registrar_tentativa(self, concluidas, total, tentativa, criterio):
        with self.trava:
            self.concluidas, self.total = concluidas, total
            self.ativos.pop((tentativa["familia"], tentativa["metodo"]), None)
            metodo = tentativa["metodo"]
            ordenacao = (
                criterio
                if metodo == "verossimilhanca"
                else ("objetivo" if metodo == "espacamentos" else "distancia")
            )
            pontuacao = tentativa.get(ordenacao)
            if (
                tentativa.get("estado") != "ajustada"
                or not tentativa.get("elegivel", True)
                or pontuacao is None
                or not math.isfinite(pontuacao)
            ):
                return
            chave = (self.feature, metodo, tentativa["tipo"])
            atual = self.lideres.get(chave)
            if atual is not None and (pontuacao, tentativa["familia"]) >= (
                atual[ordenacao],
                atual["familia"],
            ):
                return
            self.lideres[chave] = {**tentativa, "criterio_acompanhamento": ordenacao}
            self.emitir(
                renderizar(
                    [self._painel_lider(chave, self.lideres[chave])],
                    largura_terminal(self.fluxo),
                    self.cor,
                )
            )

    def _painel_lider(self, chave, tentativa):
        criterio = tentativa["criterio_acompanhamento"]
        return painel(
            "Melhor candidata provisória",
            [
                "Feature: " + chave[0] + " · " + chave[2],
                "Método: " + NOMES_METODOS.get(chave[1], chave[1]),
                identificar_modelo(tentativa),
                criterio.upper() + " ↓ " + formatar_numero(tentativa[criterio], casas=2),
                "Lidera somente entre os ajustes concluídos deste grupo; "
                "aderência absoluta não confirmada. Pesos finais ainda não calculados.",
            ],
            estilo="yellow",
        )

    def componentes_acompanhamento(self):
        """Reconstruir o painel completo em cada atualização, mesmo sem nova líder."""
        with self.trava:
            componentes = [
                self._painel_lider(chave, tentativa)
                for chave, tentativa in self.lideres.items()
                if chave[0] == self.feature
            ]
            if not componentes:
                componentes.append(
                    painel(
                        "Melhor candidata provisória",
                        ["Aguardando o primeiro ajuste elegível desta feature."],
                        estilo="yellow",
                    )
                )
            atividades = ["Tempo decorrido: " + formatar_duracao(self.segundos_decorridos)]
            for evento in self.ativos.values():
                metodo = NOMES_METODOS.get(evento.get("metodo"), evento.get("metodo", ""))
                etapa = NOMES_SUBETAPAS.get(evento.get("etapa"), evento.get("etapa", "processando"))
                atividades.append(evento.get("familia", "") + " · " + metodo + " · " + etapa)
                if evento.get("avaliacoes") is not None:
                    atividades.append(f"Avaliações registradas: {evento['avaliacoes']}")
            if not self.ativos:
                atividades.append("Leitura ou geração dos arquivos.")
            atividades.append("Atividade: " + "." * self.pontos)
            componentes.append(painel("Em processamento", atividades))
            return componentes

    def mensagem_atividade(self):
        with self.trava:
            decorrido = formatar_duracao(time.monotonic() - self.inicio)
            descricoes = []
            for evento in self.ativos.values():
                etapa = NOMES_SUBETAPAS.get(evento.get("etapa"), evento.get("etapa", "processando"))
                avaliacoes = evento.get("avaliacoes")
                descricao = evento.get("familia", "") + ": " + etapa
                if avaliacoes is not None:
                    descricao += f" ({avaliacoes} avaliações)"
                descricoes.append(descricao)
            atividade = "; ".join(descricoes) or "leitura ou geração dos arquivos"
            liderancas = [
                chave[2] + ": " + identificar_modelo(tentativa)
                for chave, tentativa in self.lideres.items()
                if chave[0] == self.feature
            ]
            lider = "; ".join(liderancas) or "aguardando ajuste elegível"
            return (
                "Tempo decorrido: "
                + decorrido
                + " · Melhor provisória: "
                + lider
                + " · Em andamento: "
                + atividade
            )

    def _atualizar_painel(self):
        """Conservar conteúdo integral quando o viewport não comportar a região viva."""
        if self.live is None:
            return
        self.console.width = largura_terminal(self.fluxo)
        componentes = Group(*self.componentes_acompanhamento())
        altura = len(self.console.render_lines(componentes, pad=False))
        if altura >= self.console.height:
            if self.live.is_started:
                self.live.stop()
            if not self.viewport_reduzido or time.monotonic() - self.ultima_publicacao >= 15:
                self.console.print(componentes)
                self.ultima_publicacao = time.monotonic()
            self.viewport_reduzido = True
            return
        self.viewport_reduzido = False
        if not self.live.is_started:
            self.live.start()
        self.live.update(componentes, refresh=True)

    def _relogio(self):
        while not self.parar.wait(0.5):
            with self.trava:
                self.pontos = (self.pontos + 1) % 11
                if self.live is not None:
                    self._atualizar_painel()
                elif time.monotonic() - self.ultima_publicacao >= 15:
                    self.emitir(
                        renderizar(
                            self.componentes_acompanhamento(),
                            largura_terminal(self.fluxo),
                            self.cor,
                        )
                    )
                    self.ultima_publicacao = time.monotonic()

    def fechar(self):
        if self.encerrado:
            return
        self.parar.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        with self.trava:
            if self.live is not None:
                self.live.stop()
            self.encerrado = True

    @property
    def segundos_decorridos(self):
        return time.monotonic() - self.inicio
