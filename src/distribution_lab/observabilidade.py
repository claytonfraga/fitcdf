"""Auditoria JSONL persistente, emitida somente pelo processo coordenador."""

import json
import logging
import os
import platform
import uuid
from datetime import UTC, datetime
from pathlib import Path


class GravadorAuditavel(logging.FileHandler):
    def handleError(self, record):
        # Falhas de persistência não podem virar sucesso silencioso.
        raise OSError("Falha ao persistir o log de auditoria.")


class AuditoriaExecucao:
    def __init__(self, caminho=None):
        self.identificador = uuid.uuid4().hex
        instante = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        self.caminho = Path(caminho or Path("logs") / f"{instante}-{self.identificador}.jsonl")
        self.caminho.parent.mkdir(parents=True, exist_ok=True)
        self.gravador = GravadorAuditavel(self.caminho, encoding="utf-8", mode="a")
        self.gravador.setFormatter(logging.Formatter("%(message)s"))
        self.registrador = logging.Logger(
            f"distribution_lab.auditoria.{self.identificador}", logging.INFO
        )
        self.registrador.addHandler(self.gravador)
        self.fechada = False
        self.registrar("execucao_inicio", pid=os.getpid(), python=platform.python_version())

    def registrar(self, evento, **dados):
        registro = {
            **dados,
            "instante_utc": datetime.now(UTC).isoformat(),
            "nivel": "WARNING" if evento == "timeout" else "INFO",
            "id_execucao": self.identificador,
            "evento": evento,
        }
        self.registrador.log(
            logging.WARNING if evento == "timeout" else logging.INFO,
            json.dumps(registro, ensure_ascii=False, allow_nan=False),
        )

    def fechar(self):
        if not self.fechada:
            self.registrador.removeHandler(self.gravador)
            self.gravador.close()
            self.fechada = True
