"""ログ設定（TA 所有）。構造化（1行 JSON）で標準出力と <data_dir>/logs/ のファイルへ出す。"""

from __future__ import annotations

import json
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_MARK = "_dino_handler"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            data["exc"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False)


def setup_logging(log_dir: Path | None, level: int = logging.INFO) -> None:
    """"dino" ロガーに標準出力とファイルのハンドラを付ける（繰り返し呼んでも重複しない）。"""
    logger = logging.getLogger("dino")
    for h in list(logger.handlers):
        if getattr(h, _MARK, False):
            logger.removeHandler(h)
            h.close()
    logger.setLevel(level)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                log_dir / "dino-separator.log",
                maxBytes=5_000_000,
                backupCount=3,
                encoding="utf-8",
            )
        )
    for h in handlers:
        h.setFormatter(JsonFormatter())
        setattr(h, _MARK, True)
        logger.addHandler(h)
