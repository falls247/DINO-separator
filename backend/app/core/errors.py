"""起動時に使う例外（TA 所有）。API 応答に使うエラーは app.contracts.errors.AppError。"""

from __future__ import annotations


class ConfigError(Exception):
    """config.toml が起動時に不正だった場合の例外。メッセージに箇所を含む。"""
