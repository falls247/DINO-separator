"""エラーコードと AppError（T0 所有）。応答形式は {"code": ..., "message": ...}。"""

from __future__ import annotations

from typing import Literal

ErrorCode = Literal[
    "PATH_OUT_OF_ROOT",
    "INVALID_NAME",
    "INVALID_IMAGE",
    "INVALID_SETTINGS",
    "NOT_FOUND",
    "FILE_TOO_LARGE",
    "VALIDATION_ERROR",
    "NOT_ENOUGH_DATA",
    "MODEL_NOT_READY",
    "UNKNOWN_DEST_NOT_SET",
    "UNDO_NOT_POSSIBLE",
    "JOB_FAILED",
    "JOB_CANCELLED",
    "INTERNAL",
]

HTTP_STATUS: dict[str, int] = {
    "PATH_OUT_OF_ROOT": 400,
    "INVALID_NAME": 400,
    "INVALID_IMAGE": 400,
    "INVALID_SETTINGS": 400,
    "NOT_FOUND": 404,
    "FILE_TOO_LARGE": 413,
    "VALIDATION_ERROR": 422,
    "NOT_ENOUGH_DATA": 422,
    "MODEL_NOT_READY": 409,
    "UNKNOWN_DEST_NOT_SET": 409,
    "UNDO_NOT_POSSIBLE": 409,
    "JOB_FAILED": 500,
    "JOB_CANCELLED": 409,
    "INTERNAL": 500,
}


class AppError(Exception):
    """API・ジョブから投げる業務エラー。HTTP ステータスは HTTP_STATUS で決まる。"""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code: ErrorCode = code
        self.message = message

    @property
    def status_code(self) -> int:
        return HTTP_STATUS[self.code]
