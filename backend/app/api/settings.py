"""設定 API（所有 TA）。検証・保存は SettingsAdmin（ConfigSettings）に委ねる。"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api import unique_id
from app.contracts.api_models import SettingsBody, SettingsResponse
from app.contracts.interfaces import SettingsAdmin
from app.deps import get_settings_admin

router = APIRouter(prefix="/api", tags=["settings"], generate_unique_id_function=unique_id)


@router.get("/settings", response_model=SettingsResponse)
def read_settings(admin: SettingsAdmin = Depends(get_settings_admin)) -> SettingsResponse:
    return admin.snapshot()


@router.put("/settings", response_model=SettingsResponse)
def update_settings(
    body: SettingsBody, admin: SettingsAdmin = Depends(get_settings_admin)
) -> SettingsResponse:
    return admin.update(body)
