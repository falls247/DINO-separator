"""ライブラリ API（所有 TD）。T0 時点は LibraryIndex（フェイク）の要約とサンプルのツリーを返す。"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api import unique_id
from app.contracts.api_models import (
    CreateFolderRequest,
    CreateFolderResponse,
    ExclusionsRequest,
    ExclusionsResponse,
    LibraryTreeResponse,
    LibraryTreeSummary,
    TreeNode,
)
from app.contracts.interfaces import LibraryIndex, PathGuard, Settings
from app.deps import get_library_index, get_path_guard, get_settings

router = APIRouter(prefix="/api", tags=["library"], generate_unique_id_function=unique_id)


def _node(path: str, name: str, direct: int, total: int, **kw: object) -> TreeNode:
    return TreeNode.model_validate(
        {
            "path": path,
            "name": name,
            "direct_count": direct,
            "total_count": total,
            "excluded": False,
            "excluded_by_parent": False,
            "is_unknown_dest": False,
            **kw,
        }
    )


@router.get("/library/tree", response_model=LibraryTreeResponse)
def read_library_tree(index: LibraryIndex = Depends(get_library_index)) -> LibraryTreeResponse:
    s = index.summary()
    root = _node(
        "",
        "",
        0,
        s.n_images,
        children=[
            _node(
                "分類対象A",
                "分類対象A",
                3,
                6,
                children=[_node("分類対象A/サブX", "サブX", 3, 3, warnings=["FEW_IMAGES"])],
            ),
            _node(
                "分類対象B",
                "分類対象B",
                0,
                3,
                children=[_node("分類対象B/サブY", "サブY", 3, 3)],
            ),
        ],
    )
    return LibraryTreeResponse(
        root=root,
        summary=LibraryTreeSummary(
            n_targets=s.n_targets, n_destinations=s.n_destinations, n_images=s.n_images
        ),
        unreadable=[],
    )


@router.put("/library/exclusions", response_model=ExclusionsResponse)
def update_exclusions(
    body: ExclusionsRequest, settings: Settings = Depends(get_settings)
) -> ExclusionsResponse:
    normalized = sorted({p.strip("/") for p in body.excluded if p.strip("/")})
    settings.set_excluded_paths(normalized)
    return ExclusionsResponse(excluded=normalized)


@router.post("/library/folders", response_model=CreateFolderResponse)
def create_folder(
    body: CreateFolderRequest, guard: PathGuard = Depends(get_path_guard)
) -> CreateFolderResponse:
    name = guard.validate_folder_name(body.name)
    guard.resolve_library(body.parent)  # 範囲外なら PATH_OUT_OF_ROOT
    path = f"{body.parent.strip('/')}/{name}" if body.parent.strip("/") else name
    return CreateFolderResponse(path=path, created=True)
