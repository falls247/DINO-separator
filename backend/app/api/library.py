"""ライブラリ API（所有 TD）。サービスは Container の db・settings・path_guard から要求ごとに組み立てる。"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api import unique_id
from app.contracts.api_models import (
    CreateFolderRequest,
    CreateFolderResponse,
    ExclusionsRequest,
    ExclusionsResponse,
    LibraryTreeResponse,
)
from app.deps import Container, get_container
from app.store.library import LibraryStore

router = APIRouter(prefix="/api", tags=["library"], generate_unique_id_function=unique_id)


def get_library_store(c: Container = Depends(get_container)) -> LibraryStore:
    return LibraryStore(c.db, c.settings, c.path_guard)


@router.get("/library/tree", response_model=LibraryTreeResponse)
def read_library_tree(store: LibraryStore = Depends(get_library_store)) -> LibraryTreeResponse:
    return store.tree()


@router.put("/library/exclusions", response_model=ExclusionsResponse)
def update_exclusions(
    body: ExclusionsRequest, store: LibraryStore = Depends(get_library_store)
) -> ExclusionsResponse:
    return store.set_exclusions(body.excluded)


@router.post("/library/folders", response_model=CreateFolderResponse)
def create_folder(
    body: CreateFolderRequest, store: LibraryStore = Depends(get_library_store)
) -> CreateFolderResponse:
    path, created = store.create_folder(body.parent, body.name)
    return CreateFolderResponse(path=path, created=created)
