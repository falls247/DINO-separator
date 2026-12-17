"""FakeLibraryIndex・FakeInboxIndex・FakePredictionStore：メモリ上のサンプルを返す。"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path

from app.contracts.types import (
    ImageRef,
    LibrarySummary,
    LibraryWarning,
    Prediction,
    ProgressFn,
    TrainingSample,
)
from app.fakes.ml import FAKE_CANDIDATES, FAKE_DETAIL


def _sha(n: int) -> str:
    return f"{n:02x}" + "0" * 62


def default_samples(root: Path = Path("/fake/library")) -> list[TrainingSample]:
    """3つの振り分け先（2つの分類対象）に各3枚。"""
    layout = [
        ("分類対象A", "分類対象A/サブX"),
        ("分類対象A", "分類対象A"),
        ("分類対象B", "分類対象B/サブY"),
    ]
    out: list[TrainingSample] = []
    n = 0
    for target, dest in layout:
        for k in range(3):
            n += 1
            ref = ImageRef(_sha(n), root / dest / f"img{k}.png")
            out.append(TrainingSample(ref, target, dest))
    return out


class FakeLibraryIndex:
    def __init__(self, samples: Sequence[TrainingSample] | None = None) -> None:
        self.samples = list(default_samples() if samples is None else samples)

    def training_samples(self, on_progress: ProgressFn | None = None) -> list[TrainingSample]:
        return list(self.samples)

    def summary(self) -> LibrarySummary:
        dests = {s.dest_path for s in self.samples}
        warnings = [
            LibraryWarning("FEW_IMAGES", d, f"{d} has few images")
            for d in sorted(dests)
            if sum(1 for s in self.samples if s.dest_path == d) < 5
        ]
        return LibrarySummary(
            n_targets=len({s.target for s in self.samples}),
            n_destinations=len(dests),
            n_images=len(self.samples),
            warnings=warnings[:1],
            sha256s=frozenset(s.ref.sha256 for s in self.samples),
        )


class FakeInboxIndex:
    """T0a 5節の状態遷移（unclassified / predicted / held(auto|user)）をメモリ上で再現する。"""

    def __init__(self, items: dict[str, ImageRef] | None = None) -> None:
        if items is None:
            items = {
                f"itm_{i:04d}": ImageRef(_sha(100 + i), Path(f"/fake/temp/sample{i}.png"))
                for i in range(1, 4)
            }
        self.items = dict(items)
        self.status: dict[str, str] = {i: "unclassified" for i in self.items}
        self.hold_reason: dict[str, str | None] = {i: None for i in self.items}

    def pending(self, item_ids: Sequence[str] | None) -> list[tuple[str, ImageRef]]:
        if item_ids is None:
            ids = [i for i in self.items if self.status[i] == "unclassified"]
        else:
            ids = [i for i in item_ids if i in self.items]
        return [(i, self.items[i]) for i in ids]

    def mark_predicted(self, item_id: str, flags: frozenset[str]) -> None:
        if item_id not in self.items or (
            self.status[item_id] == "held" and self.hold_reason[item_id] == "user"
        ):
            return
        if flags:
            self.status[item_id], self.hold_reason[item_id] = "held", "auto"
        else:
            self.status[item_id], self.hold_reason[item_id] = "predicted", None

    def reset_predictions(self) -> None:
        for i in self.items:
            if self.status[i] == "predicted" or (
                self.status[i] == "held" and self.hold_reason[i] == "auto"
            ):
                self.status[i], self.hold_reason[i] = "unclassified", None

    def active_item_ids(self) -> set[str]:
        return set(self.items)

    def hold_by_user(self, item_id: str) -> None:
        self.status[item_id], self.hold_reason[item_id] = "held", "user"


class FakePredictionStore:
    """PredictionReader と PredictionWriter を兼ねる。未登録の ID には固定の候補を返す。"""

    def __init__(self, inbox: FakeInboxIndex | None = None, model_version: int = 1) -> None:
        self._inbox = inbox
        self._model_version = model_version
        self._stored: dict[str, Prediction] = {}
        self._default_stale = False

    def _default(self) -> Prediction:
        return Prediction(
            candidates=list(FAKE_CANDIDATES),
            flags=frozenset(),
            model_version=self._model_version,
            stale=self._default_stale,
            detail=FAKE_DETAIL,
        )

    def get_many(self, item_ids: Sequence[str]) -> dict[str, Prediction]:
        return {i: self._stored.get(i) or self._default() for i in item_ids}

    def put(self, item_id: str, prediction: Prediction) -> None:
        self._stored[item_id] = prediction

    def invalidate_all(self) -> None:
        self._default_stale = True
        self._stored = {i: dataclasses.replace(p, stale=True) for i, p in self._stored.items()}
        if self._inbox is not None:
            self._inbox.reset_predictions()

    def prune(self, keep_item_ids: set[str]) -> None:
        self._stored = {i: p for i, p in self._stored.items() if i in keep_item_ids}
