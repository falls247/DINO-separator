"""分類結果の保存（PredictionReader と PredictionWriter を兼ねる）。

- 受信箱の項目ごとに最新の1件だけを持つ（`put` は上書き）
- `invalidate_all`：受信箱に残っている項目の結果を stale にし、`InboxIndex.reset_predictions()` を呼ぶ。
  移動済み（受信箱にない）項目の結果は消す。残すと、取り消しで戻った項目が「stale な結果あり」と
  みなされて predicted のまま再分類の対象から外れるため
- 書き込みのトランザクションを閉じてから `InboxIndex` を呼ぶ（別接続の BEGIN IMMEDIATE と衝突しない）
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime

from app.contracts.interfaces import InboxIndex
from app.contracts.types import Candidate, Prediction
from app.store.db import Database

CHUNK = 500


def _chunks(items: Sequence[str]) -> Iterable[Sequence[str]]:
    for i in range(0, len(items), CHUNK):
        yield items[i : i + CHUNK]


class SqlitePredictionStore:
    def __init__(self, db: Database, inbox: InboxIndex) -> None:
        self._db = db
        self._inbox = inbox

    # --- PredictionReader
    def get_many(self, item_ids: Sequence[str]) -> dict[str, Prediction]:
        ids = list(dict.fromkeys(item_ids))
        out: dict[str, Prediction] = {}
        with self._db.connect() as conn:
            for chunk in _chunks(ids):
                marks = ",".join("?" * len(chunk))
                for r in conn.execute(
                    "SELECT item_id, candidates, flags, model_version, stale FROM predictions "
                    f"WHERE item_id IN ({marks})",
                    list(chunk),
                ):
                    out[r["item_id"]] = Prediction(
                        candidates=[Candidate(**c) for c in json.loads(r["candidates"])],
                        flags=frozenset(json.loads(r["flags"])),
                        model_version=r["model_version"],
                        stale=bool(r["stale"]),
                    )
        return out

    # --- PredictionWriter
    def put(self, item_id: str, prediction: Prediction) -> None:
        cands = [
            {"path": c.path, "target": c.target, "score": c.score} for c in prediction.candidates
        ]
        with self._db.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO predictions"
                "(item_id, candidates, flags, model_version, stale, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (
                    item_id,
                    json.dumps(cands, ensure_ascii=False),
                    json.dumps(sorted(prediction.flags)),
                    prediction.model_version,
                    int(prediction.stale),
                    datetime.now(UTC).isoformat(),
                ),
            )

    def invalidate_all(self) -> None:
        self.prune(self._inbox.active_item_ids())
        with self._db.transaction() as conn:
            conn.execute("UPDATE predictions SET stale=1")
        self._inbox.reset_predictions()

    def prune(self, keep_item_ids: set[str]) -> None:
        with self._db.connect() as conn:
            stored = [r["item_id"] for r in conn.execute("SELECT item_id FROM predictions")]
        drop = [i for i in stored if i not in keep_item_ids]
        for chunk in _chunks(drop):
            marks = ",".join("?" * len(chunk))
            with self._db.transaction() as conn:
                conn.execute(f"DELETE FROM predictions WHERE item_id IN ({marks})", list(chunk))
