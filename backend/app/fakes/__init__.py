"""各インターフェースのフェイク実装（T0 所有）。T0 以外は編集しない。"""

from app.fakes.features import FakeFeatureStore
from app.fakes.files import FakeInboxIndex, FakeLibraryIndex, FakePredictionStore
from app.fakes.jobs import InlineJobRunner
from app.fakes.ml import FakeModelStore, FakePredictor, FakeTrainer
from app.fakes.settings import FakePathGuard, FakeSettings, FakeSettingsAdmin

__all__ = [
    "FakeFeatureStore",
    "FakeInboxIndex",
    "FakeLibraryIndex",
    "FakeModelStore",
    "FakePathGuard",
    "FakePredictionStore",
    "FakePredictor",
    "FakeSettings",
    "FakeSettingsAdmin",
    "FakeTrainer",
    "InlineJobRunner",
]
