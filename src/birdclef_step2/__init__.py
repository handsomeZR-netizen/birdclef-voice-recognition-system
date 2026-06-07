"""BirdCLEF 2026 Step 2 feature engineering pipeline."""

from .config import Step2Config
from .export import build_label_matrix, write_artifact_manifest, write_feature_outputs
from .features import extract_window_features, feature_column_schema, feature_manifest
from .indexer import build_window_index
from .preprocess import WindowAudioRecord, load_window_audio

__all__ = [
    "Step2Config",
    "WindowAudioRecord",
    "build_label_matrix",
    "build_window_index",
    "extract_window_features",
    "feature_column_schema",
    "feature_manifest",
    "load_window_audio",
    "write_artifact_manifest",
    "write_feature_outputs",
]
