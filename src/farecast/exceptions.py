"""Custom exception hierarchy.

Every error raised on purpose by FareCast derives from ``FareCastError``, so callers
can catch project errors separately from unexpected bugs.
"""


class FareCastError(Exception):
    """Base class for all FareCast errors."""


class ConfigError(FareCastError):
    """params.yaml is missing a key or holds an invalid value."""


class DataDownloadError(FareCastError):
    """A raw data file could not be downloaded."""


class DataValidationError(FareCastError):
    """Raw data failed a schema check or the data quality gate."""


class FeatureError(FareCastError):
    """Feature engineering or the request transform failed."""


class TrainingError(FareCastError):
    """Model training failed or produced an unusable model."""


class RegistryError(FareCastError):
    """The MLflow tracking server or model registry could not be used."""


class PipelineJobError(FareCastError):
    """A retraining-worker job failed."""
