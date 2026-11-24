"""FareCast: NYC taxi fare and trip-time estimator with drift-aware retraining.

Package layout
--------------
- ``farecast.data``        download and validate the raw TLC trip records (Spark)
- ``farecast.features``    feature engineering (Spark) and the shared request transform (pandas)
- ``farecast.models``      candidate models, training, evaluation and the MLflow pyfunc model
- ``farecast.monitoring``  data and model drift detection
- ``farecast.pipeline``    the retraining worker that executes jobs queued by the backend
"""

__version__ = "1.0.0"
