"""FareCast backend: the REST API between the web frontend and the model server.

The backend is an independent software block. It does not import the ML pipeline code;
it talks to the model only through the MLflow model server's REST endpoint, to the
registry through MLflow's REST API, and it reads pipeline status from report files.
"""

__version__ = "1.0.0"
