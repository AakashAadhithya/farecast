"""Docker HEALTHCHECK: Streamlit's health endpoint, over HTTPS when FRONTEND_TLS=true."""

import os
import ssl
import urllib.request

tls = os.environ.get("FRONTEND_TLS", "false").strip().lower() == "true"
url = f"{'https' if tls else 'http'}://127.0.0.1:8501/_stcore/health"
context = ssl._create_unverified_context() if tls else None  # the certificate is self-signed
urllib.request.urlopen(url, timeout=3, context=context)
