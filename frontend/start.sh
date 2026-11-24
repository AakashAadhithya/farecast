#!/bin/sh
# Start the app over HTTP, or over HTTPS with the self-signed certificate created when the
# image was built (FRONTEND_TLS=true). Streamlit reads its TLS settings from these variables.
set -e
if [ "${FRONTEND_TLS:-false}" = "true" ]; then
  export STREAMLIT_SERVER_SSL_CERT_FILE=/app/certs/farecast.crt
  export STREAMLIT_SERVER_SSL_KEY_FILE=/app/certs/farecast.key
  echo "FareCast app: HTTPS on port 8501 (self-signed certificate)"
fi
exec streamlit run app.py
