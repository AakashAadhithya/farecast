# FareCast web frontend: static pages served by nginx.
# nginx also forwards /api/ to the backend (so the browser needs only one address)
# and serves HTTPS with a self-signed certificate on port 443.
FROM nginx:1.27-alpine

RUN apk add --no-cache openssl \
    && mkdir -p /etc/nginx/certs \
    && openssl req -x509 -nodes -newkey rsa:2048 -days 825 \
       -subj "/CN=localhost" \
       -keyout /etc/nginx/certs/farecast.key -out /etc/nginx/certs/farecast.crt

COPY site /usr/share/nginx/html
COPY nginx/default.conf.template /etc/nginx/templates/default.conf.template
COPY docker-entrypoint.d/40-farecast-config.sh /docker-entrypoint.d/40-farecast-config.sh
RUN chmod +x /docker-entrypoint.d/40-farecast-config.sh

ENV BACKEND_UPSTREAM=http://backend:8000 \
    API_BASE_URL="" \
    GRAFANA_URL=http://localhost:3000 \
    MLFLOW_URL=http://localhost:5000 \
    PROMETHEUS_URL=http://localhost:9090

EXPOSE 80 443
HEALTHCHECK --interval=15s --timeout=3s CMD wget -qO- http://127.0.0.1/index.html > /dev/null || exit 1
