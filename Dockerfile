FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 NETAEGIS_ENV=production NETAEGIS_DATA_DIR=/data
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-platform.txt .
# PyTorch version CPU (beaucoup plus légère) puis le reste
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-platform.txt
COPY netaegis ./netaegis
COPY src ./src
COPY configs ./configs
COPY models/netaegis ./models/netaegis
COPY samples ./samples
RUN useradd -r -u 10001 netaegis && mkdir /data && chown netaegis /data
USER netaegis
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/api/health',timeout=4)"
# UN SEUL worker : le moteur temps réel garde son état en mémoire (le passage à plusieurs workers demande un bus externe, voir docs/PLATEFORME.md)
CMD ["uvicorn", "netaegis.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]
