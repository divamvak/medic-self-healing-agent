# Medic test sandbox: the only place LLM-written code runs.
# Built once, reused by every run (like an E2B template). Rebuild when a pin changes.
# Pinned by digest: a tag can move, a digest cannot (rebuilds stay identical).
FROM python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b

# Same pytest pin as Medic's dev group, so local and sandbox runs behave alike.
RUN pip install --no-cache-dir pytest==9.1.1

# Never run the patient as root inside the container.
RUN useradd --create-home --uid 10001 patient
USER patient
WORKDIR /work

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Keeps the container alive between `docker exec` calls (one container per Medic run).
CMD ["sleep", "infinity"]
