FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/dealer
WORKDIR /opt/dealer
COPY pyproject.toml /tmp/pyproject.toml
RUN python -c "import subprocess, sys, tomllib; deps = tomllib.load(open('/tmp/pyproject.toml', 'rb'))['project']['dependencies']; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', *deps])"
COPY agent_support /opt/dealer/agent_support

FROM runtime AS agent
WORKDIR /work
CMD ["sleep", "infinity"]

FROM runtime AS sandbox
WORKDIR /tmp
ENTRYPOINT ["python", "-m", "agent_support.sandbox_runner"]
