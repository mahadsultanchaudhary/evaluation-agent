FROM python:3.11-slim

WORKDIR /app

# Completely skipped apt-get system packages to save your bandwidth!
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agent.py .

ENTRYPOINT ["python", "agent.py"]