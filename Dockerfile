FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy codebase
COPY src/ /app/src/
COPY app/ /app/app/
COPY main.py /app/

# Environment Variables
ENV PYTHONPATH=/app
ENV FLASK_APP=app/main.py
ENV FLASK_RUN_PORT=8501
ENV FLASK_RUN_HOST=0.0.0.0

EXPOSE 8501

# Entrypoint for Flask application dashboard
CMD ["flask", "run", "--host=0.0.0.0", "--port=8501"]
