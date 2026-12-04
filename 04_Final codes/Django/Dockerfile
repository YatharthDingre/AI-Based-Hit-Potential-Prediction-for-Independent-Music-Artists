# Dockerfile for Django Web Application & Portal
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies
RUN pip install --no-cache-dir django djangorestframework requests

# Copy Django project files
COPY . /app

EXPOSE 8080

CMD ["python3", "manage.py", "runserver", "0.0.0.0:8080"]
