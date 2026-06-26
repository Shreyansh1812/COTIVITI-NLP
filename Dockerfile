# Use lightweight Python 3.12 base image
FROM python:3.12-slim

# Install basic build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY . .

# Expose Streamlit's default port
EXPOSE 8501

# Run the unified upload view as entrypoint
CMD ["streamlit", "run", "cotiviti_project/app/upload.py", "--server.port=8501", "--server.address=0.0.0.0"]
