FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi uvicorn pydantic requests pydantic-settings

# Copy project files
COPY . .

# Expose the API port
EXPOSE 8000

# Start the environment server
CMD ["python", "main.py"]
