FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y git ffmpeg && rm -rf /var/lib/apt/lists/*

# Install uv for fast package management
RUN pip install --no-cache-dir uv

WORKDIR /app

# Clone the Spark-TTS repository
RUN git clone https://github.com/SparkAudio/Spark-TTS.git /app/Spark-TTS

# Install CPU-only PyTorch first (prevents the 2GB GPU download)
RUN uv pip install --system torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install the rest of the model requirements
RUN uv pip install --system -r /app/Spark-TTS/requirements.txt

# Copy your app.py into the container
COPY app.py /app/app.py

# Expose the port
EXPOSE 7860

# Run the app
CMD ["python", "app.py"]