#!/bin/bash

# Start Ollama server in background
/bin/ollama serve &

# Wait for Ollama server to become responsive on port 11434 (using pure bash sockets)
echo "Waiting for Ollama server to start..."
until exec 6<>/dev/tcp/127.0.0.1/11434 2>/dev/null; do
    sleep 2
done
exec 6>&- # Close socket handle

echo "Ollama server is up! Pulling required models..."

# Pull embedding model
ollama pull nomic-embed-text

# Pull LLM model
ollama pull qwen3.5:4b

echo "All models successfully loaded!"

# Keep container running
wait -n
