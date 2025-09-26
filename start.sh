#!/bin/bash

# Install system dependencies for audio processing
apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    portaudio19-dev

# Start Streamlit app
streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true