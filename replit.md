# Audio File Processor & Classifier

## Overview

This is a Streamlit-based web application for processing and classifying audio files using AI-powered transcription and content analysis. The application allows users to upload multiple audio files, transcribe them using OpenAI's Whisper API or GPT-4o audio capabilities, and automatically classify them as valid or invalid based on predefined criteria. The system is specifically designed to filter out administrative calls, hazardous material requests, purchase-only inquiries, and silent/invalid audio files. Results can be exported to CSV format for further analysis.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Streamlit Framework**: Web-based user interface built with Streamlit for file uploads, processing controls, and results display
- **Session State Management**: Uses Streamlit's session state to maintain processed file data across user interactions
- **File Upload Component**: Multi-file uploader supporting various audio formats (WAV, MP3, FLAC, AAC, M4A, OGG)

### Audio Processing Pipeline
- **Multi-format Audio Loading**: Dual approach using librosa as primary loader with pydub fallback for broader format compatibility
- **Feature Extraction**: Calculates RMS energy and silence ratio for audio quality assessment
- **Audio Normalization**: Standardizes audio to 22kHz sample rate and mono channel for consistent processing

### Classification System
- **Dual Classification Approach**: Combines rule-based keyword matching with LLM-powered content analysis
- **Multi-tier Validation**: Processes audio through silence detection, keyword filtering, and semantic analysis
- **Japanese Language Support**: Optimized for Japanese audio content with language-specific keywords and prompts

### Transcription Engine
- **OpenAI Integration**: Supports both Whisper API and GPT-4o audio processing
- **Smart Model Selection**: Automatically chooses between traditional transcription and advanced audio understanding
- **Format Compatibility**: Handles multiple audio formats with automatic conversion when needed

### Data Export System
- **CSV Generation**: Converts classification results to structured CSV format
- **Downloadable Reports**: Provides instant download capability for processed results
- **Structured Data Format**: Includes filename, classification, confidence scores, and reasoning

## External Dependencies

### AI Services
- **OpenAI API**: Primary service for audio transcription (Whisper) and content classification (GPT-4o/GPT-4)
- **API Key Management**: Requires OPENAI_API_KEY environment variable for service access

### Audio Processing Libraries
- **librosa**: Primary audio analysis library for feature extraction and audio loading
- **pydub**: Secondary audio processing library for format conversion and fallback loading
- **AudioSegment**: Handles various audio format conversions and preprocessing

### Web Framework
- **Streamlit**: Core web application framework for UI and user interactions
- **pandas**: Data manipulation and CSV export functionality
- **numpy**: Numerical computations for audio signal processing

### Python Standard Libraries
- **tempfile**: Temporary file management for audio processing
- **os**: Environment variable access and file system operations
- **io.BytesIO**: In-memory file handling for uploads and downloads
- **json**: JSON data parsing for API responses
- **logging**: Application logging and error tracking