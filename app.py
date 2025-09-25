import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
import tempfile
import os
from audio_processor import AudioProcessor
from classifier import AudioClassifier

def main():
    st.title("Audio File Processor & Classifier")
    st.markdown("Upload multiple audio files to classify them and export results to CSV")
    
    # Initialize session state
    if 'processed_files' not in st.session_state:
        st.session_state.processed_files = []
    
    # File upload section
    st.header("Upload Audio Files")
    uploaded_files = st.file_uploader(
        "Choose audio files",
        type=['wav', 'mp3', 'flac', 'aac', 'm4a', 'ogg'],
        accept_multiple_files=True,
        help="Supported formats: WAV, MP3, FLAC, AAC, M4A, OGG"
    )
    
    # Processing section
    if uploaded_files:
        st.header("Processing Results")
        
        # Process button
        if st.button("Process Audio Files", type="primary"):
            process_audio_files(uploaded_files)
        
        # Display results if available
        if st.session_state.processed_files:
            display_results()
            
            # Export to CSV section
            st.header("Export Results")
            if st.button("Download CSV", type="secondary"):
                csv_data = create_csv_export()
                st.download_button(
                    label="Download CSV File",
                    data=csv_data,
                    file_name="audio_classification_results.csv",
                    mime="text/csv"
                )

def process_audio_files(uploaded_files):
    """Process uploaded audio files and classify them"""
    processor = AudioProcessor()
    classifier = AudioClassifier()
    
    # Clear previous results
    st.session_state.processed_files = []
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, uploaded_file in enumerate(uploaded_files):
        try:
            # Update progress
            progress = (i + 1) / len(uploaded_files)
            progress_bar.progress(progress)
            status_text.text(f"Processing: {uploaded_file.name}")
            
            # Save uploaded file to temporary location
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            try:
                # Process audio file
                audio_data, sample_rate = processor.load_audio(tmp_file_path)
                
                # Extract features
                duration = len(audio_data) / sample_rate
                rms_energy = processor.calculate_rms_energy(audio_data)
                silence_ratio = processor.detect_silence_ratio(audio_data, sample_rate)
                
                # Classify the file with transcription enhancement
                classification_result = classifier.get_transcription_and_classify(
                    filename=uploaded_file.name,
                    audio_data=audio_data,
                    sample_rate=sample_rate,
                    silence_ratio=silence_ratio,
                    temp_file_path=tmp_file_path
                )
                
                classification = classification_result['classification']
                transcribed_text = classification_result['transcribed_text']
                transcription_error = classification_result['transcription_error']
                llm_analysis = classification_result.get('llm_analysis', '')
                
                # Create audio data summary with transcription info
                audio_summary = f"Duration: {duration:.2f}s, RMS: {rms_energy:.4f}, Silence: {silence_ratio:.1%}"
                if transcribed_text:
                    # Show more text (100 characters instead of 50)
                    audio_summary += f", Text: {transcribed_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"
                    if classification == '無効' and llm_analysis:
                        # Extract reason from LLM analysis (avoiding backslash in f-string)
                        reason_text = 'LLM分析済み'
                        if '理由: ' in llm_analysis:
                            try:
                                reason_parts = llm_analysis.split('理由: ')
                                if len(reason_parts) > 1:
                                    newline_char = '\n'  # Define newline separately
                                    reason_line = reason_parts[1].split(newline_char)[0]
                                    reason_text = reason_line
                            except (IndexError, AttributeError):
                                pass
                        audio_summary += f", LLM判定: {reason_text}"
                elif transcription_error:
                    # Sanitize transcription error to prevent API key exposure
                    clean_error = _sanitize_error_message(transcription_error)
                    audio_summary += f", Transcription: {clean_error}"
                
                # Store results
                result = {
                    'filename': uploaded_file.name,
                    'audio_data': audio_summary,
                    'classification': classification,
                    'duration': duration,
                    'rms_energy': rms_energy,
                    'silence_ratio': silence_ratio,
                    'transcribed_text': transcribed_text,
                    'transcription_error': _sanitize_error_message(transcription_error) if transcription_error else None,
                    'full_transcribed_text': transcribed_text  # Store full text for detailed view
                }
                
                st.session_state.processed_files.append(result)
                
            finally:
                # Clean up temporary file
                os.unlink(tmp_file_path)
                
        except Exception as e:
            st.error(f"Error processing {uploaded_file.name}: {str(e)}")
            # Add error result
            error_result = {
                'filename': uploaded_file.name,
                'audio_data': f"Error: {str(e)}",
                'classification': '無効',
                'duration': 0,
                'rms_energy': 0,
                'silence_ratio': 0
            }
            st.session_state.processed_files.append(error_result)
    
    progress_bar.progress(1.0)
    status_text.text("Processing complete!")

def display_results():
    """Display processing results in a table format"""
    if not st.session_state.processed_files:
        return
    
    # Create DataFrame for display
    df = pd.DataFrame(st.session_state.processed_files)
    
    # Display summary statistics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Files", len(df))
    
    with col2:
        valid_count = len(df[df['classification'] == '有効'])
        st.metric("Valid Files", valid_count)
    
    with col3:
        invalid_count = len(df[df['classification'] == '無効'])
        st.metric("Invalid Files", invalid_count)
    
    # Display detailed results table
    st.subheader("Detailed Results")
    
    # Format the display DataFrame
    display_df = df[['filename', 'audio_data', 'classification']].copy()
    display_df.columns = ['ファイル名', '音声データ', '判定']
    
    # Color code the classification column
    def highlight_classification(val):
        if val == '有効':
            return 'background-color: #d4edda; color: #155724;'
        elif val == '無効':
            return 'background-color: #f8d7da; color: #721c24;'
        return ''
    
    styled_df = display_df.style.map(highlight_classification, subset=['判定'])
    st.dataframe(styled_df, width='stretch')

def _sanitize_error_message(error_message):
    """Sanitize error messages to prevent API key exposure"""
    if not error_message:
        return error_message
    
    # Remove API key patterns
    import re
    sanitized = re.sub(r'sk-[a-zA-Z0-9-_]*', '[APIキー]', str(error_message))
    sanitized = re.sub(r'API key provided: [^,}]*', 'API key provided: [非表示]', sanitized)
    
    # Simplify common error messages
    if 'invalid_api_key' in sanitized or '401' in sanitized:
        return 'APIキーエラー'
    elif 'rate_limit' in sanitized:
        return 'APIレート制限エラー'
    elif 'timeout' in sanitized:
        return 'タイムアウトエラー'
    
    return sanitized[:100] + '...' if len(sanitized) > 100 else sanitized

def create_csv_export():
    """Create CSV data for export"""
    if not st.session_state.processed_files:
        return ""
    
    # Create DataFrame with the required columns
    export_data = []
    for result in st.session_state.processed_files:
        export_data.append({
            'ファイル名': result['filename'],
            '音声データ': result['audio_data'],
            '無効・有効判定': result['classification']
        })
    
    df = pd.DataFrame(export_data)
    
    # Convert to CSV
    csv_buffer = BytesIO()
    df.to_csv(csv_buffer, index=False, encoding='utf-8-sig')
    return csv_buffer.getvalue()

if __name__ == "__main__":
    main()
