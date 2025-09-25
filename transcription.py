import os
import tempfile
from openai import OpenAI
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AudioTranscriber:
    """Handles audio transcription using OpenAI Whisper API"""
    
    def __init__(self):
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        
        self.client = OpenAI(api_key=self.api_key)
        
        # Supported audio formats for Whisper
        self.supported_formats = ['.mp3', '.mp4', '.mpeg', '.mpga', '.m4a', '.wav', '.webm']
    
    def transcribe_audio(self, audio_file_path, language="ja"):
        """
        Transcribe audio file to text using OpenAI Whisper
        
        Args:
            audio_file_path: Path to the audio file
            language: Language code (default: "ja" for Japanese)
            
        Returns:
            dict: Contains 'text' and 'language' fields
        """
        try:
            # Check file size (Whisper has a 25MB limit)
            file_size = os.path.getsize(audio_file_path)
            if file_size > 25 * 1024 * 1024:  # 25MB
                return {
                    'text': '',
                    'language': language,
                    'error': 'ファイルサイズが25MBを超えています'
                }
            
            # Check file extension
            file_ext = os.path.splitext(audio_file_path)[1].lower()
            if file_ext not in self.supported_formats:
                return {
                    'text': '',
                    'language': language,
                    'error': f'サポートされていないファイル形式: {file_ext}'
                }
            
            logger.info(f"Transcribing audio file: {audio_file_path}")
            
            with open(audio_file_path, 'rb') as audio_file:
                response = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language=language,
                    response_format="text"
                )
            
            transcribed_text = response.strip() if response else ""
            
            logger.info(f"Transcription successful. Text length: {len(transcribed_text)}")
            
            return {
                'text': transcribed_text,
                'language': language,
                'error': None
            }
            
        except Exception as e:
            logger.error(f"Transcription failed: {str(e)}")
            return {
                'text': '',
                'language': language,
                'error': f'音声認識エラー: {str(e)}'
            }
    
    def transcribe_from_memory(self, audio_data, filename, language="ja"):
        """
        Transcribe audio data from memory
        
        Args:
            audio_data: Audio data bytes
            filename: Original filename for format detection
            language: Language code (default: "ja" for Japanese)
            
        Returns:
            dict: Contains 'text' and 'language' fields
        """
        try:
            # Create temporary file with appropriate extension
            file_ext = os.path.splitext(filename)[1].lower()
            if not file_ext:
                file_ext = '.wav'  # Default to wav
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
                tmp_file.write(audio_data)
                tmp_file_path = tmp_file.name
            
            try:
                result = self.transcribe_audio(tmp_file_path, language)
                return result
            finally:
                # Clean up temporary file
                try:
                    os.unlink(tmp_file_path)
                except:
                    pass
                    
        except Exception as e:
            logger.error(f"Transcription from memory failed: {str(e)}")
            return {
                'text': '',
                'language': language,
                'error': f'音声認識エラー: {str(e)}'
            }
    
    def is_transcription_empty(self, transcription_result):
        """Check if transcription result is effectively empty"""
        if not transcription_result or transcription_result.get('error'):
            return True
            
        text = transcription_result.get('text', '').strip()
        if not text:
            return True
            
        # Check for common empty/invalid transcription indicators
        empty_indicators = [
            'ありがとうございました',  # Common polite ending that might indicate silence
            'お疲れ様でした',
            '以上です',
            '終了',
            '・・・',
            '...'
        ]
        
        # If text is very short and only contains common phrases, consider it empty
        if len(text) < 10 and any(indicator in text for indicator in empty_indicators):
            return True
            
        return False