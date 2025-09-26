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
                    response_format="verbose_json",
                    temperature=0.0,  # 一貫性のある結果を得るため
                    prompt="これは日本語の電話会議録音です。不用品回収サービス、見積もり、予約、キャンセルに関する会話です。"  # 文脈を提供
                )
            
            # verbose_json形式からテキストを抽出
            if hasattr(response, 'text'):
                transcribed_text = response.text.strip() if response.text else ""
            else:
                # 辞書形式の場合
                transcribed_text = response.get('text', '').strip() if isinstance(response, dict) else str(response).strip()
            
            # セグメント情報をログに出力（デバッグ用）
            if hasattr(response, 'segments') and response.segments:
                logger.info(f"Found {len(response.segments)} segments in transcription")
                total_duration = 0
                for seg in response.segments:
                    if hasattr(seg, 'end') and hasattr(seg, 'start'):
                        total_duration += seg.end - seg.start
                    elif isinstance(seg, dict):
                        total_duration += seg.get('end', 0) - seg.get('start', 0)
                logger.info(f"Total transcribed duration: {total_duration:.2f} seconds")
                
                # セグメントの信頼度スコアもログ出力（利用可能な場合）
                if len(response.segments) > 0:
                    first_seg = response.segments[0]
                    if hasattr(first_seg, 'avg_logprob'):
                        avg_confidence = sum(seg.avg_logprob for seg in response.segments if hasattr(seg, 'avg_logprob')) / len(response.segments)
                        logger.info(f"Average segment confidence: {avg_confidence:.3f}")
            
            # 全体の信頼度情報もログ出力
            if hasattr(response, 'language'):
                logger.info(f"Detected language: {response.language}")
            if hasattr(response, 'duration'):
                logger.info(f"Audio duration: {response.duration:.2f} seconds")
            
            logger.info(f"Transcription successful. Text length: {len(transcribed_text)}")
            logger.info(f"Transcribed text preview: {transcribed_text[:100]}..." if len(transcribed_text) > 100 else f"Full transcribed text: {transcribed_text}")
            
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