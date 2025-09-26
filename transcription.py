import os
import tempfile
from openai import OpenAI
import logging
from pydub import AudioSegment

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
                logger.info("Large file detected, attempting chunked transcription")
                return self._transcribe_chunked(audio_file_path, language)
            
            # Check file extension
            file_ext = os.path.splitext(audio_file_path)[1].lower()
            if file_ext not in self.supported_formats:
                return {
                    'text': '',
                    'language': language,
                    'error': f'サポートされていないファイル形式: {file_ext}'
                }
            
            # Check audio duration and use chunking for long files
            try:
                audio_segment = AudioSegment.from_file(audio_file_path)
                duration_minutes = len(audio_segment) / 1000 / 60  # Convert to minutes
                
                if duration_minutes > 2:  # 2分以上の場合はチャンク処理
                    logger.info(f"Long audio detected ({duration_minutes:.1f} minutes), using chunked transcription")
                    return self._transcribe_chunked(audio_file_path, language)
                    
            except Exception as e:
                logger.warning(f"Could not check audio duration: {e}, proceeding with normal transcription")
            
            logger.info(f"Transcribing audio file: {audio_file_path}")
            
            with open(audio_file_path, 'rb') as audio_file:
                # より詳細で具体的なプロンプトを使用
                context_prompt = (
                    "これは日本語の電話会話録音です。不用品回収業者と顧客の間の会話で、"
                    "見積もり、予約、キャンセル、住所確認、料金案内などについて話しています。"
                    "登場人物：オペレーター（丁寧語使用）、顧客。"
                    "会社名：日本不用品回収センター、扶養品回収センターなど。"
                    "よくある単語：かしこまりました、ありがとうございます、失礼いたします"
                )
                
                response = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language=language,
                    response_format="verbose_json",
                    temperature=0.0,  # 一貫性のある結果を得るため
                    prompt=context_prompt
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
    
    def _transcribe_chunked(self, audio_file_path, language="ja", chunk_duration_ms=90000):
        """
        長い音声ファイルを小さなチャンクに分割して転写精度を向上させる
        
        Args:
            audio_file_path: 音声ファイルのパス
            language: 言語コード
            chunk_duration_ms: チャンクの長さ（ミリ秒、デフォルト90秒）
            
        Returns:
            dict: 転写結果
        """
        try:
            logger.info("Starting chunked transcription")
            
            # 音声ファイルを読み込み
            audio_segment = AudioSegment.from_file(audio_file_path)
            total_duration = len(audio_segment)
            
            logger.info(f"Audio duration: {total_duration/1000:.1f} seconds, splitting into {chunk_duration_ms/1000:.0f}s chunks")
            
            # チャンクに分割
            chunks = []
            for start_ms in range(0, total_duration, chunk_duration_ms):
                end_ms = min(start_ms + chunk_duration_ms, total_duration)
                chunk = audio_segment[start_ms:end_ms]
                chunks.append((start_ms, end_ms, chunk))
            
            logger.info(f"Split audio into {len(chunks)} chunks")
            
            # 各チャンクを転写
            transcribed_parts = []
            context_prompt = (
                "これは日本語の電話会話録音です。不用品回収業者と顧客の間の会話で、"
                "見積もり、予約、キャンセル、住所確認、料金案内などについて話しています。"
                "登場人物：オペレーター（丁寧語使用）、顧客。"
                "会社名：日本不用品回収センター、扶養品回収センターなど。"
                "よくある単語：かしこまりました、ありがとうございます、失礼いたします"
            )
            
            for i, (start_ms, end_ms, chunk) in enumerate(chunks):
                logger.info(f"Transcribing chunk {i+1}/{len(chunks)} ({start_ms/1000:.1f}s - {end_ms/1000:.1f}s)")
                
                # チャンクを一時ファイルに保存
                with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_chunk_file:
                    chunk.export(tmp_chunk_file.name, format="wav")
                    tmp_chunk_path = tmp_chunk_file.name
                
                try:
                    # チャンクを転写
                    with open(tmp_chunk_path, 'rb') as chunk_file:
                        response = self.client.audio.transcriptions.create(
                            model="whisper-1",
                            file=chunk_file,
                            language=language,
                            response_format="text",
                            temperature=0.0,
                            prompt=context_prompt
                        )
                    
                    chunk_text = response.strip() if response else ""
                    if chunk_text:
                        transcribed_parts.append(chunk_text)
                        logger.info(f"Chunk {i+1} transcribed: {len(chunk_text)} characters")
                    else:
                        logger.warning(f"Chunk {i+1} produced empty transcription")
                        
                finally:
                    # 一時ファイルを削除
                    try:
                        os.unlink(tmp_chunk_path)
                    except:
                        pass
            
            # 転写結果を結合
            full_text = " ".join(transcribed_parts)
            
            logger.info(f"Chunked transcription complete. Total text length: {len(full_text)}")
            logger.info(f"Combined text preview: {full_text[:200]}..." if len(full_text) > 200 else f"Full text: {full_text}")
            
            return {
                'text': full_text,
                'language': language,
                'error': None
            }
            
        except Exception as e:
            logger.error(f"Chunked transcription failed: {str(e)}")
            return {
                'text': '',
                'language': language,
                'error': f'チャンク転写エラー: {str(e)}'
            }