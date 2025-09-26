import os
import tempfile
import base64
from openai import OpenAI
import logging
from pydub import AudioSegment
import json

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
        
        # Supported audio formats
        self.supported_formats = ['.mp3', '.mp4', '.mpeg', '.mpga', '.m4a', '.wav', '.webm']
        
        # GPT-4o audio model preference
        self.use_gpt4o_audio = True
    
    def transcribe_with_gpt4o_audio(self, audio_file_path, language="ja"):
        """
        GPT-4o音声入力機能を使って直接音声を処理し、転写と分類を同時実行
        
        Args:
            audio_file_path: 音声ファイルのパス
            language: 言語コード
            
        Returns:
            dict: 転写結果と分類結果を含む
        """
        try:
            logger.info(f"Using GPT-4o audio processing for: {audio_file_path}")
            
            # 音声ファイルをbase64エンコード
            with open(audio_file_path, 'rb') as audio_file:
                audio_data = audio_file.read()
                audio_base64 = base64.b64encode(audio_data).decode('utf-8')
            
            # GPT-4oプロンプト（転写と分類を同時に実行）
            system_prompt = """
あなたは音声の内容を正確に転写し、同時に以下の基準で分類する専門家です。

【無効とする基準】
1. 無言・無音（意味のあるテキストがない、短すぎる、意味不明）
2. 行政機関との間違い（市役所、区役所、公的手続き等に関する内容）
   ※注意：民間企業のサービス（「〜センター」「〜サービス」「〜回収」等）は行政機関ではありません
3. 危険物の回収依頼（化学物質、有害物質、爆発物等の危険な物質の処理依頼）
4. 買取のみの依頼（売却、査定、価格確認のみで、他のサービスを求めていない）

【重要な判定ガイドライン】
- 「日本〜センター」「〜回収センター」「〜サービス」等は通常民間企業です
- 行政機関は「市役所」「区役所」「県庁」「〜課」「〜部」等の公的機関のみです
- 一般的なサービス依頼（見積もり、相談、予約等）は「有効」です

以下のJSON形式で回答してください：
{
    "transcribed_text": "音声の正確な転写テキスト",
    "classification": "有効" または "無効",
    "reason": "判定理由を日本語で簡潔に説明",
    "category": "該当する場合のカテゴリ（silence/administrative/hazardous/purchase_only/valid）",
    "confidence": 0.0-1.0の信頼度スコア
}
"""
            
            user_prompt = "この音声の内容を正確に転写し、上記の基準に基づいて分類してください。不用品回収業者と顧客の電話会話です。"
            
            # 音声ファイル形式を検出
            file_ext = os.path.splitext(audio_file_path)[1].lower()
            audio_format = "mp3"  # デフォルト
            if file_ext in ['.wav']:
                audio_format = "wav"
            elif file_ext in ['.m4a']:
                audio_format = "m4a"
            elif file_ext in ['.webm']:
                audio_format = "webm"
            
            # GPT-4o音声入力APIを呼び出し（複数アプローチを試行）
            response = None
            last_error = None
            
            # 方法1: beta.chat.completions.parse
            try:
                logger.info("Trying beta.chat.completions.parse...")
                response = self.client.beta.chat.completions.parse(
                    model="gpt-4o-audio-preview",
                    modalities=["text"],
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": user_prompt
                                },
                                {
                                    "type": "input_audio",
                                    "input_audio": {
                                        "data": audio_base64,
                                        "format": audio_format
                                    }
                                }
                            ]
                        }
                    ],
                    response_format={"type": "json_object"},
                    max_tokens=1000,
                    temperature=0.0
                )
                logger.info("Beta API call successful")
            except Exception as e:
                logger.warning(f"Beta API failed: {e}")
                last_error = e
                
                # 方法2: 通常のchat.completions.create
                try:
                    logger.info("Trying standard chat.completions.create...")
                    response = self.client.chat.completions.create(
                        model="gpt-4o-audio-preview",
                        modalities=["text"],
                        messages=[
                            {
                                "role": "system",
                                "content": system_prompt
                            },
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": user_prompt
                                    },
                                    {
                                        "type": "input_audio",
                                        "input_audio": {
                                            "data": audio_base64,
                                            "format": audio_format
                                        }
                                    }
                                ]
                            }
                        ],
                        response_format={"type": "json_object"},
                        max_tokens=1000,
                        temperature=0.0
                    )
                    logger.info("Standard API call successful")
                except Exception as e2:
                    logger.error(f"Standard API also failed: {e2}")
                    last_error = e2
                    
                    # 方法3: gpt-4oモデル名を試行
                    try:
                        logger.info("Trying gpt-4o model...")
                        response = self.client.chat.completions.create(
                            model="gpt-4o",
                            modalities=["text"],
                            messages=[
                                {
                                    "role": "system",
                                    "content": system_prompt
                                },
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": user_prompt
                                        },
                                        {
                                            "type": "input_audio",
                                            "input_audio": {
                                                "data": audio_base64,
                                                "format": audio_format
                                            }
                                        }
                                    ]
                                }
                            ],
                            response_format={"type": "json_object"},
                            max_tokens=1000,
                            temperature=0.0
                        )
                        logger.info("gpt-4o model call successful")
                    except Exception as e3:
                        logger.error(f"gpt-4o model also failed: {e3}")
                        last_error = e3
                        raise Exception(f"All GPT-4o approaches failed. Last error: {e3}")
            
            if not response:
                raise Exception(f"No successful API response. Last error: {last_error}")
            
            # レスポンスを解析
            response_text = response.choices[0].message.content
            
            if not response_text:
                logger.error("Empty response from GPT-4o audio")
                return {
                    'text': '',
                    'language': language,
                    'error': 'GPT-4oから空のレスポンス'
                }
            
            try:
                result = json.loads(response_text)
                
                # 必要なキーが含まれているか検証
                required_keys = ['transcribed_text', 'classification', 'reason', 'category', 'confidence']
                missing_keys = [key for key in required_keys if key not in result]
                
                if missing_keys:
                    logger.error(f"GPT-4o response missing required keys: {missing_keys}")
                    raise ValueError(f"不完全なレスポンス: {missing_keys}")
                
                # 有効な分類値かチェック
                if result.get('classification') not in ['有効', '無効']:
                    logger.error(f"Invalid classification value: {result.get('classification')}")
                    raise ValueError("無効な分類値")
                
                logger.info(f"GPT-4o audio processing successful")
                logger.info(f"Transcribed text: {result.get('transcribed_text', '')[:100]}...")
                logger.info(f"Classification: {result.get('classification', '')} ({result.get('confidence', 0):.2f})")
                
                return {
                    'text': result.get('transcribed_text', ''),
                    'language': language,
                    'classification': result.get('classification'),
                    'reason': result.get('reason', ''),
                    'category': result.get('category', ''),
                    'confidence': float(result.get('confidence', 0.0)),
                    'error': None,
                    'method': 'gpt-4o-audio'
                }
                
            except (json.JSONDecodeError, ValueError) as e:
                logger.error(f"Failed to parse or validate GPT-4o response: {e}")
                logger.error(f"Response: {response_text}")
                
                # JSONパースまたは検証に失敗した場合、Whisperフォールバックを選択
                logger.info("GPT-4o response invalid, will use Whisper fallback")
                raise Exception(f"GPT-4o解析失敗: {str(e)}")  # これによりWhisperフォールバックが実行される
                
        except Exception as e:
            logger.error(f"GPT-4o audio processing failed: {str(e)}")
            return {
                'text': '',
                'language': language,
                'classification': '無効',
                'reason': f'音声処理エラー: {str(e)}',
                'category': 'silence',
                'confidence': 0.0,
                'error': f'GPT-4o音声エラー: {str(e)}',
                'method': 'gpt-4o-audio'
            }

    def transcribe_audio(self, audio_file_path, language="ja"):
        """
        Transcribe audio file using GPT-4o audio input ONLY (Whisper disabled per user request)
        
        Args:
            audio_file_path: Path to the audio file
            language: Language code (default: "ja" for Japanese)
            
        Returns:
            dict: Contains 'text' and 'language' fields
        """
        # GPT-4o音声入力のみを使用（Whisperフォールバック無効）
        logger.info(f"Using GPT-4o audio processing ONLY for: {audio_file_path}")
        
        try:
            result = self.transcribe_with_gpt4o_audio(audio_file_path, language)
            if result:
                return result
            else:
                logger.error("GPT-4o audio returned empty result")
                return {
                    'text': '',
                    'language': language,
                    'error': 'GPT-4o音声処理が空の結果を返しました',
                    'classification': '無効',
                    'reason': 'GPT-4o音声処理失敗',
                    'category': 'error',
                    'confidence': 0.0,
                    'method': 'gpt-4o-audio-failed'
                }
        except Exception as e:
            logger.error(f"GPT-4o audio processing failed: {e}")
            return {
                'text': '',
                'language': language,
                'error': f'GPT-4o音声処理エラー: {str(e)}',
                'classification': '無効',
                'reason': f'GPT-4o音声処理エラー: {str(e)}',
                'category': 'error',
                'confidence': 0.0,
                'method': 'gpt-4o-audio-failed'
            }
    
    def _transcribe_with_whisper(self, audio_file_path, language="ja"):
        """
        Whisperを使った従来の転写方法（フォールバック用）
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