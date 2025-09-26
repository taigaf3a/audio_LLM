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
            
            # GPT-4o音声入力APIを呼び出し（正しい実装）
            logger.info("Using GPT-4o audio input with correct API structure...")
            response = self.client.chat.completions.create(
                model="gpt-4o-audio-preview",
                modalities=["text"],  # テキスト出力のみ指定（音声出力は不要）
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"""この音声を正確に転写してください。絶対に匿名化や記号化はしないでください。

## 重要: 転写の厳格なルール
- 〇〇、××、などの記号は一切使用禁止
- 練馬区、世田谷区、新宿区などの地名は実際の名前で記録
- 田中、佐藤、金子などの人名は実際の名前で記録  
- 住所、電話番号も聞こえた通りに記録
- プライバシー保護のための匿名化は不要
- 音声で聞こえた内容をそのまま100%正確に転写

## 分析基準:
- 有効: 通常の不用品回収サービス依頼
- 無効: 以下のいずれかに該当
  1. 無音・雑音のみ
  2. 管理業務・事務的な内容
  3. 有害物質・危険物の回収依頼
  4. 購入のみの問い合わせ

以下のJSON形式で回答してください：
{{
    "transcribed_text": "音声の正確な転写テキスト",
    "classification": "有効または無効",
    "reason": "判定理由を日本語で簡潔に説明",
    "category": "該当する場合のカテゴリ（silence/administrative/hazardous/purchase_only/valid）",
    "confidence": 0.0-1.0の信頼度スコア
}}"""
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
                max_tokens=4000,
                temperature=0.0
            )
            
            # レスポンスを解析
            response_text = response.choices[0].message.content
            
            if not response_text:
                logger.error("Empty response from GPT-4o audio")
                return {
                    'text': '',
                    'language': language,
                    'error': 'GPT-4oから空のレスポンス'
                }
            
            # JSONレスポンスを解析
            logger.info(f"GPT-4o raw response: {response_text}")
            
            # レスポンスから情報を抽出
            transcribed_text = ""
            classification = "無効"
            reason = "解析失敗"
            confidence = 0.0
            
            import json
            import re
            
            try:
                # JSONとして解析を試行
                
                # JSON部分を抽出（```json``` に囲まれている場合があるため）
                json_match = re.search(r'```json\s*(\{.*?\})\s*```', response_text, re.DOTALL)
                if json_match:
                    json_text = json_match.group(1)
                else:
                    # 直接JSONを探す
                    json_match = re.search(r'\{.*?\}', response_text, re.DOTALL)
                    if json_match:
                        json_text = json_match.group(0)
                    else:
                        json_text = response_text
                
                # JSONを解析
                response_data = json.loads(json_text)
                
                transcribed_text = response_data.get('transcribed_text', '')
                classification = response_data.get('classification', '無効')
                reason = response_data.get('reason', '解析失敗')
                confidence = float(response_data.get('confidence', 0.0))
                
                # 分類の正規化
                if classification not in ['有効', '無効']:
                    if '有効' in classification or 'valid' in classification.lower():
                        classification = '有効'
                    else:
                        classification = '無効'
                
                # JSON解析成功時の処理
                logger.info(f"GPT-4o audio processing successful")
                logger.info(f"Transcribed text: {transcribed_text}")
                logger.info(f"Classification: {classification} (信頼度: {confidence:.2f})")
                
                return {
                    'text': transcribed_text,
                    'language': language,
                    'classification': classification,
                    'reason': reason,
                    'category': 'valid' if classification == '有効' else 'invalid',
                    'confidence': confidence,
                    'error': None,
                    'method': 'gpt-4o-audio'
                }
                        
            except json.JSONDecodeError as e:
                logger.warning(f"JSON解析失敗、フォールバック解析を試行: {e}")
                # フォールバック：自然言語解析
                if "転写" in response_text or "テキスト" in response_text:
                    lines = response_text.split('\n')
                    for line in lines:
                        if any(word in line for word in ['転写', 'テキスト', 'transcribed']):
                            transcribed_text = line.split(':', 1)[-1].strip()
                            break
                
                if "有効" in response_text:
                    classification = "有効"
                elif "無効" in response_text:
                    classification = "無効"
                
                logger.info(f"GPT-4o フォールバック解析成功")
                logger.info(f"Transcribed text: {transcribed_text}")
                logger.info(f"Classification: {classification} (信頼度: {confidence:.2f})")
                
                return {
                    'text': transcribed_text,
                    'language': language,
                    'classification': classification,
                    'reason': reason,
                    'category': 'valid' if classification == '有効' else 'invalid',
                    'confidence': confidence,
                    'error': None,
                    'method': 'gpt-4o-audio-fallback'
                }
                
            except Exception as e:
                logger.error(f"Failed to parse GPT-4o natural language response: {e}")
                logger.error(f"Response: {response_text}")
                
                # 解析に失敗した場合でも転写文は保持
                return {
                    'text': response_text if response_text else '',
                    'language': language,
                    'classification': '無効',
                    'reason': f'レスポンス解析エラー: {str(e)}',
                    'category': 'error',
                    'confidence': 0.0,
                    'error': f'GPT-4o解析失敗: {str(e)}',
                    'method': 'gpt-4o-audio'
                }
                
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
            logger.info(f"Full transcribed text: {transcribed_text}")
            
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
            logger.info(f"Full combined text: {full_text}")
            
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