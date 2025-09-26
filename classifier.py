import re
import numpy as np
from transcription import AudioTranscriber
from llm_classifier import LLMClassifier
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AudioClassifier:
    """Classifies audio files based on content and characteristics"""
    
    def __init__(self):
        # Initialize transcriber
        try:
            self.transcriber = AudioTranscriber()
            self.transcription_enabled = True
        except Exception as e:
            logger.warning(f"Transcription not available: {e}")
            self.transcriber = None
            self.transcription_enabled = False
        
        # Initialize LLM classifier
        self.llm_classifier = LLMClassifier()
        
        # Keywords for different categories (in Japanese)
        self.administrative_keywords = [
            '行政', '市役所', '区役所', '役場', '公務員', '手続き', '申請',
            '届出', '証明書', '住民票', '戸籍', '税金', '市税', '区税',
            '公共', '自治体', '窓口', '行政サービス', '市民課', '区民課'
        ]
        
        self.hazardous_keywords = [
            '危険物', '化学物質', '有害', '毒性', '爆発物', '可燃物',
            '腐食性', '放射性', '医療廃棄物', '感染性', '農薬', '殺虫剤',
            '薬品', '毒物', '劇物', '化学薬品', '有毒', '危険'
        ]
        
        self.purchase_only_keywords = [
            '買取のみ', '買取だけ', '売却のみ', '購入希望', '買い取り専門',
            '査定のみ', '見積もりのみ', '価格確認のみ', '売りたい',
            '買い取って', '査定して', 'いくら', '値段', '価格'
        ]
        
        # Silence thresholds
        self.high_silence_threshold = 0.7  # 70% silence = invalid
        self.low_energy_threshold = 0.005   # Very low energy = likely invalid
    
    def classify_audio(self, filename, audio_data, sample_rate, silence_ratio, transcribed_text=None):
        """
        Classify audio file as valid (有効) or invalid (無効)
        
        Invalid criteria:
        - High silence ratio (無言)
        - Administrative content (行政との間違い)
        - Hazardous material requests (危険物の回収依頼)
        - Purchase-only requests (買取のみの依頼)
        """
        
        # Check for silence (無言)
        if self._is_silent(audio_data, silence_ratio):
            return '無効'
        
        # Check filename for keywords
        filename_lower = filename.lower()
        
        # Check for administrative errors
        if self._contains_administrative_content(filename_lower):
            return '無効'
        
        # Check for hazardous material requests
        if self._contains_hazardous_content(filename_lower):
            return '無効'
        
        # Check for purchase-only requests
        if self._contains_purchase_only_content(filename_lower):
            return '無効'
        
        # Check audio characteristics for additional validation
        if self._has_invalid_audio_characteristics(audio_data, sample_rate):
            return '無効'
        
        # Enhanced classification using transcribed text
        if transcribed_text and self.transcription_enabled:
            text_classification = self._classify_by_transcribed_text(transcribed_text)
            if text_classification == '無効':
                return '無効'
        
        # If none of the invalid criteria are met, classify as valid
        return '有効'
    
    def _is_silent(self, audio_data, silence_ratio):
        """Check if audio is mostly silent"""
        # High silence ratio indicates invalid audio
        if silence_ratio > self.high_silence_threshold:
            return True
        
        # Very low energy also indicates silence
        rms_energy = np.sqrt(np.mean(audio_data ** 2))
        if rms_energy < self.low_energy_threshold:
            return True
        
        return False
    
    def _contains_administrative_content(self, filename):
        """Check if filename suggests administrative content"""
        return any(keyword in filename for keyword in self.administrative_keywords)
    
    def _contains_hazardous_content(self, filename):
        """Check if filename suggests hazardous material content"""
        return any(keyword in filename for keyword in self.hazardous_keywords)
    
    def _contains_purchase_only_content(self, filename):
        """Check if filename suggests purchase-only requests"""
        return any(keyword in filename for keyword in self.purchase_only_keywords)
    
    def _has_invalid_audio_characteristics(self, audio_data, sample_rate):
        """Check for invalid audio characteristics beyond silence"""
        
        # Check for extremely short duration (likely invalid)
        duration = len(audio_data) / sample_rate
        if duration < 0.5:  # Less than 0.5 seconds
            return True
        
        # Check for audio that's too long (might be invalid/corrupted)
        if duration > 600:  # More than 10 minutes
            return True
        
        # Check for flat audio (all zeros or constant value)
        if np.std(audio_data) < 1e-6:
            return True
        
        # Check for clipping (might indicate poor quality recording)
        max_val = np.max(np.abs(audio_data))
        if max_val > 0.95:  # Close to clipping
            clipped_samples = np.sum(np.abs(audio_data) > 0.95)
            clipping_ratio = clipped_samples / len(audio_data)
            if clipping_ratio > 0.1:  # More than 10% clipped
                return True
        
        return False
    
    def get_classification_reason(self, filename, audio_data, sample_rate, silence_ratio):
        """Get detailed reason for classification (for debugging/logging)"""
        reasons = []
        
        if self._is_silent(audio_data, silence_ratio):
            reasons.append(f"High silence ratio: {silence_ratio:.1%}")
        
        filename_lower = filename.lower()
        
        if self._contains_administrative_content(filename_lower):
            reasons.append("Contains administrative keywords")
        
        if self._contains_hazardous_content(filename_lower):
            reasons.append("Contains hazardous material keywords")
        
        if self._contains_purchase_only_content(filename_lower):
            reasons.append("Contains purchase-only keywords")
        
        if self._has_invalid_audio_characteristics(audio_data, sample_rate):
            duration = len(audio_data) / sample_rate
            reasons.append(f"Invalid audio characteristics (duration: {duration:.2f}s)")
        
        return reasons if reasons else ["Valid audio file"]
    
    def _classify_by_transcribed_text(self, text):
        """
        Classify audio based on transcribed text content using LLM
        
        Args:
            text: Transcribed text from audio
            
        Returns:
            str: '有効' or '無効'
        """
        if not text or not isinstance(text, str) or len(text.strip()) < 3:
            return '無効'  # Very short or empty text is invalid
        
        # Use LLM for classification
        try:
            result = self.llm_classifier.classify_text(text)
            classification = result.get('classification', '有効')
            reason = result.get('reason', 'LLM分析結果')
            confidence = result.get('confidence', 0.5)
            
            logger.info(f"LLM classification: {classification} (信頼度: {confidence:.2f}, 理由: {reason})")
            return classification
            
        except Exception as e:
            logger.error(f"LLM classification failed: {e}")
            # フォールバック：従来のキーワードベース判定
            return self._fallback_keyword_classification(text)
    
    def _fallback_keyword_classification(self, text):
        """LLMが利用できない場合のフォールバック分類"""
        text_lower = text.lower()
        
        # Check for administrative content in transcribed text
        if self._contains_administrative_content(text_lower):
            logger.info(f"Administrative content detected (fallback): {text[:100]}...")
            return '無効'
        
        # Check for hazardous material content in transcribed text
        if self._contains_hazardous_content(text_lower):
            logger.info(f"Hazardous material content detected (fallback): {text[:100]}...")
            return '無効'
        
        # Check for purchase-only content in transcribed text
        if self._contains_purchase_only_content(text_lower):
            logger.info(f"Purchase-only content detected (fallback): {text[:100]}...")
            return '無効'
        
        # Check for empty or meaningless content
        if self._is_meaningless_content(text_lower):
            logger.info(f"Meaningless content detected (fallback): {text[:100]}...")
            return '無効'
        
        return '有効'
    
    def _is_meaningless_content(self, text):
        """
        Check if transcribed text contains meaningless or invalid content
        """
        # Very short text (likely noise or error)
        if len(text.strip()) < 5:
            return True
        
        # Common meaningless phrases that might indicate transcription errors
        meaningless_patterns = [
            r'^[あうえおんー]+$',  # Only vowels and prolonged sounds
            r'^[。、・\s]+$',      # Only punctuation and spaces
            r'^\d+$',            # Only numbers
            r'^[a-z\s]+$'        # Only English letters (might indicate wrong language detection)
        ]
        
        for pattern in meaningless_patterns:
            if re.match(pattern, text.strip()):
                return True
        
        # Check for repeated characters (might indicate noise)
        if self._has_excessive_repetition(text):
            return True
        
        return False
    
    def _has_excessive_repetition(self, text, threshold=0.7):
        """
        Check if text has excessive character repetition (might indicate noise)
        """
        if len(text) < 10:
            return False
        
        # Count character frequencies
        char_count = {}
        for char in text:
            if char.isalpha():  # Only count alphabetic characters
                char_count[char] = char_count.get(char, 0) + 1
        
        if not char_count:
            return True
        
        # Check if any single character dominates the text
        total_chars = sum(char_count.values())
        max_frequency = max(char_count.values())
        repetition_ratio = max_frequency / total_chars
        
        return repetition_ratio > threshold
    
    def get_transcription_and_classify(self, filename, audio_data, sample_rate, silence_ratio, temp_file_path=None):
        """
        Get transcription and perform enhanced classification using GPT-4o audio input (preferred) or fallback methods
        
        Args:
            filename: Original filename
            audio_data: Audio data array
            sample_rate: Sample rate
            silence_ratio: Ratio of silence in audio
            temp_file_path: Path to temporary file for transcription
            
        Returns:
            dict: Contains classification result and transcription
        """
        transcribed_text = ""
        transcription_error = None
        classification = "無効"
        llm_analysis = ""
        
        # Perform transcription if enabled and file path available
        if self.transcription_enabled and self.transcriber and temp_file_path:
            try:
                transcription_result = self.transcriber.transcribe_audio(temp_file_path, language="ja")
                
                if transcription_result.get('error'):
                    transcription_error = transcription_result['error']
                else:
                    transcribed_text = transcription_result.get('text', '')
                    
                    # GPT-4o音声入力の場合、分類結果も含まれている
                    if transcription_result.get('method') == 'gpt-4o-audio':
                        classification = transcription_result.get('classification')
                        reason = transcription_result.get('reason', '分類結果なし')
                        confidence = transcription_result.get('confidence', 0.0)
                        
                        # 有効な分類結果がある場合のみ早期リターン
                        if classification and classification in ['有効', '無効'] and transcribed_text:
                            llm_analysis = f"信頼度: {confidence:.1%}, 理由: {reason}"
                            logger.info(f"GPT-4o integrated processing: {classification} (信頼度: {confidence:.2f}, 理由: {reason})")
                            
                            return {
                                'classification': classification,
                                'transcribed_text': transcribed_text,
                                'transcription_error': transcription_error,
                                'llm_analysis': llm_analysis
                            }
                        else:
                            logger.warning(f"GPT-4o result incomplete (classification: {classification}, text_length: {len(transcribed_text)}), using fallback")
                    
            except Exception as e:
                logger.error(f"Transcription failed: {str(e)}")
                transcription_error = f"音声認識エラー: {str(e)}"
        
        # Whisperまたは従来の分類方法（フォールバック）
        classification = self.classify_audio(
            filename=filename,
            audio_data=audio_data,
            sample_rate=sample_rate,
            silence_ratio=silence_ratio,
            transcribed_text=transcribed_text
        )
        
        # Get detailed LLM analysis if available
        if transcribed_text and classification == '無効':
            try:
                llm_analysis = self.llm_classifier.get_detailed_analysis(transcribed_text)
            except Exception as e:
                logger.warning(f"Failed to get LLM analysis: {e}")
        
        return {
            'classification': classification,
            'transcribed_text': transcribed_text,
            'transcription_error': transcription_error,
            'llm_analysis': llm_analysis
        }
