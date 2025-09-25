import re
import numpy as np

class AudioClassifier:
    """Classifies audio files based on content and characteristics"""
    
    def __init__(self):
        # Keywords for different categories (in Japanese)
        self.administrative_keywords = [
            '行政', '市役所', '区役所', '役場', '公務員', '手続き', '申請',
            '届出', '証明書', '住民票', '戸籍', '税金', '市税', '区税'
        ]
        
        self.hazardous_keywords = [
            '危険物', '化学物質', '有害', '毒性', '爆発物', '可燃物',
            '腐食性', '放射性', '医療廃棄物', '感染性', '農薬', '殺虫剤'
        ]
        
        self.purchase_only_keywords = [
            '買取のみ', '買取だけ', '売却のみ', '購入希望', '買い取り専門',
            '査定のみ', '見積もりのみ', '価格確認のみ'
        ]
        
        # Silence thresholds
        self.high_silence_threshold = 0.7  # 70% silence = invalid
        self.low_energy_threshold = 0.005   # Very low energy = likely invalid
    
    def classify_audio(self, filename, audio_data, sample_rate, silence_ratio):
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
