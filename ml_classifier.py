import re
import numpy as np
from collections import Counter
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MLAudioClassifier:
    """Enhanced machine learning-based audio classifier using text analysis"""
    
    def __init__(self):
        # Enhanced keyword patterns with weights and categories
        self.classification_patterns = {
            'administrative': {
                'keywords': [
                    '行政', '市役所', '区役所', '役場', '公務員', '手続き', '申請',
                    '届出', '証明書', '住民票', '戸籍', '税金', '市税', '区税',
                    '公共', '自治体', '窓口', '行政サービス', '市民課', '区民課',
                    '公的', '役所', '官庁', '庁舎', '市政', '区政'
                ],
                'patterns': [
                    r'[市区町村][役場所]',
                    r'[手続申請届出].*[書類証明]',
                    r'住民票.*[取得申請]',
                    r'行政.*[サービス手続き]'
                ],
                'weight': 1.0
            },
            'hazardous': {
                'keywords': [
                    '危険物', '化学物質', '有害', '毒性', '爆発物', '可燃物',
                    '腐食性', '放射性', '医療廃棄物', '感染性', '農薬', '殺虫剤',
                    '薬品', '毒物', '劇物', '化学薬品', '有毒', '危険',
                    '汚染', '放射能', '核物質', '生物兵器'
                ],
                'patterns': [
                    r'危険.*[物質材料]',
                    r'化学.*[物質薬品]',
                    r'[有毒害].*[物質ガス液体]',
                    r'医療.*廃棄物'
                ],
                'weight': 1.2
            },
            'purchase_only': {
                'keywords': [
                    '買取のみ', '買取だけ', '売却のみ', '購入希望', '買い取り専門',
                    '査定のみ', '見積もりのみ', '価格確認のみ', '売りたい',
                    '買い取って', '査定して', 'いくら', '値段', '価格',
                    '売る', '売却', '換金', '現金化', '買取価格'
                ],
                'patterns': [
                    r'買[い取].*[のみだけ専門]',
                    r'売[却る].*[のみだけ希望]',
                    r'査定.*[のみだけ希望]',
                    r'[値価]段.*[確認教えて]',
                    r'いくら.*[売買取]'
                ],
                'weight': 1.0
            }
        }
        
        # Context analysis patterns
        self.context_patterns = {
            'request_context': [
                r'.*[してください].*',
                r'.*[お願いします].*',
                r'.*[依頼したい].*',
                r'.*[頼みたい].*'
            ],
            'question_context': [
                r'.*[ですか？].*',
                r'.*[でしょうか？].*',
                r'.*[教えて].*',
                r'.*[聞きたい].*'
            ],
            'service_context': [
                r'.*[サービス].*',
                r'.*[回収].*',
                r'.*[処理].*',
                r'.*[対応].*'
            ]
        }
        
        # Text quality indicators
        self.quality_indicators = {
            'coherence_patterns': [
                r'[。！？]',  # Proper sentence endings
                r'[、，]',    # Commas
                r'です|ます|である|だ',  # Polite/formal endings
            ],
            'filler_words': [
                'えー', 'あー', 'うー', 'んー', 'そのー', 'あのー',
                'まあ', 'なんか', 'ちょっと', 'やっぱり'
            ],
            'uncertainty_markers': [
                'たぶん', 'おそらく', '多分', 'かもしれない',
                'と思う', 'と思います', 'のかな', 'でしょうか'
            ]
        }
    
    def analyze_text_features(self, text):
        """
        Extract features from transcribed text for classification
        
        Args:
            text: Transcribed text
            
        Returns:
            dict: Feature analysis results
        """
        if not text:
            return {
                'word_count': 0,
                'sentence_count': 0,
                'coherence_score': 0.0,
                'filler_ratio': 0.0,
                'uncertainty_score': 0.0,
                'category_scores': {},
                'context_type': 'unknown'
            }
        
        text_lower = text.lower()
        words = text.split()
        
        # Basic text statistics
        word_count = len(words)
        sentence_count = len(re.split(r'[。！？]', text))
        
        # Coherence analysis
        coherence_score = self._calculate_coherence_score(text)
        
        # Filler word analysis
        filler_count = sum(1 for word in words if any(filler in word for filler in self.quality_indicators['filler_words']))
        filler_ratio = filler_count / word_count if word_count > 0 else 0
        
        # Uncertainty analysis
        uncertainty_count = sum(1 for marker in self.quality_indicators['uncertainty_markers'] if marker in text_lower)
        uncertainty_score = min(uncertainty_count / max(sentence_count, 1), 1.0)
        
        # Category scoring
        category_scores = self._calculate_category_scores(text_lower)
        
        # Context analysis
        context_type = self._analyze_context(text_lower)
        
        return {
            'word_count': word_count,
            'sentence_count': sentence_count,
            'coherence_score': coherence_score,
            'filler_ratio': filler_ratio,
            'uncertainty_score': uncertainty_score,
            'category_scores': category_scores,
            'context_type': context_type
        }
    
    def _calculate_coherence_score(self, text):
        """Calculate text coherence based on structure patterns"""
        coherence_indicators = 0
        total_possible = len(self.quality_indicators['coherence_patterns'])
        
        for pattern in self.quality_indicators['coherence_patterns']:
            if re.search(pattern, text):
                coherence_indicators += len(re.findall(pattern, text))
        
        # Normalize by text length
        text_length = len(text.split())
        if text_length == 0:
            return 0.0
        
        return min(coherence_indicators / text_length * 10, 1.0)
    
    def _calculate_category_scores(self, text_lower):
        """Calculate scores for each invalid category"""
        scores = {}
        
        for category, config in self.classification_patterns.items():
            keyword_score = 0
            pattern_score = 0
            
            # Keyword matching
            for keyword in config['keywords']:
                if keyword in text_lower:
                    keyword_score += 1
            
            # Pattern matching
            for pattern in config['patterns']:
                matches = re.findall(pattern, text_lower)
                pattern_score += len(matches)
            
            # Combine scores with weights
            total_score = (keyword_score + pattern_score * 2) * config['weight']
            scores[category] = total_score
        
        return scores
    
    def _analyze_context(self, text_lower):
        """Analyze the context type of the text"""
        context_scores = {}
        
        for context_type, patterns in self.context_patterns.items():
            score = 0
            for pattern in patterns:
                matches = re.findall(pattern, text_lower)
                score += len(matches)
            context_scores[context_type] = score
        
        if not context_scores or all(score == 0 for score in context_scores.values()):
            return 'unknown'
        
        return max(context_scores, key=context_scores.get)
    
    def classify_with_confidence(self, text, audio_features=None):
        """
        Classify text with confidence scoring
        
        Args:
            text: Transcribed text
            audio_features: Optional audio features for multi-modal analysis
            
        Returns:
            dict: Classification result with confidence and reasoning
        """
        if not text or len(text.strip()) < 3:
            return {
                'classification': '無効',
                'confidence': 0.9,
                'reason': '転写テキストが短すぎるか空です',
                'category': 'silence'
            }
        
        # Extract text features
        features = self.analyze_text_features(text)
        
        # Check for meaningless content
        if self._is_meaningless_text(text, features):
            return {
                'classification': '無効',
                'confidence': 0.8,
                'reason': '意味のないまたはノイズの多いテキスト',
                'category': 'meaningless'
            }
        
        # Category-based classification
        category_scores = features['category_scores']
        max_score = max(category_scores.values()) if category_scores and category_scores.values() else 0
        max_category = max(category_scores, key=lambda k: category_scores[k]) if category_scores and category_scores.values() else None
        
        # Decision thresholds
        high_confidence_threshold = 3.0
        medium_confidence_threshold = 1.5
        
        if max_score >= high_confidence_threshold:
            return {
                'classification': '無効',
                'confidence': 0.9,
                'reason': f'{max_category}に関連するコンテンツが検出されました',
                'category': max_category,
                'score': max_score
            }
        elif max_score >= medium_confidence_threshold:
            return {
                'classification': '無効',
                'confidence': 0.7,
                'reason': f'{max_category}に関連する可能性のあるコンテンツ',
                'category': max_category,
                'score': max_score
            }
        
        # Quality-based assessment
        quality_score = self._calculate_overall_quality(features)
        
        if quality_score < 0.3:
            return {
                'classification': '無効',
                'confidence': 0.6,
                'reason': '音声品質またはテキスト品質が低い',
                'category': 'low_quality'
            }
        
        # Default to valid if no invalid indicators
        return {
            'classification': '有効',
            'confidence': 0.8,
            'reason': '無効なコンテンツは検出されませんでした',
            'category': 'valid'
        }
    
    def _is_meaningless_text(self, text, features):
        """Check if text appears to be meaningless or noise"""
        text_lower = text.lower().strip()
        
        # Very high filler word ratio
        if features['filler_ratio'] > 0.5:
            return True
        
        # Very low coherence
        if features['coherence_score'] < 0.1 and features['word_count'] > 10:
            return True
        
        # Repetitive patterns
        if self._has_excessive_repetition(text_lower):
            return True
        
        # Only punctuation or numbers
        if re.match(r'^[0-9\s、。！？．，・]+$', text_lower):
            return True
        
        return False
    
    def _has_excessive_repetition(self, text, threshold=0.6):
        """Check for excessive repetition in text"""
        if len(text) < 10:
            return False
        
        words = text.split()
        if len(words) < 3:
            return True
        
        word_counts = Counter(words)
        most_common_count = word_counts.most_common(1)[0][1]
        repetition_ratio = most_common_count / len(words)
        
        return repetition_ratio > threshold
    
    def _calculate_overall_quality(self, features):
        """Calculate overall text quality score"""
        quality_components = []
        
        # Word count (reasonable length)
        word_score = min(features['word_count'] / 20, 1.0) if features['word_count'] > 0 else 0
        quality_components.append(word_score * 0.3)
        
        # Coherence
        quality_components.append(features['coherence_score'] * 0.4)
        
        # Low filler ratio is good
        filler_score = max(0, 1.0 - features['filler_ratio'] * 2)
        quality_components.append(filler_score * 0.2)
        
        # Low uncertainty is generally better for clear requests
        uncertainty_score = max(0, 1.0 - features['uncertainty_score'])
        quality_components.append(uncertainty_score * 0.1)
        
        return sum(quality_components)
    
    def get_classification_explanation(self, text):
        """Get detailed explanation of classification decision"""
        if not text:
            return "テキストが空またはNullです"
        
        features = self.analyze_text_features(text)
        result = self.classify_with_confidence(text)
        
        explanation_parts = [
            f"分類結果: {result['classification']} (信頼度: {result['confidence']:.1%})",
            f"理由: {result['reason']}",
            f"カテゴリー: {result['category']}",
            "",
            "テキスト分析:",
            f"- 単語数: {features['word_count']}",
            f"- 文の数: {features['sentence_count']}",
            f"- 一貫性スコア: {features['coherence_score']:.2f}",
            f"- フィラー語の割合: {features['filler_ratio']:.1%}",
            f"- 不確実性スコア: {features['uncertainty_score']:.2f}",
            f"- コンテキストタイプ: {features['context_type']}"
        ]
        
        if features['category_scores']:
            explanation_parts.append("")
            explanation_parts.append("カテゴリー別スコア:")
            for category, score in features['category_scores'].items():
                if score > 0:
                    explanation_parts.append(f"- {category}: {score:.1f}")
        
        return "\n".join(explanation_parts)