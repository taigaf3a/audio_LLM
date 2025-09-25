import os
from openai import OpenAI
import json
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LLMClassifier:
    """LLMを使った音声テキスト分類器"""
    
    def __init__(self):
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            logger.warning("OPENAI_API_KEY not found, LLM classification disabled")
            self.client = None
            self.enabled = False
        else:
            self.client = OpenAI(api_key=self.api_key)
            self.enabled = True
        
        # 分類プロンプトテンプレート
        self.classification_prompt = """
あなたは音声テキストの内容を分析して、以下の基準に基づいて「有効」または「無効」を判定する専門家です。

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
- 明確に無効基準に該当する場合のみ「無効」としてください

【分析するテキスト】
"{text}"

上記テキストを分析し、以下のJSON形式で回答してください：
{{
    "classification": "有効" または "無効",
    "reason": "判定理由を日本語で簡潔に説明",
    "category": "該当する場合のカテゴリ（silence/administrative/hazardous/purchase_only/valid）",
    "confidence": 0.0-1.0の信頼度スコア
}}

重要：必ずJSON形式で回答し、他の説明は不要です。
"""
    
    def classify_text(self, text):
        """
        LLMを使ってテキストを分類する
        
        Args:
            text: 転写されたテキスト
            
        Returns:
            dict: 分類結果
        """
        if not self.enabled or not self.client:
            logger.warning("LLM classification not available, using fallback")
            return self._fallback_classification(text)
        
        if not text or len(text.strip()) < 3:
            return {
                "classification": "無効",
                "reason": "テキストが短すぎるまたは空です",
                "category": "silence",
                "confidence": 0.9
            }
        
        try:
            # GPTに分類を依頼 - JSONをサポートするモデルを使用
            try:
                # 最初にgpt-4oを試す（JSONサポートあり）
                response = self.client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {
                            "role": "system",
                            "content": "あなたは音声コンテンツの分類を行う専門のAIアシスタントです。与えられた基準に従って正確に分類してください。"
                        },
                        {
                            "role": "user",
                            "content": self.classification_prompt.format(text=text[:1000])  # 長いテキストは切り詰める
                        }
                    ],
                    response_format={"type": "json_object"},
                    max_tokens=300,
                    temperature=0.1  # 一貫した結果のために低い温度を設定
                )
            except Exception as model_error:
                logger.warning(f"gpt-4o failed: {model_error}, trying fallback without JSON mode")
                # フォールバック：JSON modeなしで試す
                response = self.client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {
                            "role": "system",
                            "content": "あなたは音声コンテンツの分類を行う専門のAIアシスタントです。与えられた基準に従って正確に分類してください。必ずJSON形式で回答してください。"
                        },
                        {
                            "role": "user",
                            "content": self.classification_prompt.format(text=text[:1000])
                        }
                    ],
                    max_tokens=300,
                    temperature=0.1
                )
            
            # レスポンスを解析
            response_text = response.choices[0].message.content
            if not response_text:
                logger.error("Empty response from LLM")
                return self._fallback_classification(text)
            
            result = json.loads(response_text)
            
            # 結果を検証
            if not self._validate_result(result):
                logger.error(f"Invalid LLM response format: {response_text}")
                return self._fallback_classification(text)
            
            logger.info(f"LLM classification result: {result['classification']} ({result['confidence']:.2f})")
            return result
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response: {e}")
            return self._fallback_classification(text)
        except Exception as e:
            logger.error(f"LLM classification failed: {e}")
            return self._fallback_classification(text)
    
    def _validate_result(self, result):
        """LLMの回答結果を検証"""
        required_keys = ["classification", "reason", "category", "confidence"]
        
        if not isinstance(result, dict):
            return False
        
        for key in required_keys:
            if key not in result:
                return False
        
        # 分類値の検証
        if result["classification"] not in ["有効", "無効"]:
            return False
        
        # カテゴリの検証
        valid_categories = ["silence", "administrative", "hazardous", "purchase_only", "valid"]
        if result["category"] not in valid_categories:
            return False
        
        # 信頼度の検証
        try:
            confidence = float(result["confidence"])
            if not (0.0 <= confidence <= 1.0):
                return False
        except (ValueError, TypeError):
            return False
        
        return True
    
    def _fallback_classification(self, text):
        """LLMが利用できない場合のフォールバック分類"""
        if not text or len(text.strip()) < 5:
            return {
                "classification": "無効",
                "reason": "テキストが短すぎます",
                "category": "silence",
                "confidence": 0.8
            }
        
        text_lower = text.lower()
        
        # 簡単なキーワードベースの判定
        administrative_keywords = ['行政', '市役所', '区役所', '役場', '公務員', '手続き']
        hazardous_keywords = ['危険物', '化学物質', '有害', '毒性', '爆発物']
        purchase_keywords = ['買取', '売却', '査定', '価格確認', '値段']
        
        if any(keyword in text_lower for keyword in administrative_keywords):
            return {
                "classification": "無効",
                "reason": "行政関連のコンテンツです",
                "category": "administrative",
                "confidence": 0.7
            }
        
        if any(keyword in text_lower for keyword in hazardous_keywords):
            return {
                "classification": "無効",
                "reason": "危険物関連のコンテンツです",
                "category": "hazardous",
                "confidence": 0.7
            }
        
        if any(keyword in text_lower for keyword in purchase_keywords):
            return {
                "classification": "無効",
                "reason": "買取のみの依頼です",
                "category": "purchase_only",
                "confidence": 0.7
            }
        
        # デフォルトで有効
        return {
            "classification": "有効",
            "reason": "無効な基準に該当しません",
            "category": "valid",
            "confidence": 0.6
        }
    
    def get_detailed_analysis(self, text):
        """詳細な分析結果を取得"""
        result = self.classify_text(text)
        
        analysis = [
            f"分類結果: {result['classification']}",
            f"信頼度: {result['confidence']:.1%}",
            f"理由: {result['reason']}",
            f"カテゴリー: {result['category']}",
            "",
            f"入力テキスト（{len(text)}文字）:",
            f"'{text[:200]}{'...' if len(text) > 200 else ''}'"
        ]
        
        return "\n".join(analysis)