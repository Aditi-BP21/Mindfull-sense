import numpy as np
from typing import Dict, List, Optional
from collections import defaultdict
import time

class MultimodalFusion:
    def __init__(self):
        """Initialize multimodal fusion with attention mechanisms"""
        self.modality_weights = {'face': 0.35, 'voice': 0.35, 'text': 0.30}
        self.attention_temperature = 2.0
        self.min_confidence_threshold = 0.1
        self.fusion_history = []
        
    def fuse_modalities(self, modal_results: Dict) -> Dict:
        """Fuse results from multiple modalities using attention mechanisms"""
        if not modal_results:
            return self.get_default_fused_features()
            
        try:
            normalized_features = self.extract_and_normalize_features(modal_results)
            attention_weights = self.calculate_attention_weights(modal_results, normalized_features)
            fused_features = self.weighted_fusion(normalized_features, attention_weights)
            consistency_scores = self.check_cross_modal_consistency(normalized_features)
            final_features = self.consistency_adjusted_fusion(fused_features, consistency_scores)
            final_features = self.add_temporal_context(final_features)
            
            self.fusion_history.append({
                'timestamp': time.time(),
                'modal_results': modal_results.copy(),
                'fused_features': final_features.copy(),
                'attention_weights': attention_weights.copy(),
                'consistency_scores': consistency_scores
            })
            
            return final_features
        except Exception as e:
            print(f"Fusion error: {e}")
            return self.get_default_fused_features()
            
    def extract_and_normalize_features(self, modal_results: Dict) -> Dict:
        """Extract and normalize features from each modality"""
        normalized_features = {}
        for modality, results in modal_results.items():
            if modality == 'face':
                normalized_features['face'] = self.normalize_facial_features(results)
            elif modality == 'voice':
                normalized_features['voice'] = self.normalize_voice_features(results)
            elif modality == 'text':
                normalized_features['text'] = self.normalize_text_features(results)
        return normalized_features
        
    def normalize_facial_features(self, facial_results: Dict) -> Dict:
        """Normalize facial analysis results"""
        features = {}
        emotions = facial_results.get('emotions', {})
        for emotion, score in emotions.items():
            features[f'emotion_{emotion}'] = min(max(score, 0.0), 1.0)
        mental_indicators = facial_results.get('mental_indicators', {})
        for indicator, score in mental_indicators.items():
            features[f'mental_{indicator}'] = min(max(score, 0.0), 1.0)
        features['confidence'] = facial_results.get('confidence', 0.0)
        features['landmarks_detected'] = 1.0 if facial_results.get('landmarks_detected', False) else 0.0
        return features
        
    def normalize_voice_features(self, voice_results: Dict) -> Dict:
        """Normalize voice analysis results"""
        features = {}
        emotions = voice_results.get('emotions', {})
        for emotion, score in emotions.items():
            features[f'emotion_{emotion}'] = min(max(score, 0.0), 1.0)
        mental_indicators = voice_results.get('mental_indicators', {})
        for indicator, score in mental_indicators.items():
            features[f'mental_{indicator}'] = min(max(score, 0.0), 1.0)
        features['confidence'] = voice_results.get('confidence', 0.0)
        audio_quality = voice_results.get('audio_quality', {})
        features['audio_snr'] = min(max(audio_quality.get('snr', 20.0) / 60.0, 0.0), 1.0)
        return features
        
    def normalize_text_features(self, text_results: Dict) -> Dict:
        """Normalize text analysis results"""
        features = {}
        emotions = text_results.get('emotions', {})
        for emotion, score in emotions.items():
            features[f'emotion_{emotion}'] = min(max(score, 0.0), 1.0)
        mental_indicators = text_results.get('mental_indicators', {})
        for indicator, score in mental_indicators.items():
            features[f'mental_{indicator}'] = min(max(score, 0.0), 1.0)
        sentiment = text_results.get('sentiment', {})
        for sent_type, score in sentiment.items():
            features[f'sentiment_{sent_type}'] = min(max(score, 0.0), 1.0)
        risk_scores = text_results.get('risk_scores', {})
        for risk_type, score in risk_scores.items():
            if isinstance(score, (int, float)):
                features[f'risk_{risk_type}'] = min(max(score, 0.0), 1.0)
        features['confidence'] = text_results.get('confidence', 0.0)
        return features
        
    def calculate_attention_weights(self, modal_results: Dict, normalized_features: Dict) -> Dict:
        """Calculate attention weights for each modality"""
        attention_weights = {}
        confidence_weights = {}
        
        for modality in modal_results.keys():
            confidence = normalized_features.get(modality, {}).get('confidence', 0.0)
            confidence_weights[modality] = max(confidence, self.min_confidence_threshold)
        
        total_confidence = sum(confidence_weights.values())
        if total_confidence > 0:
            for modality in confidence_weights:
                confidence_weights[modality] /= total_confidence
        else:
            num_modalities = len(modal_results)
            for modality in modal_results.keys():
                confidence_weights[modality] = 1.0 / num_modalities
                
        for modality, base_weight in self.modality_weights.items():
            if modality in confidence_weights:
                attention_weights[modality] = 0.6 * confidence_weights[modality] + 0.4 * base_weight
            else:
                attention_weights[modality] = 0.0
                
        total_weight = sum(attention_weights.values())
        if total_weight > 0:
            attention_weights = {k: v / total_weight for k, v in attention_weights.items()}
        else:
            attention_weights = {k: 1.0 / len(attention_weights) for k in attention_weights.keys()}
        return attention_weights
        
    def weighted_fusion(self, normalized_features: Dict, attention_weights: Dict) -> Dict:
        """Perform weighted fusion of normalized features"""
        fused_features = defaultdict(float)
        all_features = set()
        for modality_features in normalized_features.values():
            all_features.update(modality_features.keys())
            
        for feature_name in all_features:
            weighted_sum = 0.0
            total_weight = 0.0
            for modality, features in normalized_features.items():
                if feature_name in features and modality in attention_weights:
                    weight = attention_weights[modality]
                    value = features[feature_name]
                    weighted_sum += weight * value
                    total_weight += weight
            if total_weight > 0:
                fused_features[feature_name] = weighted_sum / total_weight
            else:
                fused_features[feature_name] = 0.0
        return dict(fused_features)
        
    def check_cross_modal_consistency(self, normalized_features: Dict) -> Dict:
        """Check consistency across modalities"""
        consistency_scores = {}
        if len(normalized_features) < 2:
            return {'overall_consistency': 1.0}
        
        emotion_features = ['emotion_happiness', 'emotion_sadness', 'emotion_anger', 'emotion_fear']
        emotion_consistency = self.calculate_feature_consistency(normalized_features, emotion_features)
        consistency_scores['emotion_consistency'] = emotion_consistency
        
        mental_features = ['mental_depression', 'mental_anxiety', 'mental_stress']
        mental_consistency = self.calculate_feature_consistency(normalized_features, mental_features)
        consistency_scores['mental_consistency'] = mental_consistency
        consistency_scores['overall_consistency'] = (emotion_consistency + mental_consistency) / 2
        return consistency_scores
        
    def calculate_feature_consistency(self, normalized_features: Dict, feature_names: List[str]) -> float:
        """Calculate consistency for specific features"""
        if len(normalized_features) < 2:
            return 1.0
        consistencies = []
        for feature_name in feature_names:
            values = []
            for modality, features in normalized_features.items():
                if feature_name in features:
                    values.append(features[feature_name])
            if len(values) >= 2:
                mean_val = np.mean(values)
                std_val = np.std(values)
                if mean_val > 0:
                    cv = std_val / mean_val
                    consistency = max(0.0, 1.0 - cv)
                else:
                    consistency = 1.0 if std_val == 0 else 0.0
                consistencies.append(consistency)
        return np.mean(consistencies) if consistencies else 1.0
        
    def consistency_adjusted_fusion(self, fused_features: Dict, consistency_scores: Dict) -> Dict:
        """Adjust fusion results based on consistency"""
        adjusted_features = fused_features.copy()
        overall_consistency = consistency_scores.get('overall_consistency', 1.0)
        
        if overall_consistency < 0.5:
            confidence_reduction = (0.5 - overall_consistency) * 0.5
            for feature_name in adjusted_features:
                if 'confidence' not in feature_name:
                    current_value = adjusted_features[feature_name]
                    if current_value > 0.7:
                        adjusted_features[feature_name] = current_value * (1.0 - confidence_reduction)
                        
        adjusted_features['fusion_consistency'] = overall_consistency
        adjusted_features['fusion_reliability'] = min(overall_consistency * 2.0, 1.0)
        return adjusted_features
        
    def add_temporal_context(self, current_features: Dict) -> Dict:
        """Add temporal context from previous fusion results"""
        enhanced_features = current_features.copy()
        if len(self.fusion_history) < 2:
            enhanced_features['temporal_stability'] = 0.5
            return enhanced_features
        
        recent_history = self.fusion_history[-3:] if len(self.fusion_history) >= 3 else self.fusion_history
        stability_scores = []
        
        for feature_name in current_features:
            if 'confidence' in feature_name or 'temporal' in feature_name or 'fusion' in feature_name:
                continue
            current_value = current_features[feature_name]
            historical_values = []
            for entry in recent_history:
                if feature_name in entry['fused_features']:
                    historical_values.append(entry['fused_features'][feature_name])
            if len(historical_values) >= 2:
                mean_historical = np.mean(historical_values)
                std_historical = np.std(historical_values)
                if std_historical > 0:
                    deviation = abs(current_value - mean_historical) / std_historical
                    stability = max(0.0, 1.0 - deviation / 2.0)
                else:
                    stability = 1.0 if abs(current_value - mean_historical) < 0.1 else 0.5
                stability_scores.append(stability)
                
        enhanced_features['temporal_stability'] = np.mean(stability_scores) if stability_scores else 0.5
        return enhanced_features
        
    def get_default_fused_features(self) -> Dict:
        """Return default fused features"""
        return {
            'emotion_happiness': 0.15, 'emotion_sadness': 0.15, 'emotion_anger': 0.1,
            'emotion_fear': 0.1, 'emotion_neutral': 0.5, 'mental_depression': 0.2,
            'mental_anxiety': 0.2, 'mental_stress': 0.2, 'mental_fatigue': 0.1,
            'confidence': 0.1, 'fusion_consistency': 0.5, 'fusion_reliability': 0.3,
            'temporal_stability': 0.5
        }
