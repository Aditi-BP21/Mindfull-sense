import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque, defaultdict
import time

class MentalHealthClassifier:
    def __init__(self):
        """Initialize mental health classification system"""
        # 10 Advanced Mental Health States as requested
        self.mental_health_states = [
            'manic_state', 'depressive_state', 'anxiety_state', 'panic_state',
            'psychotic_state', 'ptsd_trauma_state', 'ocd_state', 'dissociative_state',
            'addiction_state', 'personality_disorder_state'
        ]
        
        self.risk_levels = {
            'manic_state': 'high', 'depressive_state': 'high', 
            'anxiety_state': 'medium', 'panic_state': 'high', 
            'psychotic_state': 'critical', 'ptsd_trauma_state': 'high',
            'ocd_state': 'medium', 'dissociative_state': 'medium',
            'addiction_state': 'high', 'personality_disorder_state': 'medium'
        }
        
        self.state_feature_weights = self.initialize_feature_weights()
        self.classification_history = deque(maxlen=200)
        self.baseline_history = deque(maxlen=100)
        self.personal_thresholds = {}
        
    def initialize_feature_weights(self) -> Dict:
        """Initialize feature importance weights for 10 advanced states"""
        return {
            'manic_state': {
                'emotion_happy': 0.25, 'emotion_anticipation': 0.2,
                'mental_agitation': 0.15, 'emotion_angry': 0.15,
                'mental_stress': 0.1, 'sentiment_positive': 0.15
            },
            'depressive_state': {
                'emotion_sad': 0.3, 'mental_depression': 0.25,
                'mental_fatigue': 0.15, 'mental_hopelessness': 0.15,
                'sentiment_negative': 0.1, 'mental_emotional_numbness': 0.05
            },
            'anxiety_state': {
                'emotion_fearful': 0.3, 'mental_anxiety': 0.25,
                'mental_stress': 0.2, 'emotion_confused': 0.1,
                'sentiment_negative': 0.1, 'emotion_calm': -0.05
            },
            'panic_state': {
                'mental_panic_attack': 0.3, 'emotion_fearful': 0.25,
                'mental_anxiety': 0.2, 'emotion_surprised': 0.15,
                'mental_stress': 0.1
            },
            'psychotic_state': {
                'mental_dissociation': 0.25, 'emotion_confused': 0.25,
                'mental_paranoia': 0.2, 'mental_agitation': 0.15,
                'emotion_fearful': 0.1, 'sentiment_negative': 0.05
            },
            'ptsd_trauma_state': {
                'emotion_fearful': 0.3, 'mental_dissociation': 0.2,
                'mental_anxiety': 0.2, 'mental_emotional_numbness': 0.15,
                'emotion_sad': 0.1, 'sentiment_negative': 0.05
            },
            'ocd_state': {
                'mental_anxiety': 0.3, 'mental_stress': 0.25,
                'emotion_fearful': 0.2, 'emotion_confused': 0.15,
                'mental_agitation': 0.1
            },
            'dissociative_state': {
                'mental_dissociation': 0.35, 'mental_emotional_numbness': 0.25,
                'emotion_confused': 0.2, 'emotion_calm': 0.1,
                'mental_fatigue': 0.1
            },
            'addiction_state': {
                'mental_anxiety': 0.25, 'mental_stress': 0.2,
                'emotion_sad': 0.2, 'mental_agitation': 0.15,
                'emotion_angry': 0.1, 'sentiment_negative': 0.1
            },
            'personality_disorder_state': {
                'emotion_angry': 0.25, 'mental_emotional_numbness': 0.2,
                'mental_dissociation': 0.15, 'emotion_confused': 0.15,
                'mental_anxiety': 0.15, 'sentiment_negative': 0.1
            }
        }
        
    def classify_states(self, fused_features: Dict) -> Dict:
        """Classify mental health states from fused multimodal features"""
        try:
            if not fused_features:
                return self.get_default_classification()
                
            raw_scores = self.calculate_raw_state_scores(fused_features)
            smoothed_scores = self.apply_temporal_smoothing(raw_scores)
            final_scores = self.normalize_scores(smoothed_scores)
            
            self.classification_history.append({
                'timestamp': time.time(),
                'raw_scores': raw_scores.copy(),
                'final_scores': final_scores.copy(),
                'features': fused_features.copy()
            })
            
            return final_scores
        except Exception as e:
            print(f"Classification error: {e}")
            return self.get_default_classification()
            
    def calculate_raw_state_scores(self, fused_features: Dict) -> Dict:
        """Calculate raw classification scores"""
        state_scores = {}
        for state, feature_weights in self.state_feature_weights.items():
            state_score = 0.0
            total_weight = 0.0
            for feature_name, weight in feature_weights.items():
                if feature_name in fused_features:
                    feature_value = fused_features[feature_name]
                    state_score += weight * feature_value
                    total_weight += weight
            if total_weight > 0:
                state_scores[state] = min(state_score / total_weight, 1.0)
            else:
                state_scores[state] = 0.1
        state_scores = self.apply_contextual_adjustments(state_scores, fused_features)
        return state_scores
        
    def apply_contextual_adjustments(self, state_scores: Dict, fused_features: Dict) -> Dict:
        """Apply contextual adjustments"""
        adjusted_scores = state_scores.copy()
        negative_sentiment = fused_features.get('sentiment_negative', 0.0)
        if negative_sentiment > 0.7:
            boost_factor = (negative_sentiment - 0.7) * 0.5
            adjusted_scores['depressive_episode'] = min(adjusted_scores['depressive_episode'] + boost_factor, 1.0)
            adjusted_scores['hopelessness'] = min(adjusted_scores['hopelessness'] + boost_factor, 1.0)
        
        stress_level = fused_features.get('mental_stress', 0.0)
        if stress_level > 0.6:
            boost_factor = (stress_level - 0.6) * 0.3
            adjusted_scores['anxiety'] = min(adjusted_scores['anxiety'] + boost_factor, 1.0)
            adjusted_scores['panic_attack'] = min(adjusted_scores['panic_attack'] + boost_factor * 0.8, 1.0)
        
        anger_level = fused_features.get('emotion_anger', 0.0)
        if anger_level > 0.5:
            boost_factor = (anger_level - 0.5) * 0.4
            adjusted_scores['aggression'] = min(adjusted_scores['aggression'] + boost_factor, 1.0)
            adjusted_scores['extreme_anger'] = min(adjusted_scores['extreme_anger'] + boost_factor, 1.0)
        
        return adjusted_scores
        
    def apply_temporal_smoothing(self, current_scores: Dict) -> Dict:
        """Apply temporal smoothing"""
        if len(self.classification_history) < 2:
            return current_scores
        recent_scores = [entry['final_scores'] for entry in self.classification_history[-3:]]
        smoothed_scores = {}
        for state in current_scores:
            recent_values = [current_scores[state]]
            for scores in recent_scores:
                if state in scores:
                    recent_values.append(scores[state])
            weights = np.array([0.5, 0.3, 0.2])[:len(recent_values)]
            weights = weights / np.sum(weights)
            smoothed_scores[state] = np.average(recent_values, weights=weights)
        return smoothed_scores
        
    def normalize_scores(self, scores: Dict) -> Dict:
        """Normalize scores"""
        normalized_scores = {}
        for state, score in scores.items():
            normalized_score = min(max(score, 0.0), 1.0)
            normalized_scores[state] = normalized_score
        return normalized_scores
        
    def assess_risk(self, mental_states: Dict) -> Dict:
        """Assess overall risk levels"""
        try:
            critical_risk = self.calculate_critical_risk(mental_states)
            high_risk = self.calculate_high_risk(mental_states)
            medium_risk = self.calculate_medium_risk(mental_states)
            overall_risk = critical_risk * 0.6 + high_risk * 0.3 + medium_risk * 0.1
            
            risk_assessment = {
                'critical_risk': critical_risk,
                'high_risk': high_risk,
                'medium_risk': medium_risk,
                'overall_risk': min(overall_risk, 1.0),
                'immediate_intervention_needed': critical_risk > 0.6,
                'professional_help_recommended': overall_risk > 0.4,
                'monitoring_recommended': overall_risk > 0.2
            }
            risk_assessment.update(self.calculate_specific_risks(mental_states))
            return risk_assessment
        except Exception as e:
            print(f"Risk assessment error: {e}")
            return self.get_default_risk_assessment()
            
    def calculate_critical_risk(self, mental_states: Dict) -> float:
        """Calculate critical risk level"""
        critical_states = ['psychotic_state']
        critical_scores = [mental_states.get(state, 0.0) for state in critical_states]
        return max(critical_scores) if critical_scores else 0.0
        
    def calculate_high_risk(self, mental_states: Dict) -> float:
        """Calculate high risk level"""
        high_risk_states = [
            'manic_state', 'depressive_state', 'panic_state',
            'ptsd_trauma_state', 'addiction_state'
        ]
        high_risk_scores = [mental_states.get(state, 0.0) for state in high_risk_states]
        return max(high_risk_scores) if high_risk_scores else 0.0
        
    def calculate_medium_risk(self, mental_states: Dict) -> float:
        """Calculate medium risk level"""
        medium_risk_states = [
            'anxiety_state', 'ocd_state', 'dissociative_state', 'personality_disorder_state'
        ]
        medium_risk_scores = [mental_states.get(state, 0.0) for state in medium_risk_states]
        return np.mean(medium_risk_scores) if medium_risk_scores else 0.0
        
    def calculate_specific_risks(self, mental_states: Dict) -> Dict:
        """Calculate specific risk indicators"""
        specific_risks = {}
        
        # Severe mental health crisis
        crisis_indicators = ['psychotic_state', 'panic_state']
        crisis_scores = [mental_states.get(state, 0.0) for state in crisis_indicators]
        specific_risks['crisis_risk'] = max(crisis_scores) if crisis_scores else 0.0
        
        # Severe depression risk
        depression_indicators = ['depressive_state', 'dissociative_state']
        depression_scores = [mental_states.get(state, 0.0) for state in depression_indicators]
        specific_risks['severe_depression_risk'] = max(depression_scores) if depression_scores else 0.0
        
        return specific_risks
        
    def get_default_classification(self) -> Dict:
        """Return default classification"""
        return {state: 0.1 for state in self.mental_health_states}
        
    def get_default_risk_assessment(self) -> Dict:
        """Return default risk assessment"""
        return {
            'critical_risk': 0.0, 'high_risk': 0.1, 'medium_risk': 0.2,
            'overall_risk': 0.1, 'immediate_intervention_needed': False,
            'professional_help_recommended': False, 'monitoring_recommended': True,
            'self_harm_risk': 0.0, 'suicide_risk': 0.0
        }
