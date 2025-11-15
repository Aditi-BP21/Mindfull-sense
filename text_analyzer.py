import re
import numpy as np
from typing import Dict, List, Tuple
from collections import Counter, deque
import time

class TextAnalyzer:
    def __init__(self):
        """Initialize text analysis components"""
        self.analysis_history = deque(maxlen=100)
        self.models_loaded = False
        self.mental_health_patterns = self.initialize_patterns()
        self.emotion_lexicon = self.initialize_emotion_lexicon()
        
    def initialize_patterns(self) -> Dict:
        """Initialize mental health detection patterns for 10 advanced states"""
        return {
            'manic_state': [
                r'\b(manic|hyper|hyperactive|too much energy|can\'t stop|racing thoughts)\b',
                r'\b(feeling great|on top of the world|unstoppable|invincible|euphoric)\b',
                r'\b(can\'t sleep|don\'t need sleep|sleep is waste|too excited)\b',
                r'\b(spending spree|impulsive|risky|grandiose|god-like)\b',
            ],
            'depressive_state': [
                r'\b(depressed|sad|hopeless|worthless|empty|numb|lonely|isolated)\b',
                r'\b(can\'t sleep|insomnia|tired|exhausted|fatigue|no energy)\b',
                r'\b(no motivation|don\'t care|giving up|want to die|suicidal)\b',
                r'\b(cry|crying|tears|weeping|sobbing|despairing)\b',
            ],
            'anxiety_state': [
                r'\b(anxious|worried|nervous|scared|afraid|fearful|terrified)\b',
                r'\b(can\'t breathe|heart racing|sweating|trembling|shaking)\b',
                r'\b(overwhelming|stressed|tense|restless|on edge|can\'t relax)\b',
                r'\b(what if|catastrophe|disaster|doom|dread)\b',
            ],
            'panic_state': [
                r'\b(panic attack|panic|can\'t breathe|heart pounding|chest tight)\b',
                r'\b(dizzy|lightheaded|fear of dying|losing control|going crazy)\b',
                r'\b(choking|suffocating|hyperventilating|passing out)\b',
                r'\b(intense fear|terror|overwhelming panic|panic mode)\b',
            ],
            'psychotic_state': [
                r'\b(voices|hearing things|seeing things|hallucinations|visions)\b',
                r'\b(not real|reality breaking|losing my mind|going crazy|insane)\b',
                r'\b(paranoid|they\'re watching|conspiracy|out to get me|persecuted)\b',
                r'\b(delusions|false beliefs|special powers|chosen one|messages)\b',
            ],
            'ptsd_trauma_state': [
                r'\b(flashback|reliving|trauma|traumatic|haunted|nightmares)\b',
                r'\b(triggered|hypervigilant|always alert|can\'t feel safe)\b',
                r'\b(memories|intrusive thoughts|can\'t forget|keeps coming back)\b',
                r'\b(abuse|assault|violence|attack|war|disaster|accident)\b',
            ],
            'ocd_state': [
                r'\b(obsessive|compulsive|OCD|obsessed|can\'t stop thinking)\b',
                r'\b(rituals|checking|washing|counting|repeating|must do)\b',
                r'\b(intrusive thoughts|unwanted thoughts|contamination|germs)\b',
                r'\b(need to|have to|compelled|driven to|can\'t resist)\b',
            ],
            'dissociative_state': [
                r'\b(dissociation|not real|disconnected|floating|watching myself)\b',
                r'\b(outside my body|out of body|foggy|hazy|dreamlike|unreal)\b',
                r'\b(detached|spaced out|zoned out|autopilot|robot)\b',
                r'\b(lost time|can\'t remember|blank|missing time|blackout)\b',
            ],
            'addiction_state': [
                r'\b(addiction|addicted|dependent|can\'t stop|need it|crave|craving)\b',
                r'\b(withdrawal|detox|using|drinking|drugs|alcohol|substance)\b',
                r'\b(relapse|clean|sober|recovery|abstinence|sobriety)\b',
                r'\b(compulsion|habit|obsession|fix|high|escape)\b',
            ],
            'personality_disorder_state': [
                r'\b(borderline|BPD|unstable|mood swings|identity|who am I)\b',
                r'\b(fear of abandonment|empty|chronic emptiness|splitting)\b',
                r'\b(impulsive|reckless|self-destructive|unstable relationships)\b',
                r'\b(intense emotions|emotional rollercoaster|black and white)\b',
            ]
        }
        
    def initialize_emotion_lexicon(self) -> Dict:
        """Initialize emotion word lexicon - 10 emotions"""
        return {
            'happy': ['happy', 'joyful', 'excited', 'elated', 'cheerful', 'glad', 'pleased', 'delighted', 'content'],
            'sad': ['sad', 'unhappy', 'depressed', 'melancholy', 'sorrowful', 'gloomy', 'miserable', 'dejected', 'down'],
            'angry': ['angry', 'mad', 'furious', 'irritated', 'annoyed', 'rage', 'outraged', 'frustrated', 'resentful'],
            'fearful': ['afraid', 'scared', 'fearful', 'terrified', 'anxious', 'nervous', 'worried', 'frightened', 'panicked'],
            'surprised': ['surprised', 'amazed', 'astonished', 'shocked', 'startled', 'stunned', 'astounded', 'dumbfounded'],
            'disgusted': ['disgusted', 'repulsed', 'revolted', 'nauseated', 'sick', 'appalled', 'grossed out'],
            'trusting': ['trust', 'trusting', 'confident', 'secure', 'safe', 'comfortable', 'reassured', 'faith'],
            'anticipation': ['anticipating', 'expecting', 'looking forward', 'eager', 'hopeful', 'optimistic', 'excited'],
            'calm': ['calm', 'relaxed', 'peaceful', 'serene', 'tranquil', 'composed', 'zen', 'balanced', 'centered'],
            'confused': ['confused', 'puzzled', 'uncertain', 'unsure', 'bewildered', 'perplexed', 'lost', 'disoriented']
        }
        
    def analyze_text(self, text: str) -> Dict:
        """Analyze text for mental health indicators and emotions"""
        try:
            if not text or len(text.strip()) < 3:
                return self.get_neutral_text_results()
                
            processed_text = self.preprocess_text(text)
            text_features = self.extract_text_features(processed_text)
            emotions = self.analyze_emotions(text, processed_text)
            mental_indicators = self.detect_mental_health_indicators(processed_text)
            sentiment = self.analyze_sentiment(text)
            risk_scores = self.calculate_risk_scores(mental_indicators, emotions, sentiment)
            
            self.analysis_history.append({
                'timestamp': time.time(),
                'text': text[:100] + '...' if len(text) > 100 else text,
                'features': text_features,
                'emotions': emotions,
                'mental_indicators': mental_indicators,
                'sentiment': sentiment,
                'risk_scores': risk_scores
            })
            
            return {
                'emotions': emotions,
                'mental_indicators': mental_indicators,
                'sentiment': sentiment,
                'risk_scores': risk_scores,
                'text_features': text_features,
                'confidence': self.calculate_confidence(text, text_features)
            }
            
        except Exception as e:
            return {'error': str(e), **self.get_neutral_text_results()}
            
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for analysis"""
        text = text.lower()
        text = re.sub(r'\s+', ' ', text).strip()
        contractions = {
            "can't": "cannot", "won't": "will not", "n't": " not",
            "'re": " are", "'ve": " have", "'ll": " will",
            "'d": " would", "'m": " am"
        }
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)
        return text
        
    def extract_text_features(self, text: str) -> Dict:
        """Extract linguistic features from text"""
        features = {}
        try:
            words = text.split()
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            features['word_count'] = len(words)
            features['sentence_count'] = len(sentences)
            features['avg_word_length'] = np.mean([len(word) for word in words]) if words else 0
            
            first_person_pronouns = ['i', 'me', 'my', 'myself', 'mine']
            first_person_count = sum(words.count(pronoun) for pronoun in first_person_pronouns)
            features['first_person_ratio'] = first_person_count / len(words) if words else 0
            
            negative_words = ['no', 'not', 'never', 'none', 'nothing']
            negative_count = sum(words.count(word) for word in negative_words)
            features['negative_word_ratio'] = negative_count / len(words) if words else 0
            
            return features
        except Exception:
            return {'word_count': 0, 'sentence_count': 0, 'avg_word_length': 0,
                    'first_person_ratio': 0, 'negative_word_ratio': 0}
            
    def analyze_emotions(self, original_text: str, processed_text: str) -> Dict:
        """Analyze emotions in text - 10 emotions"""
        emotions = self.lexicon_based_emotion_analysis(processed_text)
        
        all_emotions = ['happy', 'sad', 'angry', 'fearful', 'surprised', 'disgusted', 'trusting', 'anticipation', 'calm', 'confused']
        for emotion in all_emotions:
            if emotion not in emotions:
                emotions[emotion] = 0.05
                
        total = sum(emotions.values())
        if total > 0:
            emotions = {k: v / total for k, v in emotions.items()}
        return emotions
        
    def lexicon_based_emotion_analysis(self, text: str) -> Dict:
        """Analyze emotions using word lexicon"""
        words = text.split()
        emotion_scores = {}
        for emotion, word_list in self.emotion_lexicon.items():
            score = sum(1 for word in words if word in word_list)
            emotion_scores[emotion] = score / len(words) if words else 0
        return emotion_scores
        
    def detect_mental_health_indicators(self, text: str) -> Dict:
        """Detect mental health indicators using pattern matching"""
        indicators = {}
        
        for condition, patterns in self.mental_health_patterns.items():
            score = 0
            for pattern in patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                score += len(matches)
            indicators[condition] = min(score / 5.0, 1.0)
            
        words = text.split()
        word_count = len(words)
        
        if word_count > 0:
            crisis_words = ['crisis', 'emergency', 'help me', 'save me', 'desperate']
            crisis_score = sum(1 for word in crisis_words if word in text)
            if crisis_score > 0:
                indicators['suicidal_ideation'] = min(indicators.get('suicidal_ideation', 0) + 0.3, 1.0)
                
        return indicators
        
    def analyze_sentiment(self, text: str) -> Dict:
        """Analyze sentiment"""
        return self.simple_sentiment_analysis(text)
        
    def simple_sentiment_analysis(self, text: str) -> Dict:
        """Simple lexicon-based sentiment analysis"""
        positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'love', 'like', 'happy']
        negative_words = ['bad', 'terrible', 'awful', 'horrible', 'hate', 'sad', 'angry', 'worried']
        
        words = text.lower().split()
        positive_score = sum(1 for word in words if word in positive_words)
        negative_score = sum(1 for word in words if word in negative_words)
        total_score = positive_score + negative_score
        
        if total_score == 0:
            return {'positive': 0.3, 'negative': 0.3, 'neutral': 0.4}
        else:
            return {
                'positive': positive_score / total_score,
                'negative': negative_score / total_score,
                'neutral': max(0.1, 1.0 - (positive_score + negative_score) / len(words))
            }
            
    def calculate_risk_scores(self, mental_indicators: Dict, emotions: Dict, sentiment: Dict) -> Dict:
        """Calculate comprehensive risk scores"""
        risk_scores = {}
        try:
            high_risk_conditions = ['suicidal_ideation', 'self_harm', 'panic_attack']
            high_risk_score = max([mental_indicators.get(condition, 0) for condition in high_risk_conditions])
            
            medium_risk_conditions = ['depression', 'extreme_stress', 'hopelessness', 'dissociation']
            medium_risk_score = max([mental_indicators.get(condition, 0) for condition in medium_risk_conditions])
            
            distress_emotions = ['sadness', 'anger', 'fear']
            emotional_distress = sum([emotions.get(emotion, 0) for emotion in distress_emotions])
            
            overall_risk = high_risk_score * 0.5 + medium_risk_score * 0.3 + emotional_distress * 0.2
            
            negative_sentiment = sentiment.get('negative', 0)
            if negative_sentiment > 0.7:
                overall_risk = min(overall_risk + 0.1, 1.0)
                
            risk_scores = {
                'high_risk': high_risk_score,
                'medium_risk': medium_risk_score,
                'emotional_distress': emotional_distress,
                'overall_risk': overall_risk,
                'immediate_intervention': high_risk_score > 0.6,
                'professional_help_recommended': overall_risk > 0.5
            }
            return risk_scores
        except Exception:
            return {'high_risk': 0.1, 'medium_risk': 0.2, 'emotional_distress': 0.2,
                    'overall_risk': 0.2, 'immediate_intervention': False, 'professional_help_recommended': False}
            
    def calculate_confidence(self, text: str, features: Dict) -> float:
        """Calculate confidence in text analysis"""
        try:
            confidence = 1.0
            word_count = features.get('word_count', 0)
            if word_count < 5: confidence *= 0.3
            elif word_count < 10: confidence *= 0.6
            elif word_count < 20: confidence *= 0.8
            if not self.models_loaded: confidence *= 0.7
            if word_count > 50: confidence = min(confidence * 1.2, 1.0)
            return min(max(confidence, 0.1), 1.0)
        except Exception:
            return 0.5
            
    def get_neutral_text_results(self) -> Dict:
        """Return neutral text analysis results"""
        return {
            'emotions': {
                'happy': 0.1, 'sad': 0.1, 'angry': 0.05, 'fearful': 0.05,
                'surprised': 0.05, 'disgusted': 0.05, 'trusting': 0.1,
                'anticipation': 0.05, 'calm': 0.35, 'confused': 0.05
            },
            'mental_indicators': {
                'manic_state': 0.05, 'depressive_state': 0.1, 'anxiety_state': 0.1, 
                'panic_state': 0.05, 'psychotic_state': 0.0, 'ptsd_trauma_state': 0.05,
                'ocd_state': 0.05, 'dissociative_state': 0.05, 'addiction_state': 0.05,
                'personality_disorder_state': 0.05
            },
            'sentiment': {'positive': 0.3, 'negative': 0.3, 'neutral': 0.4},
            'risk_scores': {'high_risk': 0.0, 'medium_risk': 0.1, 'emotional_distress': 0.2, 'overall_risk': 0.1,
                           'immediate_intervention': False, 'professional_help_recommended': False},
            'text_features': {},
            'confidence': 0.0
        }
