import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Tuple, List
import time
from collections import deque

class FacialAnalyzer:
    def __init__(self):
        """Initialize facial analysis components"""
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Mental health relevant facial features
        self.facial_features_history = deque(maxlen=30)
        
        # Landmark indices for key facial features
        self.landmark_indices = {
            'left_eye': [33, 7, 163, 144, 145, 153],
            'right_eye': [362, 382, 381, 380, 374, 373],
            'mouth_outer': [61, 84, 17, 314],
            'left_eyebrow': [46, 53, 52, 51, 48],
            'right_eyebrow': [276, 283, 282, 281, 278]
        }
        
    def analyze_frame(self, image: np.ndarray) -> Dict:
        """Analyze a single frame for mental health indicators"""
        try:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_image)
            
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                features = self.extract_mental_health_features(face_landmarks, image.shape)
                emotions = self.analyze_emotions(features)
                mental_indicators = self.detect_mental_health_indicators(features)
                
                self.facial_features_history.append({
                    'timestamp': time.time(),
                    'features': features,
                    'emotions': emotions,
                    'mental_indicators': mental_indicators
                })
                
                return {
                    'emotions': emotions,
                    'mental_indicators': mental_indicators,
                    'features': features,
                    'confidence': self.calculate_confidence(features),
                    'landmarks_detected': True
                }
            else:
                return {
                    'emotions': self.get_neutral_emotions(),
                    'mental_indicators': self.get_neutral_indicators(),
                    'features': {},
                    'confidence': 0.0,
                    'landmarks_detected': False
                }
                
        except Exception as e:
            return {
                'error': str(e),
                'emotions': self.get_neutral_emotions(),
                'mental_indicators': self.get_neutral_indicators(),
                'features': {},
                'confidence': 0.0,
                'landmarks_detected': False
            }
            
    def extract_mental_health_features(self, landmarks, image_shape: Tuple[int, int, int]) -> Dict:
        """Extract features relevant to mental health assessment"""
        h, w, _ = image_shape
        features = {}
        
        try:
            landmark_points = []
            for landmark in landmarks.landmark:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                landmark_points.append((x, y))
            
            features['left_eye_aspect_ratio'] = self.calculate_eye_aspect_ratio(
                landmark_points, self.landmark_indices['left_eye']
            )
            features['right_eye_aspect_ratio'] = self.calculate_eye_aspect_ratio(
                landmark_points, self.landmark_indices['right_eye']
            )
            features['mouth_aspect_ratio'] = self.calculate_mouth_aspect_ratio(
                landmark_points, self.landmark_indices['mouth_outer']
            )
            features['eyebrow_height'] = self.calculate_eyebrow_height(
                landmark_points, self.landmark_indices['left_eyebrow'], self.landmark_indices['right_eyebrow']
            )
            features['facial_asymmetry'] = self.calculate_facial_asymmetry(landmark_points)
            features['smile_intensity'] = self.calculate_smile_intensity(
                landmark_points, self.landmark_indices['mouth_outer']
            )
            features['frown_intensity'] = self.calculate_frown_intensity(
                landmark_points, self.landmark_indices['mouth_outer']
            )
            features['jaw_tension'] = self.calculate_jaw_tension(landmark_points)
            features['forehead_tension'] = self.calculate_forehead_tension(landmark_points)
            
            return features
            
        except Exception as e:
            return {'error': str(e)}
            
    def calculate_eye_aspect_ratio(self, landmarks: List[Tuple[int, int]], eye_indices: List[int]) -> float:
        """Calculate Eye Aspect Ratio for drowsiness detection"""
        try:
            if len(eye_indices) < 6:
                return 0.3
                
            p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_indices[:6]]
            v1 = np.linalg.norm(np.array(p2) - np.array(p6))
            v2 = np.linalg.norm(np.array(p3) - np.array(p5))
            h = np.linalg.norm(np.array(p1) - np.array(p4))
            ear = (v1 + v2) / (2.0 * h + 1e-6)
            return min(max(ear, 0.0), 1.0)
        except Exception:
            return 0.3
            
    def calculate_mouth_aspect_ratio(self, landmarks: List[Tuple[int, int]], mouth_indices: List[int]) -> float:
        """Calculate mouth aspect ratio"""
        try:
            if len(mouth_indices) < 4:
                return 0.3
                
            left_corner = landmarks[mouth_indices[0]]
            right_corner = landmarks[mouth_indices[1]]
            top_lip = landmarks[mouth_indices[2]]
            bottom_lip = landmarks[mouth_indices[3]]
            
            width = np.linalg.norm(np.array(left_corner) - np.array(right_corner))
            height = np.linalg.norm(np.array(top_lip) - np.array(bottom_lip))
            mar = height / (width + 1e-6)
            return min(max(mar, 0.0), 2.0)
        except Exception:
            return 0.3
            
    def calculate_eyebrow_height(self, landmarks: List[Tuple[int, int]], left_brow: List[int], right_brow: List[int]) -> float:
        """Calculate eyebrow height"""
        try:
            left_height = np.mean([landmarks[i][1] for i in left_brow[:5]])
            right_height = np.mean([landmarks[i][1] for i in right_brow[:5]])
            face_height = landmarks[10][1] - landmarks[151][1] if len(landmarks) > 151 else 100
            avg_height = (left_height + right_height) / 2
            normalized_height = 1.0 - (avg_height / (face_height + 1e-6))
            return min(max(normalized_height, 0.0), 1.0)
        except Exception:
            return 0.5
            
    def calculate_facial_asymmetry(self, landmarks: List[Tuple[int, int]]) -> float:
        """Calculate facial asymmetry"""
        try:
            if len(landmarks) < 100:
                return 0.1
                
            left_eye_center = landmarks[33] if len(landmarks) > 33 else (0, 0)
            right_eye_center = landmarks[362] if len(landmarks) > 362 else (0, 0)
            nose_tip = landmarks[1] if len(landmarks) > 1 else (0, 0)
            
            left_distance = np.linalg.norm(np.array(left_eye_center) - np.array(nose_tip))
            right_distance = np.linalg.norm(np.array(right_eye_center) - np.array(nose_tip))
            
            asymmetry = abs(left_distance - right_distance) / (left_distance + right_distance + 1e-6)
            return min(max(asymmetry, 0.0), 1.0)
        except Exception:
            return 0.1
            
    def calculate_smile_intensity(self, landmarks: List[Tuple[int, int]], mouth_indices: List[int]) -> float:
        """Calculate smile intensity"""
        try:
            if len(mouth_indices) < 4:
                return 0.0
                
            left_corner = landmarks[mouth_indices[0]]
            right_corner = landmarks[mouth_indices[1]]
            center_bottom = landmarks[mouth_indices[3]]
            corner_height = (left_corner[1] + right_corner[1]) / 2
            smile_intensity = max(0, (center_bottom[1] - corner_height) / 10.0)
            return min(max(smile_intensity, 0.0), 1.0)
        except Exception:
            return 0.0
            
    def calculate_frown_intensity(self, landmarks: List[Tuple[int, int]], mouth_indices: List[int]) -> float:
        """Calculate frown intensity"""
        try:
            if len(mouth_indices) < 4:
                return 0.0
                
            left_corner = landmarks[mouth_indices[0]]
            right_corner = landmarks[mouth_indices[1]]
            center_bottom = landmarks[mouth_indices[3]]
            corner_height = (left_corner[1] + right_corner[1]) / 2
            frown_intensity = max(0, (corner_height - center_bottom[1]) / 10.0)
            return min(max(frown_intensity, 0.0), 1.0)
        except Exception:
            return 0.0
            
    def calculate_jaw_tension(self, landmarks: List[Tuple[int, int]]) -> float:
        """Calculate jaw tension"""
        try:
            if len(landmarks) < 50:
                return 0.3
            mouth_open = self.calculate_mouth_aspect_ratio(landmarks, self.landmark_indices['mouth_outer'])
            jaw_tension = 1.0 - mouth_open
            return min(max(jaw_tension, 0.0), 1.0)
        except Exception:
            return 0.3
            
    def calculate_forehead_tension(self, landmarks: List[Tuple[int, int]]) -> float:
        """Calculate forehead tension"""
        try:
            eyebrow_height = self.calculate_eyebrow_height(
                landmarks, self.landmark_indices['left_eyebrow'], self.landmark_indices['right_eyebrow']
            )
            return min(max(eyebrow_height, 0.0), 1.0)
        except Exception:
            return 0.3
            
    def analyze_emotions(self, features: Dict) -> Dict:
        """Analyze emotional states from facial features - 10 emotions"""
        emotions = {}
        
        try:
            # Happy: Strong smile, relaxed eyes
            smile = features.get('smile_intensity', 0.0)
            emotions['happy'] = smile * 1.2
            
            # Sad: Frown, drooping features
            frown = features.get('frown_intensity', 0.0)
            eye_droop = 1.0 - features.get('left_eye_aspect_ratio', 0.3)
            emotions['sad'] = (frown * 0.7 + eye_droop * 0.3) * 1.1
            
            # Angry: Furrowed brow, tension, frown
            brow_tension = features.get('forehead_tension', 0.3)
            jaw_tension = features.get('jaw_tension', 0.3)
            emotions['angry'] = (brow_tension * 0.4 + frown * 0.4 + jaw_tension * 0.2) * 1.3
            
            # Fearful: Wide eyes, raised eyebrows
            eye_width = 1.0 - features.get('left_eye_aspect_ratio', 0.3)
            brow_height = features.get('eyebrow_height', 0.5)
            emotions['fearful'] = (eye_width * 0.5 + brow_height * 0.5) * 1.2
            
            # Surprised: Very high eyebrows, wide eyes, open mouth
            mouth_open = features.get('mouth_aspect_ratio', 0.3)
            emotions['surprised'] = (brow_height * 0.5 + mouth_open * 0.3 + eye_width * 0.2) * 1.1
            
            # Disgusted: Nose wrinkle, upper lip raise
            emotions['disgusted'] = (frown * 0.6 + brow_tension * 0.4) * 0.8
            
            # Trusting: Soft smile, relaxed features
            relaxation = 1.0 - (brow_tension + jaw_tension) / 2
            emotions['trusting'] = (smile * 0.5 + relaxation * 0.5) * 0.9
            
            # Anticipation/Excited: Smile + raised eyebrows
            emotions['anticipation'] = (smile * 0.5 + brow_height * 0.5) * 1.0
            
            # Calm/Relaxed: Low tension, neutral expression
            emotions['calm'] = relaxation * 1.0
            
            # Confused: Asymmetry, mixed signals
            asymmetry = features.get('facial_asymmetry', 0.1)
            emotions['confused'] = asymmetry * 3.0
            
            # Normalize to ensure values are between 0 and 1
            for key in emotions:
                emotions[key] = min(max(emotions[key], 0.0), 1.0)
            
            total = sum(emotions.values())
            if total > 0:
                emotions = {k: v / total for k, v in emotions.items()}
            else:
                emotions = self.get_neutral_emotions()
                
            return emotions
        except Exception as e:
            return self.get_neutral_emotions()
            
    def detect_mental_health_indicators(self, features: Dict) -> Dict:
        """Detect mental health indicators from facial features"""
        indicators = {}
        
        try:
            eye_closure = 1.0 - (features.get('left_eye_aspect_ratio', 0.3) + features.get('right_eye_aspect_ratio', 0.3)) / 2
            indicators['fatigue'] = eye_closure
            indicators['depression_risk'] = features.get('frown_intensity', 0.0) * 0.7 + eye_closure * 0.3
            indicators['anxiety'] = features.get('forehead_tension', 0.3) * 0.6 + features.get('jaw_tension', 0.3) * 0.4
            indicators['stress'] = features.get('facial_asymmetry', 0.1) * 0.4 + features.get('jaw_tension', 0.3) * 0.6
            
            expression_variation = abs(features.get('smile_intensity', 0.0) - features.get('frown_intensity', 0.0))
            indicators['emotional_numbness'] = 1.0 - expression_variation
            indicators['agitation'] = features.get('facial_asymmetry', 0.1) * 2.0
            
            for key in indicators:
                indicators[key] = min(max(indicators[key], 0.0), 1.0)
                
            return indicators
        except Exception:
            return self.get_neutral_indicators()
            
    def calculate_confidence(self, features: Dict) -> float:
        """Calculate confidence in the analysis"""
        if not features or 'error' in features:
            return 0.0
        feature_count = len([f for f in features.values() if isinstance(f, (int, float)) and not np.isnan(f)])
        max_features = 10
        confidence = feature_count / max_features
        return min(max(confidence, 0.1), 1.0)
        
    def get_neutral_emotions(self) -> Dict:
        """Return neutral emotion state"""
        return {
            'happy': 0.1, 'sad': 0.1, 'angry': 0.1, 'fearful': 0.1,
            'surprised': 0.1, 'disgusted': 0.05, 'trusting': 0.1,
            'anticipation': 0.05, 'calm': 0.25, 'confused': 0.05
        }
        
    def get_neutral_indicators(self) -> Dict:
        """Return neutral mental health indicators"""
        return {
            'fatigue': 0.2, 'depression_risk': 0.1, 'anxiety': 0.2,
            'stress': 0.2, 'emotional_numbness': 0.1, 'agitation': 0.1
        }
