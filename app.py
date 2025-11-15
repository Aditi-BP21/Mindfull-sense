import streamlit as st
import cv2
import numpy as np
import time
from datetime import datetime, timedelta
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import deque
import io
from st_audiorec import st_audiorec

# Import your analyzers
from analyzers.facial_analyzer import FacialAnalyzer
from analyzers.voice_analyzer import VoiceAnalyzer
from analyzers.text_analyzer import TextAnalyzer
from fusion.multimodal_fusion import MultimodalFusion
from utils.mental_health_classifier import MentalHealthClassifier

st.set_page_config(
    page_title="NeuroCare AI - Mental Health Monitor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

class NeuroCareApp:
    def __init__(self):
        self.initialize_session_state()
        self.initialize_components()
        
    def initialize_components(self):
        """Initialize all system components only once"""
        # Use session state to prevent reinitialization
        if 'components_initialized' not in st.session_state:
            st.session_state.components_initialized = True
            st.session_state.facial_analyzer = FacialAnalyzer()
            st.session_state.voice_analyzer = VoiceAnalyzer()
            st.session_state.text_analyzer = TextAnalyzer()
            st.session_state.fusion_module = MultimodalFusion()
            st.session_state.mental_health_classifier = MentalHealthClassifier()
        
        # Set component references
        self.facial_analyzer = st.session_state.facial_analyzer
        self.voice_analyzer = st.session_state.voice_analyzer
        self.text_analyzer = st.session_state.text_analyzer
        self.fusion_module = st.session_state.fusion_module
        self.mental_health_classifier = st.session_state.mental_health_classifier
        
        self.last_process_time = 0
        self.last_text = ""
        
    def initialize_session_state(self):
        """Initialize Streamlit session state"""
        if 'monitoring_active' not in st.session_state:
            st.session_state.monitoring_active = False
        if 'selected_modalities' not in st.session_state:
            st.session_state.selected_modalities = ['text']
        if 'session_data' not in st.session_state:
            st.session_state.session_data = deque(maxlen=100)
        if 'risk_history' not in st.session_state:
            st.session_state.risk_history = deque(maxlen=50)
        if 'current_states' not in st.session_state:
            st.session_state.current_states = {}
        if 'alerts' not in st.session_state:
            st.session_state.alerts = deque(maxlen=20)
        if 'performance_mode' not in st.session_state:
            st.session_state.performance_mode = True
        if 'processing_throttle' not in st.session_state:
            st.session_state.processing_throttle = 0
            
    def render_header(self):
        """Render the main application header"""
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 2rem; border-radius: 15px; color: white; margin-bottom: 2rem;">
            <h1 style="margin: 0; text-align: center;">🧠 NeuroCare AI</h1>
            <p style="margin: 0.5rem 0 0 0; text-align: center; opacity: 0.9;">
                Real-Time Multimodal Mental Health Monitoring System
            </p>
            <p style="margin: 0.5rem 0 0 0; text-align: center; opacity: 0.7; font-size: 0.9rem;">
                10 Emotions | 10 Advanced Mental Health States
            </p>
        </div>
        """, unsafe_allow_html=True)
        
    def render_sidebar(self):
        """Render the sidebar with controls"""
        with st.sidebar:
            st.header("🎛️ Control Panel")
            
            st.subheader("📡 Input Modalities")
            modalities = st.multiselect(
                "Select analysis modes:",
                ["face", "voice", "text"],
                default=st.session_state.selected_modalities,
                help="Choose which input modalities to analyze"
            )
            st.session_state.selected_modalities = modalities
            
            if 'voice' in modalities:
                st.info("🎤 Voice: Real-time recording or upload audio")
            
            st.subheader("⚡ Performance")
            processing_delay = st.slider(
                "Processing delay (seconds)", 
                min_value=1.0, 
                max_value=5.0, 
                value=2.0, 
                step=0.5,
                help="Higher values reduce CPU usage"
            )
            st.session_state.processing_throttle = processing_delay
            
            st.subheader("⚠️ Risk Thresholds")
            st.slider("High risk threshold", 0.5, 1.0, 0.8, 0.05, key="high_risk_threshold")
            st.slider("Medium risk threshold", 0.2, 0.8, 0.5, 0.05, key="medium_risk_threshold")
            
            st.subheader("📊 Session Controls")
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("🟢 Start", disabled=st.session_state.monitoring_active, use_container_width=True):
                    st.session_state.monitoring_active = True
                    st.rerun()
                    
            with col2:
                if st.button("🔴 Stop", disabled=not st.session_state.monitoring_active, use_container_width=True):
                    st.session_state.monitoring_active = False
                    st.rerun()
                
            if st.button("🗑️ Clear Data", use_container_width=True):
                st.session_state.session_data.clear()
                st.session_state.risk_history.clear()
                st.session_state.alerts.clear()
                st.rerun()
                
            st.markdown("---")
            st.markdown("### 🎭 10 Emotions")
            st.markdown("""
            1. Happy
            2. Sad
            3. Angry
            4. Fearful
            5. Surprised
            6. Disgusted
            7. Trusting
            8. Anticipation / Excited
            9. Calm / Relaxed
            10. Confused
            """)
            
            st.markdown("### 🧠 10 Mental Health States")
            st.markdown("""
            1. Manic State
            2. Depressive State
            3. Anxiety State
            4. Panic State
            5. Psychotic State
            6. PTSD / Trauma State
            7. OCD Related State
            8. Dissociative State
            9. Addiction / Dependence State
            10. Personality Disorder Related State
            """)
                
    def should_process_frame(self) -> bool:
        """Throttle processing to reduce CPU usage"""
        current_time = time.time()
        delay = st.session_state.get('processing_throttle', 2.0)
        if current_time - self.last_process_time > delay:
            self.last_process_time = current_time
            return True
        return False
        
    def process_multimodal_input(self):
        """Process input from all selected modalities with optimization"""
        if not self.should_process_frame():
            return {}
            
        modal_results = {}
        
        try:
            if 'face' in st.session_state.selected_modalities:
                camera_input = st.camera_input("📷 Camera Feed", key="camera")
                if camera_input:
                    image_bytes = camera_input.read()
                    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
                    if image is not None:
                        # Use smaller image for faster processing
                        small_image = cv2.resize(image, (224, 224))  # Reduced size
                        facial_results = self.facial_analyzer.analyze_frame(small_image)
                        modal_results['face'] = facial_results
                        
            if 'voice' in st.session_state.selected_modalities:
                st.markdown("#### 🎤 Voice Input")
                voice_tab1, voice_tab2 = st.tabs(["🔴 Record Audio", "📁 Upload Audio"])
                
                with voice_tab1:
                    audio_data = st_audiorec()
                    if audio_data is not None:
                        voice_results = self.voice_analyzer.analyze_audio(audio_data)
                        modal_results['voice'] = voice_results
                        st.success("✅ Audio analyzed successfully!")
                
                with voice_tab2:
                    audio_file = st.file_uploader("Upload Audio File (WAV)", type=['wav'], key="audio_upload")
                    if audio_file:
                        audio_bytes = audio_file.read()
                        voice_results = self.voice_analyzer.analyze_audio(audio_bytes)
                        modal_results['voice'] = voice_results
                        st.success("✅ Audio file analyzed successfully!")
                        
            if 'text' in st.session_state.selected_modalities:
                text_input = st.text_area(
                    "💭 Text Input", 
                    placeholder="Share your thoughts, feelings, or concerns...",
                    height=100,
                    key="text_input"
                )
                if text_input.strip() and text_input != self.last_text:
                    text_results = self.text_analyzer.analyze_text(text_input)
                    modal_results['text'] = text_results
                    self.last_text = text_input
                    
        except Exception as e:
            st.error(f"Processing error: {str(e)}")
                
        return modal_results
        
    def run_analysis_pipeline(self, modal_results):
        """Run the complete analysis pipeline"""
        if not modal_results:
            return {}
            
        # Store latest modal results for emotion display
        st.session_state.last_modal_results = modal_results
            
        fused_features = self.fusion_module.fuse_modalities(modal_results)
        mental_states = self.mental_health_classifier.classify_states(fused_features)
        risk_scores = self.mental_health_classifier.assess_risk(mental_states)
        
        timestamp = datetime.now()
        session_entry = {
            'timestamp': timestamp,
            'mental_states': mental_states,
            'risk_scores': risk_scores,
            'modalities': list(modal_results.keys())
        }
        
        st.session_state.session_data.append(session_entry)
        st.session_state.risk_history.append({
            'timestamp': timestamp,
            'overall_risk': risk_scores.get('overall_risk', 0.0)
        })
        st.session_state.current_states = mental_states
        
        self.check_risk_alerts(risk_scores, mental_states)
        
        return {
            'mental_states': mental_states,
            'risk_scores': risk_scores,
            'timestamp': timestamp
        }
        
    def check_risk_alerts(self, risk_scores, mental_states):
        """Check for high-risk states"""
        overall_risk = risk_scores.get('overall_risk', 0.0)
        high_threshold = st.session_state.get('high_risk_threshold', 0.8)
        medium_threshold = st.session_state.get('medium_risk_threshold', 0.5)
        
        if overall_risk > high_threshold:
            alert = {
                'timestamp': datetime.now(),
                'level': 'HIGH',
                'overall_risk': overall_risk,
                'message': f"High risk detected: {overall_risk:.1%}"
            }
            st.session_state.alerts.append(alert)
        elif overall_risk > medium_threshold:
            alert = {
                'timestamp': datetime.now(),
                'level': 'MEDIUM',
                'overall_risk': overall_risk,
                'message': f"Medium risk detected: {overall_risk:.1%}"
            }
            st.session_state.alerts.append(alert)
            
    def render_main_dashboard(self):
        """Render the main monitoring dashboard"""
        if not st.session_state.monitoring_active:
            st.info("👆 Click 'Start' to begin analysis")
            if st.session_state.session_data:
                st.subheader("📊 Previous Session Data")
                self.display_session_analytics()
            return
            
        modal_results = self.process_multimodal_input()
        
        if modal_results:
            analysis_results = self.run_analysis_pipeline(modal_results)
            self.display_real_time_results(analysis_results)
        else:
            st.info("💡 Provide input through selected modalities")
        
        self.display_session_analytics()
            
    def display_real_time_results(self, results):
        """Display real-time analysis results"""
        if not results:
            return
            
        mental_states = results['mental_states']
        risk_scores = results['risk_scores']
        
        # Top section: Risk and Quick Stats
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col1:
            overall_risk = risk_scores.get('overall_risk', 0.0)
            risk_color = "🔴" if overall_risk > 0.8 else "🟡" if overall_risk > 0.5 else "🟢"
            st.metric("Overall Risk", f"{overall_risk:.1%}")
            st.write(f"**Status: {risk_color}**")
            
            st.subheader("📈 Quick Stats")
            if mental_states:
                top_state = max(mental_states.items(), key=lambda x: x[1])
                st.write(f"**Dominant State:** {top_state[0].replace('_', ' ').title()}")
                st.write(f"**Confidence:** {top_state[1]:.1%}")
            
        with col2:
            st.subheader("🧠 Mental Health States")
            if mental_states:
                states_df = pd.DataFrame(
                    [(state.replace('_', ' ').title(), score) for state, score in mental_states.items()],
                    columns=['State', 'Score']
                )
                states_df = states_df.sort_values('Score', ascending=False)
                
                fig = px.bar(
                    states_df, x='Score', y='State', orientation='h',
                    color='Score',
                    color_continuous_scale='RdYlGn_r',
                    title="10 Advanced Mental Health States"
                )
                fig.update_layout(height=450, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            
        with col3:
            st.subheader("🚨 Alerts")
            if st.session_state.alerts:
                for alert in list(st.session_state.alerts)[-3:]:
                    alert_color = "🔴" if alert['level'] == 'HIGH' else "🟡"
                    st.warning(f"{alert_color} {alert['message']}")
            else:
                st.success("✅ No active alerts")
                
            st.subheader("📡 Active Inputs")
            for modality in st.session_state.selected_modalities:
                st.write(f"🟢 {modality.title()}")
        
        # Emotions Display Section
        st.markdown("---")
        st.subheader("🎭 Detected Emotions (10 Categories)")
        self.display_emotions()
    
    def display_emotions(self):
        """Display detected emotions from all modalities"""
        if 'last_modal_results' not in st.session_state:
            st.info("Waiting for emotion data...")
            return
        
        modal_results = st.session_state.get('last_modal_results', {})
        
        # Collect emotions from all modalities
        all_emotions = {}
        emotion_sources = []
        
        for modality, results in modal_results.items():
            emotions = results.get('emotions', {})
            if emotions:
                emotion_sources.append(modality.title())
                for emotion, score in emotions.items():
                    if emotion not in all_emotions:
                        all_emotions[emotion] = []
                    all_emotions[emotion].append(score)
        
        if not all_emotions:
            st.info("No emotion data available yet")
            return
        
        # Average emotions across modalities
        avg_emotions = {emotion: np.mean(scores) for emotion, scores in all_emotions.items()}
        
        # Create emotion display
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Sources:** {', '.join(emotion_sources)}")
            emotions_df = pd.DataFrame(
                [(emotion.title(), score) for emotion, score in sorted(avg_emotions.items(), key=lambda x: x[1], reverse=True)],
                columns=['Emotion', 'Intensity']
            )
            
            fig = px.bar(
                emotions_df, x='Intensity', y='Emotion', orientation='h',
                color='Intensity',
                color_continuous_scale='Viridis'
            )
            fig.update_layout(height=400, showlegend=False, title="Emotion Intensities")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Radar chart for emotions
            emotions_list = list(avg_emotions.keys())
            values = [avg_emotions[e] for e in emotions_list]
            
            fig = go.Figure(data=go.Scatterpolar(
                r=values,
                theta=[e.title() for e in emotions_list],
                fill='toself',
                name='Emotions'
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                title="Emotion Profile Radar",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
                
    def display_session_analytics(self):
        """Display session analytics and trends"""
        if not st.session_state.session_data:
            st.info("No session data. Start monitoring to collect data.")
            return
            
        st.header("📊 Session Analytics")
        
        tab1, tab2, tab3 = st.tabs(["Risk Timeline", "State Overview", "Insights"])
        
        with tab1:
            self.render_risk_timeline()
            
        with tab2:
            self.render_state_overview()
            
        with tab3:
            self.render_insights()
            
    def render_risk_timeline(self):
        """Render risk timeline chart"""
        if len(st.session_state.risk_history) < 2:
            st.info("Collecting more data for timeline...")
            return
            
        risk_data = list(st.session_state.risk_history)
        risk_df = pd.DataFrame(risk_data)
        
        if not risk_df.empty and 'timestamp' in risk_df.columns:
            risk_df['timestamp'] = pd.to_datetime(risk_df['timestamp'])
            
            fig = px.line(
                risk_df, x='timestamp', y='overall_risk',
                title="Risk Level Over Time",
                labels={'overall_risk': 'Risk Score', 'timestamp': 'Time'}
            )
            fig.add_hline(y=0.8, line_dash="dash", line_color="red", annotation_text="High Risk")
            fig.add_hline(y=0.5, line_dash="dash", line_color="orange", annotation_text="Medium Risk")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
    def render_state_overview(self):
        """Render state overview"""
        if not st.session_state.session_data:
            return
            
        recent_data = list(st.session_state.session_data)[-10:]
        
        if recent_data:
            all_states = {}
            for data in recent_data:
                for state, score in data['mental_states'].items():
                    if state not in all_states:
                        all_states[state] = []
                    all_states[state].append(score)
            
            avg_states = {state: np.mean(scores) for state, scores in all_states.items()}
            sorted_states = sorted(avg_states.items(), key=lambda x: x[1], reverse=True)[:10]
            
            states_df = pd.DataFrame(
                [(state.replace('_', ' ').title(), score) for state, score in sorted_states],
                columns=['State', 'Average Score']
            )
            
            fig = px.bar(
                states_df, x='Average Score', y='State', orientation='h',
                title="Top Mental Health States (Average)",
                color='Average Score',
                color_continuous_scale='Reds'
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
    def render_insights(self):
        """Render AI-generated insights"""
        st.subheader("💡 AI-Generated Insights")
        
        if not st.session_state.session_data:
            st.info("Start monitoring to generate insights")
            return
            
        recent_data = list(st.session_state.session_data)[-10:]
        recent_risks = [entry['risk_scores'].get('overall_risk', 0.0) for entry in recent_data]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📈 Trend Analysis")
            if len(recent_risks) >= 5:
                early_avg = np.mean(recent_risks[:len(recent_risks)//2])
                late_avg = np.mean(recent_risks[len(recent_risks)//2:])
                
                if late_avg > early_avg + 0.1:
                    st.error("⚠️ Risk levels are increasing")
                elif early_avg > late_avg + 0.1:
                    st.success("✅ Risk levels are decreasing")
                else:
                    st.info("➡️ Risk levels are stable")
            else:
                st.info("Collecting more data for trend analysis...")
                
        with col2:
            st.markdown("### 🎯 Recommendations")
            current_risk = recent_risks[-1] if recent_risks else 0.0
            
            if current_risk > 0.8:
                st.error("🚨 Immediate professional intervention recommended")
            elif current_risk > 0.6:
                st.warning("⚠️ Consider speaking with a mental health professional")
            elif current_risk > 0.4:
                st.info("💙 Close monitoring recommended")
            else:
                st.success("✅ Continue regular self-care practices")
                
    def run(self):
        """Run the application"""
        self.render_header()
        self.render_sidebar()
        self.render_main_dashboard()

if __name__ == "__main__":
    app = NeuroCareApp()
    app.run()