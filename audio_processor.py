import librosa
import numpy as np
from pydub import AudioSegment
import os

class AudioProcessor:
    """Handles audio file processing and feature extraction"""
    
    def __init__(self):
        self.sample_rate = 22050  # Standard sample rate for librosa
        
    def load_audio(self, file_path):
        """Load audio file and return audio data and sample rate"""
        try:
            # Try loading with librosa first
            audio_data, sr = librosa.load(file_path, sr=self.sample_rate)
            return audio_data, sr
        except Exception as e:
            # If librosa fails, try with pydub and convert
            try:
                audio_segment = AudioSegment.from_file(file_path)
                # Convert to mono and export as wav
                audio_segment = audio_segment.set_channels(1)
                
                # Convert to numpy array
                samples = np.array(audio_segment.get_array_of_samples())
                
                # Normalize to [-1, 1] range
                if audio_segment.sample_width == 2:  # 16-bit
                    samples = samples / 32768.0
                elif audio_segment.sample_width == 4:  # 32-bit
                    samples = samples / 2147483648.0
                
                return samples, audio_segment.frame_rate
            except Exception as e2:
                raise Exception(f"Could not load audio file: {str(e2)}")
    
    def calculate_rms_energy(self, audio_data):
        """Calculate RMS (Root Mean Square) energy of the audio signal"""
        if len(audio_data) == 0:
            return 0.0
        
        # Calculate RMS energy
        rms = np.sqrt(np.mean(audio_data ** 2))
        return float(rms)
    
    def detect_silence_ratio(self, audio_data, sample_rate, silence_threshold=0.01, min_silence_duration=0.5):
        """Detect the ratio of silence in the audio file"""
        if len(audio_data) == 0:
            return 1.0
        
        # Calculate frame-wise RMS energy
        frame_length = int(0.025 * sample_rate)  # 25ms frames
        hop_length = int(0.010 * sample_rate)    # 10ms hop
        
        # Pad audio if it's too short
        if len(audio_data) < frame_length:
            audio_data = np.pad(audio_data, (0, frame_length - len(audio_data)))
        
        # Calculate RMS for each frame
        rms_frames = []
        for i in range(0, len(audio_data) - frame_length + 1, hop_length):
            frame = audio_data[i:i + frame_length]
            rms = np.sqrt(np.mean(frame ** 2))
            rms_frames.append(rms)
        
        rms_frames = np.array(rms_frames)
        
        # Identify silent frames
        silent_frames = rms_frames < silence_threshold
        
        # Calculate silence ratio
        silence_ratio = np.sum(silent_frames) / len(silent_frames) if len(silent_frames) > 0 else 1.0
        
        return float(silence_ratio)
    
    def extract_spectral_features(self, audio_data, sample_rate):
        """Extract spectral features from audio data"""
        try:
            # Calculate spectral centroid
            spectral_centroids = librosa.feature.spectral_centroid(y=audio_data, sr=sample_rate)[0]
            
            # Calculate spectral rolloff
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_data, sr=sample_rate)[0]
            
            # Calculate zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(audio_data)[0]
            
            # Calculate MFCCs
            mfccs = librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=13)
            
            return {
                'spectral_centroid_mean': float(np.mean(spectral_centroids)),
                'spectral_rolloff_mean': float(np.mean(spectral_rolloff)),
                'zcr_mean': float(np.mean(zcr)),
                'mfcc_mean': [float(np.mean(mfcc)) for mfcc in mfccs]
            }
        except Exception as e:
            # Return default values if feature extraction fails
            return {
                'spectral_centroid_mean': 0.0,
                'spectral_rolloff_mean': 0.0,
                'zcr_mean': 0.0,
                'mfcc_mean': [0.0] * 13
            }
    
    def is_valid_audio_duration(self, audio_data, sample_rate, min_duration=0.5, max_duration=300):
        """Check if audio duration is within valid range"""
        duration = len(audio_data) / sample_rate
        return min_duration <= duration <= max_duration
