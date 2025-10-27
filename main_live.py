import sounddevice as sd
import scipy.io.wavfile as wavfile
import sys
import os
import json
import librosa
import numpy as np
import scipy.stats
import scipy.linalg
import signal
from pathlib import Path
from datetime import datetime

def estimate_key_ks(chroma):
    """
    Estimate musical key using the Krumhansl-Schmuckler algorithm.

    This is a more accurate method than simple argmax on chroma features.
    It correlates the pitch class distribution with established key profiles.

    Args:
        chroma (np.ndarray): Chroma feature array (12 x time)

    Returns:
        tuple: (key_name, mode, key_index, correlation_score)
    """
    # Average chroma over time to get pitch class distribution
    chroma_mean = chroma.mean(axis=1)

    # Normalize input pitch class distribution using z-score
    chroma_normalized = scipy.stats.zscore(chroma_mean)

    # Krumhansl-Kessler key profiles from "Cognitive Foundations of Musical Pitch"
    major_profile = np.asarray([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_profile = np.asarray([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

    # Normalize key profiles using z-score
    major_normalized = scipy.stats.zscore(major_profile)
    minor_normalized = scipy.stats.zscore(minor_profile)

    # Generate circular rotations of key profiles (one for each possible key)
    major_profiles = scipy.linalg.circulant(major_normalized).T
    minor_profiles = scipy.linalg.circulant(minor_normalized).T

    # Calculate correlation scores for all major and minor keys
    major_scores = major_profiles.dot(chroma_normalized)
    minor_scores = minor_profiles.dot(chroma_normalized)

    # Find the best matching key
    major_max_idx = np.argmax(major_scores)
    minor_max_idx = np.argmax(minor_scores)
    major_max_score = major_scores[major_max_idx]
    minor_max_score = minor_scores[minor_max_idx]

    # Note names
    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

    # Determine if major or minor based on highest correlation
    if major_max_score > minor_max_score:
        key_name = note_names[major_max_idx]
        mode = "major"
        key_index = major_max_idx
        correlation = major_max_score
    else:
        key_name = note_names[minor_max_idx]
        mode = "minor"
        key_index = minor_max_idx
        correlation = minor_max_score

    return key_name, mode, key_index, correlation

def record_and_analyze_streaming(chunk_duration=2, sample_rate=44100, output_dir="live_recordings"):
    """
    Continuously record audio in chunks and analyze cumulative audio.

    Records audio in chunks (default 2 seconds), concatenates with previous chunks,
    and analyzes the cumulative audio after each chunk. Runs until interrupted.

    Args:
        chunk_duration (int): Duration of each recording chunk in seconds
        sample_rate (int): Sample rate for recording (default: 44100 Hz)
        output_dir (str): Directory to save recordings and analyses
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Generate session ID
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = output_path / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"CONTINUOUS LIVE AUDIO ANALYSIS")
    print(f"{'='*60}")
    print(f"Session ID: {session_id}")
    print(f"Chunk duration: {chunk_duration} seconds")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Output directory: {session_dir}")
    print(f"{'='*60}")
    print(f"Press Ctrl+C to stop recording\n")

    # Cumulative audio buffer
    cumulative_audio = np.array([], dtype='float32')
    chunk_count = 0

    # Setup signal handler for graceful shutdown
    def signal_handler(sig, frame):
        print(f"\n\n{'='*60}")
        print(f"Recording stopped by user")
        print(f"Total chunks recorded: {chunk_count}")
        print(f"Total duration: {chunk_count * chunk_duration} seconds")
        print(f"Session saved in: {session_dir}")
        print(f"{'='*60}\n")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    try:
        print("Recording started... (press Ctrl+C to stop)\n")

        while True:
            chunk_count += 1
            print(f"\n{'─'*60}")
            print(f"CHUNK {chunk_count} - Recording {chunk_duration} seconds...")
            print(f"{'─'*60}")

            # Record chunk
            chunk_data = sd.rec(
                int(chunk_duration * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype='float32'
            )
            sd.wait()

            # Flatten chunk data
            chunk_data_flat = chunk_data.flatten()

            # Concatenate with cumulative audio
            cumulative_audio = np.concatenate([cumulative_audio, chunk_data_flat])

            cumulative_duration = len(cumulative_audio) / sample_rate
            print(f"✓ Chunk recorded")
            print(f"✓ Cumulative duration: {cumulative_duration:.1f} seconds")

            # Save chunk audio
            chunk_filename = f"chunk_{chunk_count:04d}.wav"
            chunk_path = session_dir / chunk_filename
            chunk_data_int16 = np.int16(chunk_data * 32767)
            wavfile.write(str(chunk_path), sample_rate, chunk_data_int16)
            print(f"✓ Chunk saved: {chunk_filename}")

            # Save cumulative audio
            cumulative_filename = f"cumulative_{chunk_count:04d}.wav"
            cumulative_path = session_dir / cumulative_filename
            cumulative_audio_int16 = np.int16(cumulative_audio * 32767)
            wavfile.write(str(cumulative_path), sample_rate, cumulative_audio_int16)
            print(f"✓ Cumulative audio saved: {cumulative_filename}")

            # Analyze cumulative audio
            print(f"⚙ Analyzing cumulative audio...")
            analysis_results = analyze_music_array(
                cumulative_audio,
                sample_rate,
                session_id,
                chunk_count,
                cumulative_duration
            )

            if analysis_results:
                # Save analysis
                analysis_filename = f"analysis_{chunk_count:04d}.json"
                analysis_path = session_dir / analysis_filename
                with open(analysis_path, 'w', encoding='utf-8') as f:
                    json.dump(analysis_results, f, indent=2, ensure_ascii=False)

                print(f"✓ Analysis saved: {analysis_filename}")
                print(f"\n📊 Key: {analysis_results['estimated_key']} {analysis_results['mode']} "
                      f"(confidence: {analysis_results['key_correlation_score']:.3f})")
                print(f"   Tempo: {analysis_results['tempo_bpm']:.1f} BPM")
            else:
                print(f"✗ Analysis failed for chunk {chunk_count}")

    except Exception as e:
        print(f"\nError during recording: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def analyze_music_array(audio_array, sample_rate, session_id, chunk_number, duration):
    """
    Analyze audio from a numpy array using librosa.
    Uses the Krumhansl-Schmuckler algorithm for accurate key detection.

    Args:
        audio_array (np.ndarray): Audio data as numpy array
        sample_rate (int): Sample rate of the audio
        session_id (str): Session timestamp ID
        chunk_number (int): Current chunk number
        duration (float): Duration in seconds

    Returns:
        dict: Analysis results
    """
    try:
        # Audio is already loaded as numpy array
        y = audio_array.astype(np.float32)

        # Separate harmonic and percussive components
        y_harmonic, y_percussive = librosa.effects.hpss(y)

        # Use CQT chroma
        chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sample_rate)

        # Estimate tuning
        tuning = librosa.pitch_tuning(y_harmonic)

        # Tonnetz features
        tonnetz = librosa.feature.tonnetz(y=y_harmonic, sr=sample_rate)

        # Key detection using Krumhansl-Schmuckler
        estimated_key, mode, key_index, correlation_score = estimate_key_ks(chroma)

        # Note names
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

        # Average chroma
        chroma_mean = chroma.mean(axis=1)

        # Calculate tempo
        tempo, _ = librosa.beat.beat_track(y=y, sr=sample_rate)
        tempo_value = float(tempo) if np.isscalar(tempo) else float(tempo[0])

        # Spectral centroid
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sample_rate)
        brightness = float(np.mean(spectral_centroids))

        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(y)
        roughness = float(np.mean(zcr))

        # RMS energy
        rms = librosa.feature.rms(y=y)
        energy = float(np.mean(rms))

        # Tonnetz mean
        tonnetz_mean = tonnetz.mean(axis=1)

        # Analysis timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create results
        analysis_results = {
            "session_id": session_id,
            "chunk_number": chunk_number,
            "recording_type": "live_streaming",
            "analysis_timestamp": timestamp,
            "sample_rate": int(sample_rate),
            "duration_seconds": float(duration),
            "estimated_key": estimated_key,
            "mode": mode,
            "key_correlation_score": float(correlation_score),
            "tuning_cents": float(tuning),
            "tempo_bpm": tempo_value,
            "brightness": brightness,
            "roughness": roughness,
            "energy": energy,
            "chroma_values": chroma_mean.tolist(),
            "tonnetz_values": tonnetz_mean.tolist(),
            "note_names": note_names,
            "key_index": int(key_index)
        }

        return analysis_results

    except Exception as e:
        print(f"Error analyzing music: {e}")
        import traceback
        traceback.print_exc()
        return None

def analyze_music(audio_path, recording_id):
    """
    Analyze the recorded music using librosa and save results to JSON.
    Uses the Krumhansl-Schmuckler algorithm for accurate key detection.

    Args:
        audio_path (str): Path to the audio file to analyze
        recording_id (str): Timestamp ID for organizing output

    Returns:
        dict: Analysis results
    """
    try:
        print(f"\nAnalyzing music: {audio_path}")

        # Load the audio file
        y, sr = librosa.load(audio_path)
        print(f"Audio loaded successfully. Sample rate: {sr} Hz")

        # Separate harmonic and percussive components for cleaner analysis
        # This helps reduce noise from drums/percussion in key detection
        y_harmonic, y_percussive = librosa.effects.hpss(y)

        # Use Constant-Q Transform (CQT) chroma instead of STFT
        # CQT is better for music analysis as it has logarithmically-spaced frequency bins
        chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr)

        # Estimate tuning using the correct API
        tuning = librosa.pitch_tuning(y_harmonic)

        # Use Tonnetz for more sophisticated tonal analysis
        tonnetz = librosa.feature.tonnetz(y=y_harmonic, sr=sr)

        # Use the Krumhansl-Schmuckler algorithm for accurate key detection
        estimated_key, mode, key_index, correlation_score = estimate_key_ks(chroma)

        # Note names for reference
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

        # Get average chroma for additional analysis
        chroma_mean = chroma.mean(axis=1)

        # Calculate tempo
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        tempo_value = float(tempo) if np.isscalar(tempo) else float(tempo[0])

        # Calculate spectral centroid (brightness)
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)
        brightness = float(np.mean(spectral_centroids))

        # Calculate zero crossing rate (roughness)
        zcr = librosa.feature.zero_crossing_rate(y)
        roughness = float(np.mean(zcr))

        # Calculate RMS energy
        rms = librosa.feature.rms(y=y)
        energy = float(np.mean(rms))

        # Duration
        duration = len(y) / sr

        # Get tonnetz features for more detailed analysis
        tonnetz_mean = tonnetz.mean(axis=1)

        # Generate timestamp for this analysis
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create analysis results
        analysis_results = {
            "recording_id": recording_id,
            "recording_type": "live_microphone",
            "analysis_timestamp": timestamp,
            "file_path": audio_path,
            "sample_rate": int(sr),
            "duration_seconds": float(duration),
            "estimated_key": estimated_key,
            "mode": mode,
            "key_correlation_score": float(correlation_score),
            "tuning_cents": float(tuning),
            "tempo_bpm": tempo_value,
            "brightness": brightness,
            "roughness": roughness,
            "energy": energy,
            "chroma_values": chroma_mean.tolist(),
            "tonnetz_values": tonnetz_mean.tolist(),
            "note_names": note_names,
            "key_index": int(key_index)
        }

        # Save to JSON file in the recording's directory
        json_filename = f"analysis_{timestamp}.json"
        json_path = os.path.join(os.path.dirname(audio_path), json_filename)

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(analysis_results, f, indent=2, ensure_ascii=False)

        print(f"Analysis results saved to: {json_path}")

        # Print summary
        print("\n" + "="*50)
        print("--- Music Analysis Results ---")
        print(f"Estimated Key: {estimated_key} {mode}")
        print(f"Key Confidence: {correlation_score:.3f}")
        print(f"Tempo: {tempo_value:.1f} BPM")
        print(f"Duration: {duration:.1f} seconds")
        print(f"Tuning: {tuning:.2f} cents")
        print(f"Brightness: {brightness:.1f}")
        print(f"Roughness: {roughness:.3f}")
        print(f"Energy: {energy:.3f}")
        print("="*50)

        return analysis_results

    except Exception as e:
        print(f"Error analyzing music: {e}")
        import traceback
        traceback.print_exc()
        return None

def get_chunk_duration():
    """
    Get chunk duration from command line arguments or use default.

    Returns:
        int: Chunk duration in seconds
    """
    default_duration = 2

    if len(sys.argv) < 2:
        return default_duration

    try:
        duration = int(sys.argv[1])
        if duration <= 0:
            print(f"Error: Chunk duration must be positive. Using default: {default_duration} seconds")
            return default_duration
        return duration
    except ValueError:
        print(f"Error: Invalid duration '{sys.argv[1]}'. Using default: {default_duration} seconds")
        return default_duration

if __name__ == "__main__":
    # Get chunk duration from command line or use default (2 seconds)
    chunk_duration = get_chunk_duration()

    # Start continuous recording and analysis
    record_and_analyze_streaming(chunk_duration=chunk_duration)
