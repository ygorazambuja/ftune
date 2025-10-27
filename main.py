import yt_dlp
import sys
import re
import os
import json
import librosa
import numpy as np
import scipy.stats
import scipy.linalg
from pathlib import Path
from datetime import datetime

def extract_video_id(url):
    """
    Extract the YouTube video ID from a URL.

    Args:
        url (str): YouTube URL

    Returns:
        str: The 11-character video ID

    Raises:
        ValueError: If video ID cannot be extracted
    """
    # YouTube URL patterns that capture the video ID
    youtube_patterns = [
        r'(?:https?://)?(?:www\.)?youtube\.com/watch\?v=([a-zA-Z0-9_-]{11})',
        r'(?:https?://)?(?:www\.)?youtu\.be/([a-zA-Z0-9_-]{11})',
        r'(?:https?://)?(?:www\.)?youtube\.com/embed/([a-zA-Z0-9_-]{11})',
        r'(?:https?://)?(?:www\.)?youtube\.com/v/([a-zA-Z0-9_-]{11})'
    ]

    # Try to match and extract video ID
    for pattern in youtube_patterns:
        match = re.match(pattern, url)
        if match:
            return match.group(1)

    raise ValueError(f"Could not extract video ID from URL: {url}")

def get_youtube_url():
    """
    Read the first argument from sys.argv and validate it as a YouTube URL.

    Returns:
        str: The validated YouTube URL

    Raises:
        SystemExit: If no argument provided or URL is invalid
    """
    if len(sys.argv) < 2:
        print("Error: No YouTube URL provided")
        print("Usage: python main.py <youtube_url>")
        sys.exit(1)

    url = sys.argv[1]

    # YouTube URL patterns
    youtube_patterns = [
        r'(?:https?://)?(?:www\.)?youtube\.com/watch\?v=([a-zA-Z0-9_-]{11})',
        r'(?:https?://)?(?:www\.)?youtu\.be/([a-zA-Z0-9_-]{11})',
        r'(?:https?://)?(?:www\.)?youtube\.com/embed/([a-zA-Z0-9_-]{11})',
        r'(?:https?://)?(?:www\.)?youtube\.com/v/([a-zA-Z0-9_-]{11})'
    ]

    # Check if URL matches any YouTube pattern
    for pattern in youtube_patterns:
        if re.match(pattern, url):
            return url

    print(f"Error: Invalid YouTube URL: {url}")
    print("Please provide a valid YouTube URL (e.g., https://www.youtube.com/watch?v=VIDEO_ID)")
    sys.exit(1)

def download_and_convert_to_audio(url, output_dir="upload"):
    """
    Download a YouTube video and convert it to audio format.
    Uses video ID for folder structure and caches audio to avoid re-downloading.

    Args:
        url (str): YouTube URL to download
        output_dir (str): Base directory to save the audio file

    Returns:
        tuple: (video_id, video_title, audio_path) - Video ID, title, and path to the audio file
    """
    # Extract video ID from URL
    try:
        video_id = extract_video_id(url)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Create video-specific directory: upload/{video_id}/
    video_dir = Path(output_dir) / video_id
    video_dir.mkdir(parents=True, exist_ok=True)

    # Audio file path
    audio_path = video_dir / "audio.mp3"

    # Check if we need to fetch video info
    # We need the title even if audio is cached
    try:
        with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
            info = ydl.extract_info(url, download=False)
            video_title = info.get('title', 'Unknown Title')
    except Exception as e:
        print(f"Warning: Could not fetch video title: {e}")
        video_title = "Unknown Title"

    # Check if audio already exists (cache hit)
    if audio_path.exists():
        print(f"Cache hit! Audio already exists for video ID: {video_id}")
        print(f"Video title: {video_title}")
        print(f"Using cached audio: {audio_path}")
        return video_id, video_title, str(audio_path)

    # Cache miss - need to download
    print(f"Cache miss. Downloading video ID: {video_id}")
    print(f"Video title: {video_title}")

    # Configure yt-dlp options
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': str(video_dir / 'audio.%(ext)s'),
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'extractaudio': True,
        'audioformat': 'mp3',
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            print(f"Downloading and converting: {url}")
            ydl.extract_info(url, download=True)

            print(f"Audio saved to: {audio_path}")
            return video_id, video_title, str(audio_path)

    except Exception as e:
        print(f"Error downloading video: {e}")
        sys.exit(1)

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

def analyze_music(audio_path, video_id, video_title):
    """
    Analyze the downloaded music using librosa and save results to JSON.
    Uses the Krumhansl-Schmuckler algorithm for accurate key detection.

    Args:
        audio_path (str): Path to the audio file to analyze
        video_id (str): YouTube video ID for organizing output
        video_title (str): YouTube video title

    Returns:
        dict: Analysis results
    """
    try:
        print(f"Analyzing music: {audio_path}")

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
            "video_id": video_id,
            "video_title": video_title,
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

        # Save to JSON file with timestamp in the video's directory
        json_filename = f"analysis_{timestamp}.json"
        json_path = os.path.join(os.path.dirname(audio_path), json_filename)
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(analysis_results, f, indent=2, ensure_ascii=False)
        
        print(f"Analysis results saved to: {json_path}")
        
        # Print summary
        print("\n--- Music Analysis Results ---")
        print(f"Estimated Key: {estimated_key} {mode}")
        print(f"Key Confidence: {correlation_score:.3f}")
        print(f"Tempo: {tempo_value:.1f} BPM")
        print(f"Duration: {duration:.1f} seconds")
        print(f"Tuning: {tuning:.2f} cents")
        print(f"Brightness: {brightness:.1f}")
        print(f"Roughness: {roughness:.3f}")
        print(f"Energy: {energy:.3f}")
        print("------------------------------")
        
        return analysis_results
        
    except Exception as e:
        print(f"Error analyzing music: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    # Get YouTube URL from command line
    youtube_url = get_youtube_url()

    # Download and convert to audio (or use cached version)
    video_id, video_title, audio_file = download_and_convert_to_audio(youtube_url)
    print(f"Audio file ready: {audio_file}")

    # Analyze the music and save results to JSON with timestamp
    analysis_results = analyze_music(audio_file, video_id, video_title)
    if analysis_results:
        print(f"Music analysis completed successfully!")
        print(f"Results saved in: upload/{video_id}/")
    else:
        print("Music analysis failed.")