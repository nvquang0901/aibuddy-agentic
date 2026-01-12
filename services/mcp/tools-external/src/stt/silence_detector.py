"""
Silence Detection for STT
Detects if audio contains speech or is just silence/noise
"""
import wave
import struct
import math
from typing import Tuple
import structlog

logger = structlog.get_logger(__name__)


def calculate_rms(frames: bytes, sample_width: int) -> float:
    """
    Calculate Root Mean Square (RMS) of audio frames

    Args:
        frames: Raw audio frame bytes
        sample_width: Sample width in bytes (1, 2, or 4)

    Returns:
        RMS value (0.0 to 1.0 normalized)
    """
    if not frames:
        return 0.0

    # Determine format based on sample width
    if sample_width == 1:
        # 8-bit unsigned
        fmt = 'B'
        max_val = 128.0
        offset = 128  # 8-bit is unsigned, center is 128
    elif sample_width == 2:
        # 16-bit signed
        fmt = 'h'
        max_val = 32768.0
        offset = 0
    elif sample_width == 4:
        # 32-bit signed
        fmt = 'i'
        max_val = 2147483648.0
        offset = 0
    else:
        logger.warning("unsupported_sample_width", width=sample_width)
        return 0.0

    # Calculate number of samples
    num_samples = len(frames) // sample_width
    if num_samples == 0:
        return 0.0

    # Unpack samples
    try:
        samples = struct.unpack(f'{num_samples}{fmt}', frames)
    except struct.error as e:
        logger.error("unpack_failed", error=str(e))
        return 0.0

    # Calculate RMS
    sum_squares = 0.0
    for sample in samples:
        # Apply offset for unsigned formats
        normalized = (sample - offset) / max_val
        sum_squares += normalized ** 2

    rms = math.sqrt(sum_squares / num_samples)

    return rms


def analyze_audio_energy(
    filepath: str
) -> Tuple[float, float, float]:
    """
    Analyze audio file and return energy statistics

    Args:
        filepath: Path to WAV file

    Returns:
        Tuple of (max_rms, avg_rms, duration_seconds)
    """
    try:
        with wave.open(filepath, 'rb') as wav_file:
            n_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            framerate = wav_file.getframerate()
            n_frames = wav_file.getnframes()

            duration = n_frames / float(framerate)

            # Read in chunks
            chunk_size = framerate // 10  # 100ms chunks
            max_rms = 0.0
            total_rms = 0.0
            chunk_count = 0

            while True:
                frames = wav_file.readframes(chunk_size)
                if not frames:
                    break

                rms = calculate_rms(frames, sample_width * n_channels)
                max_rms = max(max_rms, rms)
                total_rms += rms
                chunk_count += 1

            avg_rms = total_rms / chunk_count if chunk_count > 0 else 0.0

            return max_rms, avg_rms, duration

    except Exception as e:
        logger.error("audio_analysis_failed", error=str(e))
        return 0.0, 0.0, 0.0


def is_speech(
    filepath: str,
    silence_ratio: float = 0.01,
    min_duration: float = 0.5
) -> bool:
    """
    Detect if audio file contains speech.

    Matches the original aibuddy-ai logic:
    - Accepts >= 0.5s clips by default
    - Normalizes quiet audio automatically
    - Only rejects completely silent recordings

    Args:
        filepath: Path to WAV audio file
        silence_ratio: RMS threshold for silence (default: 0.01)
        min_duration: Minimum duration in seconds for valid speech (default: 0.5)

    Returns:
        True if speech detected, False if silence
    """
    try:
        with wave.open(filepath, 'rb') as wav_file:
            n_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            framerate = wav_file.getframerate()
            n_frames = wav_file.getnframes()

            duration = n_frames / float(framerate)

            # Read all frames
            frames = wav_file.readframes(n_frames)

            # Calculate RMS (normalized 0..1)
            rms = calculate_rms(frames, sample_width * n_channels)

            logger.debug(
                "processing_audio",
                duration_s=round(duration, 3),
                sample_width=sample_width
            )
            logger.debug(
                "normalized_rms_energy",
                rms=round(rms, 4)
            )

            # Hard reject if too short AND basically silent
            # This matches original: if duration < min_duration and rms < silence_ratio
            if duration < min_duration and rms < silence_ratio:
                logger.warning(
                    "audio_too_short_and_quiet",
                    duration_s=round(duration, 3),
                    rms=round(rms, 4)
                )
                return False

            # Reject only if it's completely silent
            # Original: return rms >= (silence_ratio * 0.1)
            is_speech_detected = rms >= (silence_ratio * 0.1)

            if not is_speech_detected:
                logger.info(
                    "silence_detected",
                    rms=rms,
                    threshold=silence_ratio * 0.1
                )

            return is_speech_detected

    except wave.Error as e:
        logger.error("wav_read_error", error=str(e))
        return False
    except Exception as e:
        logger.error("speech_detection_failed", error=str(e))
        return False


def get_speech_segments(
    filepath: str,
    silence_ratio: float = 0.005,
    chunk_duration_ms: int = 100
) -> list:
    """
    Get segments containing speech

    Args:
        filepath: Path to WAV file
        silence_ratio: RMS threshold for silence
        chunk_duration_ms: Chunk duration in milliseconds

    Returns:
        List of (start_ms, end_ms) tuples for speech segments
    """
    segments = []

    try:
        with wave.open(filepath, 'rb') as wav_file:
            n_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            framerate = wav_file.getframerate()

            chunk_frames = int(framerate * chunk_duration_ms / 1000)

            in_speech = False
            speech_start = 0
            position_ms = 0

            while True:
                frames = wav_file.readframes(chunk_frames)
                if not frames:
                    break

                rms = calculate_rms(frames, sample_width * n_channels)

                if rms > silence_ratio:
                    if not in_speech:
                        in_speech = True
                        speech_start = position_ms
                else:
                    if in_speech:
                        in_speech = False
                        segments.append((speech_start, position_ms))

                position_ms += chunk_duration_ms

            # Handle case where speech continues to end
            if in_speech:
                segments.append((speech_start, position_ms))

    except Exception as e:
        logger.error("segment_detection_failed", error=str(e))

    return segments
