"""
Music Search Service
Fuzzy search for songs in the music database
"""
from typing import Optional, List, Dict, Any
import structlog

try:
    from rapidfuzz import fuzz
    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False

try:
    from unidecode import unidecode
except ImportError:
    def unidecode(text: str) -> str:
        return text

from .config import MusicConfig, get_config

logger = structlog.get_logger(__name__)


# Sample song database (in production, this would come from a database)
SAMPLE_SONGS = [
    {"name": "Em Gái Mưa", "normalized": "em gai mua", "url": "https://music.example.com/em-gai-mua.mp3"},
    {"name": "Lạc Trôi", "normalized": "lac troi", "url": "https://music.example.com/lac-troi.mp3"},
    {"name": "Chúng Ta Không Thuộc Về Nhau", "normalized": "chung ta khong thuoc ve nhau", "url": "https://music.example.com/chung-ta-khong-thuoc-ve-nhau.mp3"},
    {"name": "Nơi Này Có Anh", "normalized": "noi nay co anh", "url": "https://music.example.com/noi-nay-co-anh.mp3"},
    {"name": "Cô Gái M52", "normalized": "co gai m52", "url": "https://music.example.com/co-gai-m52.mp3"},
    {"name": "Hãy Trao Cho Anh", "normalized": "hay trao cho anh", "url": "https://music.example.com/hay-trao-cho-anh.mp3"},
    {"name": "Người Lạ Ơi", "normalized": "nguoi la oi", "url": "https://music.example.com/nguoi-la-oi.mp3"},
    {"name": "See Tình", "normalized": "see tinh", "url": "https://music.example.com/see-tinh.mp3"},
    {"name": "Waiting For You", "normalized": "waiting for you", "url": "https://music.example.com/waiting-for-you.mp3"},
    {"name": "Có Chắc Yêu Là Đây", "normalized": "co chac yeu la day", "url": "https://music.example.com/co-chac-yeu-la-day.mp3"},
]


class MusicService:
    """
    Music Search Service

    Performs fuzzy search for songs using rapidfuzz.
    Handles Vietnamese diacritics with unidecode normalization.
    """

    def __init__(self, config: Optional[MusicConfig] = None):
        """Initialize MusicService."""
        self.config = config or get_config()
        self._songs: List[Dict[str, Any]] = SAMPLE_SONGS

    def normalize_name(self, name: str) -> str:
        """
        Normalize song name for matching.

        Args:
            name: Song name

        Returns:
            Normalized lowercase name without diacritics
        """
        return unidecode(name.lower().strip())

    def get_all_songs(self) -> List[Dict[str, Any]]:
        """Get all songs from database."""
        return self._songs

    def add_songs(self, songs: List[Dict[str, Any]]) -> None:
        """
        Add songs to the database.

        Args:
            songs: List of song dicts with name, url
        """
        for song in songs:
            normalized = self.normalize_name(song.get("name", ""))
            self._songs.append({
                "name": song.get("name", ""),
                "normalized": normalized,
                "url": song.get("url", "")
            })

    async def find_music(
        self,
        song_name: str,
        threshold: float = 70
    ) -> Dict[str, Any]:
        """
        Search for a song by name using fuzzy matching.

        Args:
            song_name: Song name to search
            threshold: Minimum match score (0-100)

        Returns:
            Search result dict
        """
        if not RAPIDFUZZ_AVAILABLE:
            return {
                "success": False,
                "error": "rapidfuzz not available",
                "song_name": song_name
            }

        normalized_query = self.normalize_name(song_name)

        best_match = None
        best_score = 0

        for song in self._songs:
            # Calculate match score
            score = fuzz.ratio(normalized_query, song["normalized"])

            if score > best_score:
                best_score = score
                best_match = song

        if best_match and best_score >= threshold:
            logger.info(
                "music_found",
                query=song_name,
                matched=best_match["name"],
                score=best_score
            )

            return {
                "success": True,
                "song_name": song_name,
                "matched_name": best_match["name"],
                "match_score": best_score,
                "media_url": best_match["url"]
            }

        logger.info(
            "music_not_found",
            query=song_name,
            best_score=best_score,
            threshold=threshold
        )

        return {
            "success": False,
            "song_name": song_name,
            "matched_name": best_match["name"] if best_match else None,
            "match_score": best_score,
            "media_url": None,
            "error": f"No match found above threshold {threshold}"
        }

    def is_ready(self) -> bool:
        """Check if service is ready."""
        return RAPIDFUZZ_AVAILABLE


# Global service instance
_service: Optional[MusicService] = None


def get_music_service() -> MusicService:
    """Get or create global MusicService instance."""
    global _service
    if _service is None:
        _service = MusicService()
    return _service
