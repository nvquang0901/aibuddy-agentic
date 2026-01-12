"""
Vietnamese Text Preprocessor for TTS
Handles LaTeX, acronyms, symbols, and special characters
"""
import re
from typing import Dict, List, Set
import structlog

try:
    from pylatexenc.latex2text import LatexNodes2Text
    PYLATEXENC_AVAILABLE = True
except ImportError:
    PYLATEXENC_AVAILABLE = False

logger = structlog.get_logger(__name__)


# Vietnamese letter pronunciation map
LETTER_MAP: Dict[str, str] = {
    'A': 'ây',
    'B': 'bi',
    'C': 'xi',
    'D': 'đi',
    'E': 'i',
    'F': 'ép',
    'G': 'di',
    'H': 'hát',
    'I': 'ai',
    'J': 'giây',
    'K': 'ca',
    'L': 'eo',
    'M': 'em',
    'N': 'en',
    'O': 'ô',
    'P': 'pi',
    'Q': 'qui',
    'R': 'a',
    'S': 'ét',
    'T': 'ti',
    'U': 'du',
    'V': 'vi',
    'W': 'đắp liu',
    'X': 'ích',
    'Y': 'wai',
    'Z': 'dét',
}

# Greek letter pronunciations
GREEK_LETTERS: Dict[str, str] = {
    'α': 'an-pha',
    'β': 'bê-ta',
    'γ': 'gam-ma',
    'δ': 'đen-ta',
    'ε': 'ep-xi-lon',
    'ζ': 'dê-ta',
    'η': 'ê-ta',
    'θ': 'tê-ta',
    'ι': 'i-ô-ta',
    'κ': 'cap-pa',
    'λ': 'lam-đa',
    'μ': 'muy',
    'ν': 'nuy',
    'ξ': 'xi',
    'ο': 'ô-mi-crôn',
    'π': 'pi',
    'ρ': 'rô',
    'σ': 'xích-ma',
    'ς': 'xích-ma',
    'τ': 'tao',
    'υ': 'úp-xi-lon',
    'φ': 'phi',
    'χ': 'khi',
    'ψ': 'psi',
    'ω': 'ô-mê-ga',
    # Uppercase
    'Α': 'an-pha hoa',
    'Β': 'bê-ta hoa',
    'Γ': 'gam-ma hoa',
    'Δ': 'đen-ta hoa',
    'Ε': 'ep-xi-lon hoa',
    'Ζ': 'dê-ta hoa',
    'Η': 'ê-ta hoa',
    'Θ': 'tê-ta hoa',
    'Ι': 'i-ô-ta hoa',
    'Κ': 'cap-pa hoa',
    'Λ': 'lam-đa hoa',
    'Μ': 'muy hoa',
    'Ν': 'nuy hoa',
    'Ξ': 'xi hoa',
    'Ο': 'ô-mi-crôn hoa',
    'Π': 'pi hoa',
    'Ρ': 'rô hoa',
    'Σ': 'xích-ma hoa',
    'Τ': 'tao hoa',
    'Υ': 'úp-xi-lon hoa',
    'Φ': 'phi hoa',
    'Χ': 'khi hoa',
    'Ψ': 'psi hoa',
    'Ω': 'ô-mê-ga hoa',
}

# Math symbols and operators
SYMBOL_REPLACEMENTS: Dict[str, str] = {
    # Operators
    '=': ' bằng ',
    '+': ' cộng ',
    '-': ' trừ ',
    '×': ' nhân ',
    '*': ' nhân ',
    '/': ' chia ',
    '÷': ' chia ',
    '≠': ' khác ',
    '≈': ' xấp xỉ ',
    '≡': ' đồng nhất ',

    # Comparisons
    '<': ' nhỏ hơn ',
    '>': ' lớn hơn ',
    '≤': ' nhỏ hơn hoặc bằng ',
    '≥': ' lớn hơn hoặc bằng ',
    '≪': ' nhỏ hơn rất nhiều ',
    '≫': ' lớn hơn rất nhiều ',

    # Set operations
    '∈': ' thuộc ',
    '∉': ' không thuộc ',
    '⊂': ' là tập con của ',
    '⊃': ' chứa ',
    '∪': ' hợp ',
    '∩': ' giao ',
    '∅': ' tập rỗng ',

    # Calculus
    '∫': ' tích phân ',
    '∑': ' tổng ',
    '∏': ' tích ',
    '∂': ' đạo hàm riêng ',
    '∇': ' na-bla ',
    '∞': ' vô cùng ',
    '√': ' căn ',

    # Special characters
    '%': ' phần trăm ',
    '@': ' a còng ',
    '&': ' và ',
    '#': ' thăng ',
    '°': ' độ ',
    '′': ' phút ',
    '″': ' giây ',

    # Arrows
    '→': ' mũi tên phải ',
    '←': ' mũi tên trái ',
    '↑': ' mũi tên lên ',
    '↓': ' mũi tên xuống ',
    '↔': ' hai chiều ',
    '⇒': ' suy ra ',
    '⇔': ' tương đương ',
}

# Exponents
EXPONENTS: Dict[str, str] = {
    '⁰': ' mũ không ',
    '¹': ' mũ một ',
    '²': ' mũ hai ',
    '³': ' mũ ba ',
    '⁴': ' mũ bốn ',
    '⁵': ' mũ năm ',
    '⁶': ' mũ sáu ',
    '⁷': ' mũ bảy ',
    '⁸': ' mũ tám ',
    '⁹': ' mũ chín ',
}

# Subscripts
SUBSCRIPTS: Dict[str, str] = {
    '₀': ' chỉ số không ',
    '₁': ' chỉ số một ',
    '₂': ' chỉ số hai ',
    '₃': ' chỉ số ba ',
    '₄': ' chỉ số bốn ',
    '₅': ' chỉ số năm ',
    '₆': ' chỉ số sáu ',
    '₇': ' chỉ số bảy ',
    '₈': ' chỉ số tám ',
    '₉': ' chỉ số chín ',
}

# Acronyms to keep as-is (not spell out)
ACRONYM_EXCEPTIONS: Set[str] = {
    'NASA', 'UNESCO', 'ASEAN', 'NATO', 'WHO', 'UN',
    'AI', 'ML', 'DL', 'NLP', 'CV', 'RL',
    'CPU', 'GPU', 'RAM', 'ROM', 'USB', 'HDMI',
    'HTML', 'CSS', 'SQL', 'API', 'URL', 'HTTP',
    'PDF', 'MP3', 'MP4', 'JPEG', 'PNG', 'GIF',
    'STEM', 'PhD', 'MBA',
}


class VietnamesePreprocessor:
    """
    Preprocesses Vietnamese text for TTS output.

    Handles:
    - LaTeX math expressions
    - Greek letters
    - Mathematical symbols
    - Acronyms
    - Special characters
    """

    def __init__(self):
        """Initialize preprocessor"""
        if PYLATEXENC_AVAILABLE:
            self._latex_converter = LatexNodes2Text()
        else:
            self._latex_converter = None
            logger.warning("pylatexenc_not_available", message="LaTeX conversion disabled")

    def convert_latex(self, text: str) -> str:
        """
        Convert LaTeX expressions to readable text

        Args:
            text: Text containing LaTeX expressions

        Returns:
            Text with LaTeX converted to readable form
        """
        if not self._latex_converter:
            # Basic LaTeX removal
            text = re.sub(r'\$\$(.*?)\$\$', r'\1', text, flags=re.DOTALL)
            text = re.sub(r'\$(.*?)\$', r'\1', text)
            return text

        try:
            # Find and convert LaTeX blocks
            # Display math: $$...$$
            def convert_display(match):
                latex = match.group(1)
                try:
                    return self._latex_converter.latex_to_text(latex)
                except Exception:
                    return latex

            text = re.sub(r'\$\$(.*?)\$\$', convert_display, text, flags=re.DOTALL)

            # Inline math: $...$
            def convert_inline(match):
                latex = match.group(1)
                try:
                    return self._latex_converter.latex_to_text(latex)
                except Exception:
                    return latex

            text = re.sub(r'\$(.*?)\$', convert_inline, text)

            # LaTeX commands: \frac{}{}, \sqrt{}, etc.
            text = re.sub(r'\\frac\{([^}]*)\}\{([^}]*)\}', r'\1 chia \2', text)
            text = re.sub(r'\\sqrt\{([^}]*)\}', r'căn bậc hai của \1', text)
            text = re.sub(r'\\sum', ' tổng ', text)
            text = re.sub(r'\\prod', ' tích ', text)
            text = re.sub(r'\\int', ' tích phân ', text)

            return text
        except Exception as e:
            logger.error("latex_conversion_failed", error=str(e))
            return text

    def expand_acronyms(self, text: str) -> str:
        """
        Expand acronyms to be spelled out letter by letter

        Args:
            text: Text containing acronyms

        Returns:
            Text with acronyms expanded
        """
        def expand_match(match):
            acronym = match.group(0)

            # Check exceptions
            if acronym.upper() in ACRONYM_EXCEPTIONS:
                return acronym

            # Spell out each letter
            letters = []
            for char in acronym:
                if char.upper() in LETTER_MAP:
                    letters.append(LETTER_MAP[char.upper()])
                else:
                    letters.append(char)

            return ' '.join(letters)

        # Match 2+ uppercase letters (but not at word boundary with lowercase)
        pattern = r'\b[A-Z]{2,}\b'
        return re.sub(pattern, expand_match, text)

    def replace_symbols(self, text: str) -> str:
        """
        Replace mathematical symbols with Vietnamese pronunciation

        Args:
            text: Text containing symbols

        Returns:
            Text with symbols replaced
        """
        # Replace Greek letters
        for symbol, replacement in GREEK_LETTERS.items():
            text = text.replace(symbol, f' {replacement} ')

        # Replace math symbols
        for symbol, replacement in SYMBOL_REPLACEMENTS.items():
            text = text.replace(symbol, replacement)

        # Replace exponents
        for exp, replacement in EXPONENTS.items():
            text = text.replace(exp, replacement)

        # Replace subscripts
        for sub, replacement in SUBSCRIPTS.items():
            text = text.replace(sub, replacement)

        return text

    def normalize_numbers(self, text: str) -> str:
        """
        Normalize number formatting

        Args:
            text: Text containing numbers

        Returns:
            Text with normalized numbers
        """
        # Handle decimal points
        text = re.sub(r'(\d)\.(\d)', r'\1 phẩy \2', text)

        # Handle fractions like 1/2
        text = re.sub(r'(\d+)/(\d+)', r'\1 phần \2', text)

        return text

    def clean_whitespace(self, text: str) -> str:
        """
        Clean up excessive whitespace

        Args:
            text: Text to clean

        Returns:
            Cleaned text
        """
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)

        # Trim
        text = text.strip()

        return text

    def preprocess(self, text: str) -> str:
        """
        Full preprocessing pipeline for TTS

        Args:
            text: Raw text to preprocess

        Returns:
            Preprocessed text ready for TTS
        """
        if not text:
            return text

        # Step 1: Convert LaTeX
        text = self.convert_latex(text)

        # Step 2: Replace symbols (before acronym expansion)
        text = self.replace_symbols(text)

        # Step 3: Normalize numbers
        text = self.normalize_numbers(text)

        # Step 4: Expand acronyms (after symbol replacement)
        text = self.expand_acronyms(text)

        # Step 5: Clean whitespace
        text = self.clean_whitespace(text)

        logger.debug("text_preprocessed", original_length=len(text))

        return text


# Global preprocessor instance
_preprocessor: VietnamesePreprocessor = None


def get_preprocessor() -> VietnamesePreprocessor:
    """Get or create global preprocessor instance"""
    global _preprocessor
    if _preprocessor is None:
        _preprocessor = VietnamesePreprocessor()
    return _preprocessor


def preprocess_text(text: str) -> str:
    """Convenience function for preprocessing text"""
    return get_preprocessor().preprocess(text)
