# rag-tier: none
import unicodedata


_DIACRITIC_MAP = str.maketrans({
    "\u015f": "\u0219", "\u0163": "\u021b",
    "\u015e": "\u0218", "\u0162": "\u021a",
})


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).translate(_DIACRITIC_MAP)


def normalize_surface_form(text: str) -> str:
    return text.strip().lower()