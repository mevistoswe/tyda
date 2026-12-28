"""Avkodning av uppladdade bilder. Webbdelen och läsaren använder samma funktion, så att båda ser samma pixlar."""
import io

from PIL import Image, ImageOps, UnidentifiedImageError

from .tasks import TaskError

MAX_BYTES = 60 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 250_000_000  # skydd mot "dekompressionsbomber"


def read_image(data: bytes, rotate: bool = True) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise TaskError(413, "filen är för stor (max 60 MB)")
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > Image.MAX_IMAGE_PIXELS:   # Pillow själv avvisar först vid det dubbla
            raise Image.DecompressionBombError
        img.load()
        if rotate:
            img = ImageOps.exif_transpose(img)   # mobilfoton: vrid bilden som kameran anger
    except Image.DecompressionBombError:
        raise TaskError(413, "bilden har för många pixlar")
    except (UnidentifiedImageError, OSError, ModuleNotFoundError):
        # ModuleNotFoundError: Ultralytics patchar Image.open och försöker ladda pi_heif för
        # okända format (installeras aldrig automatiskt, YOLO_AUTOINSTALL=false).
        raise TaskError(415, "kunde inte läsa bilden (stöds: JPEG, PNG, TIFF, WebP)")
    return img.convert("RGB")


def png(img: Image.Image) -> bytes:
    """Förlustfritt: läsaren ska få exakt de pixlar som webbdelen skar ut."""
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()
