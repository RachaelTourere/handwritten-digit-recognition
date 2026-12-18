import io
import warnings
import numpy as np

from PIL import Image, ImageOps, UnidentifiedImageError


MAX_IMAGE_PIXELS = 4_000_000
MAX_FILE_SIZE = 5 * 1024 * 1024


def preprocess_image(image_bytes):

    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    if len(image_bytes) > MAX_FILE_SIZE:
        raise ValueError("The image exceeds the 5 MB limit.")

    # Open and validate the image.
    try:
        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(
                io.BytesIO(image_bytes)
            ) as source:

                if source.format not in (
                    "PNG", "JPEG", "WEBP", "BMP"
                ):
                    raise ValueError(
                        "Unsupported image format."
                    )

                if (
                    source.width * source.height
                    > MAX_IMAGE_PIXELS
                ):
                    raise ValueError(
                        "Image dimensions are too large."
                    )

                source = ImageOps.exif_transpose(source)

                # Composite transparent images onto white.
                rgba_image = source.convert("RGBA")

                background = Image.new(
                    "RGBA",
                    rgba_image.size,
                    "white"
                )

                background.alpha_composite(rgba_image)

                image = background.convert("L")

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning
    ):
        raise ValueError(
            "The uploaded file is not a valid supported image."
        ) from None

    pixels = np.asarray(
        image,
        dtype=np.float32
    )

    # Estimate background brightness from the image border.
    border = np.concatenate([
        pixels[0, :],
        pixels[-1, :],
        pixels[:, 0],
        pixels[:, -1]
    ])

    # Convert dark digits on light backgrounds to MNIST polarity.
    if np.median(border) > 127.5:
        image = ImageOps.invert(image)

    pixels = np.asarray(
        image,
        dtype=np.float32
    )

    # Identify the visible handwritten digit.
    foreground = pixels > 40

    if not np.any(foreground):
        raise ValueError(
            "No handwritten digit was detected."
        )

    rows, columns = np.where(foreground)

    left = int(columns.min())
    right = int(columns.max()) + 1
    top = int(rows.min())
    bottom = int(rows.max()) + 1

    # Remove unnecessary surrounding space.
    image = image.crop(
        (left, top, right, bottom)
    )

    # Resize while preserving the original aspect ratio.
    image.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Upscale small images when necessary.
    width, height = image.size

    scale = 20 / max(width, height)

    new_width = max(
        1,
        round(width * scale)
    )

    new_height = max(
        1,
        round(height * scale)
    )

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Place the digit on a 28x28 black canvas.
    canvas = Image.new(
        "L",
        (28, 28),
        color=0
    )

    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2

    canvas.paste(
        image,
        (x_offset, y_offset)
    )

    # Normalize pixel values.
    processed_image = np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0

    return processed_image