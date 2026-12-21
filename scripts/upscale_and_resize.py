from pathlib import Path
from PIL import Image, ImageFilter, ImageOps

def resize_to_16_9(
    input_path: str | Path,
    output_path: str | Path | None = None,
    target_size: tuple[int, int] = (1920, 1080),
    sharpen: bool = True,
) -> Path:
    """
    Upscale and center-crop (never stretch) an image to exact 16:9 dimensions.
    Ideal for stickman/flat-vector frames generated at 512x288 or 512x512.
    """
    in_path = Path(input_path)
    out_path = Path(output_path) if output_path else in_path

    with Image.open(in_path) as img:
        img = img.convert("RGB")
        upscaled = ImageOps.fit(
            img,
            target_size,
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
        if sharpen:
            upscaled = upscaled.filter(
                ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=3)
            )
        upscaled.save(out_path, quality=92, optimize=True)

    return out_path


def batch_upscale_folder(folder: str | Path, target_size: tuple[int, int] = (1920, 1080)) -> None:
    folder_path = Path(folder)
    for img_path in sorted(folder_path.glob("*")):
        if img_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            resize_to_16_9(img_path, img_path, target_size=target_size)
            print(f"Upscaled -> {img_path.name} ({target_size[0]}x{target_size[1]})")


if __name__ == "__main__":
    import sys

    target_folder = sys.argv[1] if len(sys.argv) > 1 else "frames"
    width = int(sys.argv[2]) if len(sys.argv) > 2 else 1920
    height = int(sys.argv[3]) if len(sys.argv) > 3 else 1080
    batch_upscale_folder(target_folder, (width, height))
