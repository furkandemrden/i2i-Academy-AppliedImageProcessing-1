import cv2
import imutils
import pytesseract


IMAGE_PATH = "araba.jpeg"  # kendi araba fotoğrafınla değiştir


def load_and_preprocess(image_path):
    """Load the image and prepare it for edge detection."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(gray, 11, 17, 17)  # kenarları korur, gürültüyü azaltır
    edged = cv2.Canny(blurred, 30, 200)

    return image, gray, edged


def find_plate_box(image, edged):
    """
    Find the bounding box that looks most like a license plate.

    Heuristics used (tuned on real car photos, not just synthetic ones):
    - Plates have a wide aspect ratio (Turkish plates ~4.6:1, kept a
      tolerant 3.3-5.8 range to allow for camera angle).
    - Plates sit in the lower portion of a front/rear car photo.
    - Among the small edge-based contours, the plate outline is usually
      NOT the largest overall contour (grille/bumper/headlights are
      bigger) but it IS the largest one that also matches the ratio and
      position constraints, so we filter first, then pick by area.
    """
    h_img, w_img = image.shape[:2]

    contours = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = imutils.grab_contours(contours)

    candidates = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w == 0 or h == 0:
            continue
        aspect_ratio = w / float(h)

        if (
            3.3 <= aspect_ratio <= 5.8
            and 15 <= h <= 60
            and w >= w_img * 0.2
            and y > h_img * 0.6
        ):
            candidates.append((w * h, x, y, w, h))

    if not candidates:
        return None

    candidates.sort(key=lambda t: t[0], reverse=True)
    _, x, y, w, h = candidates[0]
    return (x, y, w, h)


def crop_plate(image, box):
    """Crop the plate region from the original image, with a small margin."""
    x, y, w, h = box
    pad = 4
    h_img, w_img = image.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
    return image[y0:y1, x0:x1]


def read_plate_text(plate_image):
    """Run OCR on the cropped plate image."""
    gray_plate = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    gray_plate = cv2.resize(gray_plate, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(gray_plate, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    whitelist = "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    for psm in (8, 7, 6):
        text = pytesseract.image_to_string(thresh, config=f"--psm {psm} {whitelist}").strip()
        if text:
            return text
    return ""


def main():
    image, gray, edged = load_and_preprocess(IMAGE_PATH)
    print("Görsel boyutu:", image.shape)

    plate_box = find_plate_box(image, edged)
    print("Bulunan kutu:", plate_box)

    if plate_box is None:
        print("Plaka bulunamadı. Farklı bir görsel deneyin veya parametreleri ayarlayın.")
        return

    cropped_plate = crop_plate(image, plate_box)
    cv2.imwrite("cropped_plate.png", cropped_plate)

    plate_text = read_plate_text(cropped_plate)

    print("=" * 40)
    print(f"Algilanan Plaka: {plate_text if plate_text else '(okunamadi)'}")
    print("=" * 40)

    x, y, w, h = plate_box
    output = image.copy()
    cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.imwrite("detected_plate_outline.png", output)


if __name__ == "__main__":
    main()

    