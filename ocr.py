
import cv2
import pytesseract

# Tell Python where Tesseract is installed
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# OCR core function
def ocr_core(img):
    text = pytesseract.image_to_string(img)
    return text

# Read image
img = cv2.imread('img.png')

# Convert to grayscale
def get_greyscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Remove noise
def remove_noise(image):
    return cv2.medianBlur(image, 5)

# Thresholding
def thresholding(image):
    return cv2.threshold(
        image, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]

# Preprocessing
img = get_greyscale(img)
#img = remove_noise(img)
img = thresholding(img)


# Extract text
print(ocr_core(img))
