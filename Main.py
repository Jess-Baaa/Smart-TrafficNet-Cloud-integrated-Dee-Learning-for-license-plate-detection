import osa
import re
import cv2
import boto3
import pandas as pda
from ultralytics import YOLO
import easyocr
from datetime import datetimea
import shutil
from dotenv import load_dotenv
# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

IMAGE_DIR = "videos"   # input folder for images & videos
OUTPUT_DIR = "outputs"
CSV_FILE = "results.csv"

# How many frames to skip between processing.
SKIP_FRAMES = 30

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Load YOLOv8 model
model = YOLO("yolov8_license.pt")  # your trained weights

# OCR Reader
reader = easyocr.Reader(['en'])
load_dotenv ()
# ------------------
# AWS S3 CONFIG
# ------------------
load_dotenv()

AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_KEY")
AWS_REGION = os.getenv("AWS_REGION")
AWS_BUCKET = os.getenv("AWS_BUCKET")

# Initialize S3
s3 = boto3.client(
    "s3",
    aws_access_key_id=AWS_ACCESS_KEY,
    aws_secret_access_key=AWS_SECRET_KEY,
    region_name=AWS_REGION

)


# Maintain set of uploaded plates
uploaded_plates = set()


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def clean_plate_text(text):
    if not text:
        return ""
    cleaned = re.sub(r'[^A-Za-z0-9]', '', text).upper()
    return cleaned


def safe_timestamp_for_filename(ts: datetime):
    return ts.strftime("%d-%m-%Y-%H-%M-%S")


def human_readable_timestamp(ts: datetime):
    return ts.strftime("%Y-%m-%d %H:%M:%S")


# --------------------------------------------------
# FUNCTION: Detect & Recognize Number Plate
# --------------------------------------------------

def process_image(image_path=None, image_array=None, frame_id=None):
    assert image_path or image_array is not None

    if image_array is None:
        img = cv2.imread(image_path)
        if img is None:
            print(f"Failed to read {image_path}")
            return []
        image_name = os.path.basename(image_path)
    else:
        img = image_array
        image_name = f"frame_{frame_id}" if frame_id is not None else "frame"

    results = model(img)

    # ---------------- SHOW FULL FRAME WITH BOUNDING BOXES ----------------
    annotated_frame = results[0].plot()
    cv2.imshow("YOLOv8 Full Detection Frame", annotated_frame)
    cv2.waitKey(1)

    if len(results[0].boxes) == 0:
        return []

    output_data = []
    now = datetime.now()

    for i, box in enumerate(results[0].boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        h, w = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        plate_crop = img[y1:y2, x1:x2]

        # ---------------- SHOW CROPPED PLATE ----------------
        cv2.imshow("Cropped Plate", plate_crop)
        cv2.waitKey(1)

        text_result = reader.readtext(plate_crop, detail=0)
        raw_plate = text_result[0] if len(text_result) > 0 else ""

        cleaned = clean_plate_text(raw_plate)
        if not cleaned or len(cleaned) < 3:
            print("OCR returned empty/invalid plate -> skipping")
            continue

        ts_file = safe_timestamp_for_filename(now)
        ts_human = human_readable_timestamp(now)

        filename = f"{cleaned}_{ts_file}.jpg"
        crop_path = os.path.join(OUTPUT_DIR, filename)
        cv2.imwrite(crop_path, plate_crop)

        print(f"Detected Plate: '{raw_plate}' -> saved as {filename}")

        output_data.append({
            "file_name": filename,
            "plate_text_raw": raw_plate,
            "plate_text_clean": cleaned,
            "crop_path": crop_path,
            "time": ts_human
        })

    return output_data



# --------------------------------------------------
# UPLOAD TO S3
# --------------------------------------------------

def upload_to_s3(file_path, plate_text):
    if plate_text in uploaded_plates:
        print(f"Skipping upload -> {plate_text} already uploaded")
        return

    # Upload directly inside plates folder
    s3_key = f"plates/{os.path.basename(file_path)}"

    try:
        s3.upload_file(file_path, AWS_BUCKET, s3_key)
        print(f"Uploaded to S3: {s3_key}")
        uploaded_plates.add(plate_text)
        os.remove(file_path)
        print(f"Deleted local file: {file_path}")
    except Exception as e:
        print("S3 upload failed:", e)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():
    records = []

    for file in os.listdir(IMAGE_DIR):
        full_path = os.path.join(IMAGE_DIR, file)

        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            result = process_image(image_path=full_path)
            if result:
                records.extend(result)

        elif file.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            print(f"\n Processing video: {file}")
            cap = cv2.VideoCapture(full_path)

            frame_num = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_num += 1

                if frame_num % SKIP_FRAMES != 0:
                    continue

                result = process_image(image_array=frame, frame_id=frame_num)
                if result:
                    records.extend(result)

            cap.release()

    # Save CSV
    if records:
        df = pd.DataFrame(records)
        if os.path.exists(CSV_FILE):
            df.to_csv(CSV_FILE, mode="a", index=False, header=False)
        else:
            df.to_csv(CSV_FILE, index=False)

        print("\n Results saved to:", CSV_FILE)

        # UPLOAD UNIQUE PLATES
        for rec in records:
            upload_to_s3(rec["crop_path"], rec["plate_text_clean"])

    else:
        print("\n No results to save.")

    # # DELETE ONLY IMAGES INSIDE OUTPUT DIRECTORY
    if os.path.exists(OUTPUT_DIR):
        for f in os.listdir(OUTPUT_DIR):
            file_path = os.path.join(OUTPUT_DIR, f)
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
            except Exception as e:
                print("Failed to delete file:", file_path, "Error:", e)

        print("\n Images Delated")


    print("\n--- PROCESS COMPLETE ---")

cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
