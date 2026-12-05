import cv2
import numpy as np
from PIL import Image
import os
import sys
import zipfile
import re
import shutil

# Settings
output_folder = "different_pictures"
pdf_path = "different_pictures.pdf"
extract_folder = "extracted_pictures"

difference_threshold = 0.1

# Used to detect the real picture area and remove black side margins
black_margin_threshold = 15

# Gray range used when comparing pictures
lower_gray_comparison = np.array([0, 0, 40])
upper_gray_comparison = np.array([180, 255, 220])

# Gray range used to clean the picture for the PDF
# This removes gray around the black characters too
lower_gray_pdf = np.array([0, 0, 80])
upper_gray_pdf = np.array([180, 255, 200])

# Green line range
lower_green = np.array([35, 80, 80])
upper_green = np.array([85, 255, 255])

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def extract_zip(zip_path, extract_folder):
    """
    Extract the ZIP file with the pictures.
    """
    if not os.path.exists(zip_path):
        raise ValueError(f"ZIP file not found: {zip_path}")

    # Remove old extracted files if this script runs again
    if os.path.exists(extract_folder):
        shutil.rmtree(extract_folder)

    os.makedirs(extract_folder, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zip_file:
        zip_file.extractall(extract_folder)

    print(f"Extracted ZIP file to: {extract_folder}")


def get_time_from_filename(file_path):
    """
    Get only the time part HHMMSS from filenames such as:
    Screenshot_20261124_084159_org.schabi.newpipe.jpg

    Returns:
        '084159' for the example above.
    """
    file_name = os.path.basename(file_path)

    # Looks for _084159_ in the filename
    match = re.search(r"_(\d{6})_", file_name)

    if match:
        return match.group(1)

    # If no time is found, put the picture at the end
    return "999999"


def get_picture_files(extract_folder):
    """
    Find all pictures inside the extracted ZIP folder
    and sort them by the HHMMSS time in their filenames.
    """
    picture_files = []

    for root, folders, files in os.walk(extract_folder):
        for file_name in files:
            if file_name.lower().endswith(IMAGE_EXTENSIONS):
                full_path = os.path.join(root, file_name)
                picture_files.append(full_path)

    # Sort pictures using only the HHMMSS time from the filename
    picture_files.sort(key=get_time_from_filename)

    if not picture_files:
        raise ValueError("No pictures were found inside the ZIP file.")

    print(f"Found {len(picture_files)} pictures.")

    return picture_files


def create_comparison_masks(frame):
    """
    Create masks used when comparing two pictures.

    This ignores:
    - the green line
    - the main gray part
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(
        hsv,
        lower_green,
        upper_green
    )

    gray_mask = cv2.inRange(
        hsv,
        lower_gray_comparison,
        upper_gray_comparison
    )

    return green_mask, gray_mask


def pictures_are_different(previous_frame, current_frame):
    """
    Compare two pictures while ignoring:
    - color differences
    - black and white brightness differences
    - the green line
    - the main gray part
    """
    previous_green_mask, previous_gray_mask = create_comparison_masks(
        previous_frame
    )

    current_green_mask, current_gray_mask = create_comparison_masks(
        current_frame
    )

    # Combine green and gray areas
    previous_unwanted = cv2.bitwise_or(
        previous_green_mask,
        previous_gray_mask
    )

    current_unwanted = cv2.bitwise_or(
        current_green_mask,
        current_gray_mask
    )

    # Keep only pixels that are not green and not gray
    previous_valid = cv2.bitwise_not(previous_unwanted)
    current_valid = cv2.bitwise_not(current_unwanted)

    # A pixel is compared only if it is valid in both pictures
    valid_mask = cv2.bitwise_and(previous_valid, current_valid)

    # Remove color differences by converting to grayscale
    gray_previous = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
    gray_current = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)

    # Reduce black/white brightness differences
    gray_previous = cv2.equalizeHist(gray_previous)
    gray_current = cv2.equalizeHist(gray_current)

    # Compare only valid areas
    difference = cv2.absdiff(gray_previous, gray_current)
    difference = cv2.bitwise_and(difference, difference, mask=valid_mask)

    average_difference = np.mean(difference)

    return average_difference > difference_threshold, average_difference


def remove_green_and_gray_for_pdf(frame):
    """
    Replace the green line and all gray parts with white.
    This cleaned picture is used in the PDF.

    This removes gray around the black characters too.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(
        hsv,
        lower_green,
        upper_green
    )

    gray_mask = cv2.inRange(
        hsv,
        lower_gray_pdf,
        upper_gray_pdf
    )

    unwanted_mask = cv2.bitwise_or(green_mask, gray_mask)

    # Make unwanted areas white
    frame[unwanted_mask > 0] = [255, 255, 255]

    return frame


def crop_black_vertical_margins(frame):
    """
    Remove black margins on the left and right sides.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Pixels brighter than this value are considered real picture content
    _, content_mask = cv2.threshold(
        gray,
        black_margin_threshold,
        255,
        cv2.THRESH_BINARY
    )

    content_points = cv2.findNonZero(content_mask)

    if content_points is None:
        return frame

    x, y, width, height = cv2.boundingRect(content_points)

    # Crop only the left and right black margins
    cropped_frame = frame[:, x:x + width]

    return cropped_frame


def prepare_picture_for_pdf(frame):
    """
    Prepare one picture for the PDF:
    1. Remove the green line and all gray parts.
    2. Remove black vertical margins.
    """
    cleaned_frame = remove_green_and_gray_for_pdf(frame)
    cropped_frame = crop_black_vertical_margins(cleaned_frame)

    return cropped_frame


def main():
    if len(sys.argv) < 2:
        raise ValueError(
            "Please provide the ZIP file path as an argument.\n"
            "Example: python check_video.py pictures.zip"
        )

    zip_path = sys.argv[1]

    # Extract the ZIP file
    extract_zip(zip_path, extract_folder)

    # Get pictures sorted by HHMMSS time
    picture_files = get_picture_files(extract_folder)

    # Create output folder
    os.makedirs(output_folder, exist_ok=True)

    previous_frame = None
    picture_number = 1
    different_pictures = []

    for picture_path in picture_files:
        frame = cv2.imread(picture_path)

        if frame is None:
            print(f"Could not read picture: {picture_path}")
            continue

        file_name = os.path.basename(picture_path)

        if previous_frame is None:
            # Save the first original picture as the starting reference
            output_name = os.path.join(
                output_folder,
                f"picture_{picture_number:03d}.jpg"
            )

            cv2.imwrite(output_name, frame)

            # Prepare the cleaned and cropped picture for the PDF
            pdf_frame = prepare_picture_for_pdf(frame)

            pil_image = Image.fromarray(
                cv2.cvtColor(pdf_frame, cv2.COLOR_BGR2RGB)
            )
            different_pictures.append(pil_image)

            print(f"Saved first picture: {file_name}")
            picture_number += 1
        else:
            is_different, difference_value = pictures_are_different(
                previous_frame,
                frame
            )

            print(
                f"{file_name} | "
                f"Difference: {difference_value:6.2f} | "
                f"{'DIFFERENT' if is_different else 'Similar'}"
            )

            if is_different:
                output_name = os.path.join(
                    output_folder,
                    f"picture_{picture_number:03d}.jpg"
                )

                cv2.imwrite(output_name, frame)

                # Prepare the cleaned and cropped picture for the PDF
                pdf_frame = prepare_picture_for_pdf(frame)

                pil_image = Image.fromarray(
                    cv2.cvtColor(pdf_frame, cv2.COLOR_BGR2RGB)
                )
                different_pictures.append(pil_image)

                print(f"Saved different picture: {output_name}")
                picture_number += 1

        # Keep this picture for comparison with the next one
        previous_frame = frame

    # Create one PDF with all different pictures
    if different_pictures:
        first_picture = different_pictures[0]
        other_pictures = different_pictures[1:]

        first_picture.save(
            pdf_path,
            save_all=True,
            append_images=other_pictures
        )

        print(f"\nCreated PDF with {len(different_pictures)} pictures:")
        print(pdf_path)
    else:
        print("\nNo pictures were saved.")


if __name__ == "__main__":
    main()
