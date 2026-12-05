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

difference_threshold = 10.0

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def extract_zip(zip_path, extract_folder):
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


def create_masks(frame):
    """
    Create a mask that keeps only the parts we want to compare.
    It removes:
    - the green line
    - the gray part
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Green line range
    lower_green = np.array([35, 80, 80])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    # Gray part range
    lower_gray = np.array([0, 0, 40])
    upper_gray = np.array([180, 40, 220])
    gray_mask = cv2.inRange(hsv, lower_gray, upper_gray)

    # Keep only pixels that are not green and not gray
    not_green = cv2.bitwise_not(green_mask)
    not_gray = cv2.bitwise_not(gray_mask)

    valid_mask = cv2.bitwise_and(not_green, not_gray)

    return valid_mask


def pictures_are_different(previous_frame, current_frame):
    """
    Compare two pictures while ignoring:
    - color differences
    - black and white brightness differences
    - the green line
    - the gray part
    """
    previous_mask = create_masks(previous_frame)
    current_mask = create_masks(current_frame)

    # A pixel is compared only if it is not green or gray in either picture
    valid_mask = cv2.bitwise_and(previous_mask, current_mask)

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
            # Save the first picture as the starting reference
            output_name = os.path.join(
                output_folder,
                f"picture_{picture_number:03d}.jpg"
            )

            cv2.imwrite(output_name, frame)

            pil_image = Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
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

                pil_image = Image.fromarray(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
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
