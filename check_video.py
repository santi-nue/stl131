import cv2
import numpy as np
from PIL import Image
import os
import subprocess
import sys
import glob

# Settings
output_folder = "different_pictures"
pdf_path = "different_pictures.pdf"
downloaded_video = "downloaded_video.mp4"

check_interval_seconds = 5
difference_threshold = 10.0


def download_video(video_url):
    print(f"Downloading video: {video_url}")

    command = [
    "yt-dlp",
    "--extractor-args",
    "youtube:player_client=android_vr",
    "-f",
    "mp4/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best",
    "--merge-output-format",
    "mp4",
    "-o",
    downloaded_video,
    video_url
    ]


    subprocess.run(command, check=True)

    if not os.path.exists(downloaded_video):
        raise ValueError("The video download failed or the output file was not found.")


def get_frame_at_time(cap, seconds):
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    success, frame = cap.read()
    return frame if success else None


def create_masks(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Green line range
    lower_green = np.array([35, 80, 80])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    # Gray part range
    lower_gray = np.array([0, 0, 40])
    upper_gray = np.array([180, 40, 220])
    gray_mask = cv2.inRange(hsv, lower_gray, upper_gray)

    not_green = cv2.bitwise_not(green_mask)
    not_gray = cv2.bitwise_not(gray_mask)

    valid_mask = cv2.bitwise_and(not_green, not_gray)

    return valid_mask


def pictures_are_different(previous_frame, current_frame):
    previous_mask = create_masks(previous_frame)
    current_mask = create_masks(current_frame)

    # Compare only areas that are neither green nor gray
    valid_mask = cv2.bitwise_and(previous_mask, current_mask)

    gray_previous = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
    gray_current = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)

    # Reduce black/white brightness differences
    gray_previous = cv2.equalizeHist(gray_previous)
    gray_current = cv2.equalizeHist(gray_current)

    difference = cv2.absdiff(gray_previous, gray_current)
    difference = cv2.bitwise_and(difference, difference, mask=valid_mask)

    average_difference = np.mean(difference)

    return average_difference > difference_threshold, average_difference


def main():
    if len(sys.argv) < 2:
        raise ValueError("Please provide the video URL as an argument.")

    video_url = sys.argv[1]

    download_video(video_url)

    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(downloaded_video)

    if not cap.isOpened():
        raise ValueError("Could not open the downloaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    if fps <= 0:
        raise ValueError("Could not determine the video frame rate.")

    video_length_seconds = frame_count / fps

    previous_frame = None
    current_time_seconds = 0
    picture_number = 1
    different_pictures = []

    while current_time_seconds <= video_length_seconds:
        frame = get_frame_at_time(cap, current_time_seconds)

        if frame is None:
            break

        if previous_frame is None:
            image_name = os.path.join(
                output_folder,
                f"picture_{picture_number:03d}.jpg"
            )

            cv2.imwrite(image_name, frame)

            pil_image = Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )
            different_pictures.append(pil_image)

            print(f"Saved first picture at {current_time_seconds} seconds.")
            picture_number += 1
        else:
            is_different, difference_value = pictures_are_different(
                previous_frame,
                frame
            )

            print(
                f"Time {current_time_seconds:6.1f} s | "
                f"Difference: {difference_value:6.2f} | "
                f"{'DIFFERENT' if is_different else 'Similar'}"
            )

            if is_different:
                image_name = os.path.join(
                    output_folder,
                    f"picture_{picture_number:03d}.jpg"
                )

                cv2.imwrite(image_name, frame)

                pil_image = Image.fromarray(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                )
                different_pictures.append(pil_image)

                print(f"Saved different picture: {image_name}")
                picture_number += 1

        previous_frame = frame
        current_time_seconds += check_interval_seconds

    cap.release()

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
