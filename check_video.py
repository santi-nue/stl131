name: Check pictures and create PDF

on:
  workflow_dispatch:
    inputs:
      zip_path:
        description: "Path to the ZIP file in this repository"
        required: true
        default: "pictures.zip"
        type: string

jobs:
  check-pictures:
    runs-on: ubuntu-latest

    steps:
      - name: Check out repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install Python dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Check pictures and create PDF
        env:
          ZIP_PATH: ${{ inputs.zip_path }}
        run: |
          python check_video.py "$ZIP_PATH"

      - name: Upload PDF artifact
        uses: actions/upload-artifact@v4
        with:
          name: different-pictures-pdf
          path: different_pictures.pdf
          if-no-files-found: error
