#!/bin/zsh

set -euo pipefail

DEST_DIR="/Users/qifan/Documents/eeg-seizure-detection/data/raw/chbmit/chb01"
BASE_URL="https://physionet.org/files/chbmit/1.0.0/chb01"
LOG_FILE="/Users/qifan/Documents/eeg-seizure-detection/results/logs/chb01_download.log"

mkdir -p "$DEST_DIR"
mkdir -p "$(dirname "$LOG_FILE")"
cd "$DEST_DIR"

files=(
  chb01-summary.txt
  chb01_01.edf
  chb01_02.edf
  chb01_03.edf
  chb01_03.edf.seizures
  chb01_04.edf
  chb01_04.edf.seizures
  chb01_05.edf
  chb01_06.edf
  chb01_07.edf
  chb01_08.edf
  chb01_09.edf
  chb01_10.edf
  chb01_11.edf
  chb01_12.edf
  chb01_13.edf
  chb01_14.edf
  chb01_15.edf
  chb01_15.edf.seizures
  chb01_16.edf
  chb01_16.edf.seizures
  chb01_17.edf
  chb01_18.edf
  chb01_18.edf.seizures
  chb01_19.edf
  chb01_20.edf
  chb01_21.edf
  chb01_21.edf.seizures
  chb01_22.edf
  chb01_23.edf
  chb01_24.edf
  chb01_25.edf
  chb01_26.edf
  chb01_26.edf.seizures
  chb01_27.edf
  chb01_29.edf
  chb01_30.edf
  chb01_31.edf
  chb01_32.edf
  chb01_33.edf
  chb01_34.edf
  chb01_36.edf
  chb01_37.edf
  chb01_38.edf
  chb01_39.edf
  chb01_40.edf
  chb01_41.edf
  chb01_42.edf
  chb01_43.edf
  chb01_46.edf
)

for f in "${files[@]}"; do
  if curl -fL -C - --retry 5 -o "$f" "$BASE_URL/$f"; then
    printf '%s\tDONE\t%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$f" | tee -a "$LOG_FILE"
  else
    printf '%s\tFAILED\t%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$f" | tee -a "$LOG_FILE" >&2
    exit 1
  fi
done
