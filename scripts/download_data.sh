#!/bin/bash
# Download the raw polyp data on a machine with internet. curl only, no python.
# Run:  bash scripts/download_data.sh
# Source: PraNet repo README (github.com/DengPingFan/PraNet), the standard split used by most polyp papers.
#   TrainDataset (399.5 MB): Kvasir-SEG 900 + CVC-ClinicDB 550
#   TestDataset  (327.2 MB): CVC-300 60, CVC-ClinicDB 62, CVC-ColonDB 380, ETIS-LaribPolypDB 196, Kvasir 100
set -e
mkdir -p "$(dirname "$0")/../datasets_raw"; cd "$(dirname "$0")/../datasets_raw"
gdrive() {  # $1 = file id, $2 = output name; Google Drive large-file download with the confirm token
  local id=$1 out=$2 page uuid
  page=$(curl -s -L "https://drive.usercontent.google.com/download?id=$id&export=download")
  uuid=$(echo "$page" | grep -o 'name="uuid" value="[^"]*"' | sed 's/.*value="//; s/"//')
  curl -L --fail -o "$out" "https://drive.usercontent.google.com/download?id=$id&export=download&confirm=t&uuid=$uuid"
}
[ -s TrainDataset.zip ] || gdrive 1YiGHLw4iTvKdvbT6MgwO9zcCv8zJ_Bnb TrainDataset.zip
[ -s TestDataset.zip ]  || gdrive 1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao TestDataset.zip
ls -l *.zip; file *.zip; md5sum *.zip | tee md5_zips.txt
unzip -q -n TrainDataset.zip && unzip -q -n TestDataset.zip
echo "files: $(find . -type f | wc -l)"; find . -maxdepth 3 -type d | sort
echo "DONE"
