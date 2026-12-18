#!/bin/bash
# ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
# Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
# Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
# Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl
# Download -> verify md5 (one re-fetch) -> list -> stream-parse -> delete, one WinMET volume at a time.
: # activate your Python environment first
W=${ANFL_WORK:-$PWD/work}; R=${ANFL_DATA:-$PWD/data_store}/raw/D2; O=${ANFL_DATA:-$PWD/data_store}/parsed/D2; mkdir -p $O
declare -A MD5=([1]=bf51181eafc8452090bb6ce9f47b6714 [2]=aee86b4591a46c69b0d027de80ff1011 [3]=996723774909bc2e6745382697317460 [4]=4f5acbabeb9d24c96dadef71f56bd916 [5]=b3d15c97990dd0dfb0d94e369f486025)
for v in ${VOLS:-1 2 3 4 5}; do
  F=$R/WinMET_volume_$v.7z
  for attempt in 1 2; do
    if [ ! -f $F ]; then aria2c -q -x 8 -s 8 -k 20M --file-allocation=none -d $R -o WinMET_volume_$v.7z "https://zenodo.org/api/records/16414116/files/WinMET_volume_$v.7z/content"; fi
    m=$(md5sum $F | cut -d' ' -f1)
    echo "$(date -u +%FT%TZ) WinMET_volume_$v.7z attempt=$attempt size=$(stat -c %s $F) md5=$m expected=${MD5[$v]} sha256=$(sha256sum $F|cut -d' ' -f1)" >> $W/logs/d2_volumes.log
    [ "$m" == "${MD5[$v]}" ] && break
    rm -f $F
  done
  [ -f $F ] || { echo "$(date -u +%FT%TZ) volume $v EXCLUDED after md5 mismatch twice" >> $W/logs/d2_volumes.log; continue; }
  7z l -slt -pinfected $F > $W/logs/winmet_v${v}_list.txt 2>&1
  python -I $(dirname "$0")/parse_winmet_volume.py $F $W/logs/winmet_v${v}_list.txt $O $v $PWD/src ${ANFL_META:-$PWD/data/meta}/cape_signature_ttps.json ${ANFL_META:-$PWD/data/meta}/attack_crosswalk.csv ${ANFL_META:-$PWD/data/meta}/attack_v20.1_active_techniques.csv > $W/logs/parse_winmet_v$v.log 2>&1
  echo "$(date -u +%FT%TZ) volume $v parsed: $(tail -1 $W/logs/parse_winmet_v$v.log)" >> $W/logs/d2_volumes.log
  rm -f $F; echo "$(date -u +%FT%TZ) volume $v raw archive deleted" >> $W/logs/d2_volumes.log
done
