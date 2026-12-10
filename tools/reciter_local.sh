#!/usr/bin/env bash
# A reciter's whole Quran on one machine: the engine, the phone-level aligner on its breath groups, the merge.
#
#   tools/reciter_local.sh AUDIO_FOLDER [MARKS_FOLDER]
#
# AUDIO_FOLDER holds the recordings, one a surah (NNN.mp3); its name is the reciter's. The results are
# data/demo/NAME_NNN.json, as `tawqit` and tools/refine.py leave them: copy them to data/reciters/NAME/NNN.json
# and run tools/reciter_export.py there. MARKS_FOLDER is a second model's marks for the same recordings
# (tools/marks.py), if the joins the signal shows are to go on them.
#
# The same work as tools/reciter_modal.py, for a machine of one's own. It needs the aligner (see the top of
# tools/mfa_local.py; MFA says where its `mfa` program is, if not in data/tools/mfa-env) and its model in
# data/vendor/mfa-quran-hafs. Hani ar-Rifai's 114 recordings, 25 hours, took 28 minutes on 16 threads beside
# another job; ENGINES and JOBS say how many recordings are listened to at once and how many threads align.
# The engine needs about 1 GB for each hour of a recording.
set -uo pipefail
cd "$(dirname "$0")/.."
audio=$(realpath "$1") marks=${2:+$(realpath "$2")}
name=$(basename "$audio")
mfa=${MFA:-data/tools/mfa-env/bin/mfa}
engines=${ENGINES:-2}
mkdir -p data/refine/logs
# Each recording in a process of its own: one that runs out of memory loses only itself.
ls "$audio"/*.mp3 | xargs -P "$engines" -n 1 uv run -q tawqit --out data/demo --threads 4 ${marks:+--marks "$marks"} >"data/refine/logs/$name.engine.log" 2>&1
echo "listened to $(ls data/demo/"${name}"_*.json | wc -l) recordings"
names=$(cd data/demo && ls "${name}"_*.json | sed 's/\.json$//')
# shellcheck disable=SC2086
uv run -q python tools/refine.py prepare $names >"data/refine/logs/$name.prepare.log" 2>&1
for b in $(seq 0 11); do # a twelfth of the recordings at a time: a failure costs that much, and the memory stays small
    part=$(echo "$names" | awk "NR%12==$b")
    [ -z "$part" ] && continue
    # shellcheck disable=SC2086
    uv run -q python tools/mfa_local.py --mfa "$mfa" --jobs "${JOBS:-6}" $part >"data/refine/logs/$name.mfa.$b.log" 2>&1
    echo "aligned part $b: $(grep -a '^exit' "data/refine/logs/$name.mfa.$b.log")"
done
uv run -q python tools/refine.py merge >"data/refine/logs/$name.merge.log" 2>&1
echo "merged $(grep -c '^'"$name"'_' "data/refine/logs/$name.merge.log") recordings"
