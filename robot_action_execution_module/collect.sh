#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
if [[ $# != 4 || ! $1 =~ ^[ABC]$ || ! $2 =~ ^[A-Za-z_]+[0-9]+$ || ! $3 =~ ^[1-9][0-9]*$ || ! $4 =~ ^(train|test_seen|test_unseen)$ ]]; then
  echo "Usage: collect.sh A|B|C OBJECT POS_INDEX train|test_seen|test_unseen" >&2
  exit 2
fi
export FLATLAB_SPLIT=$4 POS_INDEX=$3
dest="Data/Strategy${1}_V2/$4/$2/record_${3}_T"
[[ ! -e "$dest" ]] || { echo "$dest exists" >&2; exit 2; }
attempts=${FLATLAB_ATTEMPTS:-3}
[[ $attempts =~ ^[1-9][0-9]*$ ]] || exit 2
mkdir -p "$(dirname "$dest")"
work=$(mktemp -d Data/.trial.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
for ((i=1; i<=attempts; i++)); do
  export FLATLAB_TRIAL_ROOT="$PWD/$work/$i"
  echo "Trial $i/$attempts for $1 $2"
  status=0
  timeout -k 30s "${FLATLAB_TIMEOUT:-1200}" "${ISAACSIM_ROOT:?}/python.sh" \
    "robot_action_execution_module/data_collection/strategy_${1,,}.py" \
    --object_name "$2" --data_collection_flag True --record_video_flag False --object_random_init True || status=$?
  sample="$FLATLAB_TRIAL_ROOT/${dest#Data/}"
  if ((status == 0)) && [[ -s "$sample/initial_env.ply" && -s "$sample/start_pos.txt" && -s "$sample/end_pos.txt" ]]; then
    if [[ ${FLATLAB_DEMO:-0} == 1 && ! -s "$sample/demonstration.npz" ]]; then continue; fi
    mv -T "$sample" "$dest"
    echo "Saved $dest"
    exit 0
  fi
  echo "Discarded trial $i (exit $status, no complete successful record)" >&2
done
exit 1
