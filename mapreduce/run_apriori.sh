#!/bin/bash
# Two-stage Hadoop Streaming Apriori on YARN (M2).
# Run inside the namenode:  docker exec -it namenode bash /mapreduce/run_apriori.sh <min_support>
# Full data:                docker exec -it -e RUN_MODE=full namenode bash /mapreduce/run_apriori.sh <min_support>
# Support sweep:            docker exec -it namenode bash /mapreduce/run_apriori.sh 0.01 0.005 0.001
#
# <min_support> is a fraction of baskets (0.01 = 1%) or, without a decimal point, an
# absolute basket count (e.g. 100). Default 0.01.
# Results land in HDFS ($OUT) and, through the ./results mount, in the repo under
# results/apriori/<mode>/ (merged outputs, job logs with counters, apriori_runs.csv).
# AI-assisted: drafted with Claude, reviewed and modified by Aatmik Bhagat.
set -euo pipefail

# Same per-mode folders as src/config.py PATHS: RUN_MODE=sample (default) or full.
RUN_MODE=${RUN_MODE:-sample}
INPUT=/instacart/curated/$RUN_MODE/transactions.txt
OUT=/instacart/output/$RUN_MODE/apriori
STREAMING_JAR=$(ls "$HADOOP_HOME"/share/hadoop/tools/lib/hadoop-streaming-*.jar | head -n 1)
HERE=$(cd "$(dirname "$0")" && pwd)
REDUCERS=${REDUCERS:-2}                       # set explicitly instead of Hadoop's default of 1
LOCAL_OUT=${LOCAL_OUT:-/results/apriori/$RUN_MODE}
SUPPORTS=("$@")
[ ${#SUPPORTS[@]} -eq 0 ] && SUPPORTS=(0.01)

mkdir -p "$LOCAL_OUT/logs"
RUNS_CSV=$LOCAL_OUT/apriori_runs.csv
[ -f "$RUNS_CSV" ] || echo "min_support,min_count,n_baskets,n_freq_items,n_freq_pairs,stage1_sec,stage2_sec,total_sec,stage1_combine_in,stage1_combine_out,stage2_combine_in,stage2_combine_out,stage2_shuffle_bytes,reducers" > "$RUNS_CSV"

# Right after startup the namenode stays in safe mode until the datanodes report in.
hdfs dfsadmin -safemode wait >/dev/null

if ! hdfs dfs -test -e "$INPUT"; then
  echo "ERROR: $INPUT not found in HDFS." >&2
  echo "M3's section 4 writes it. To test before that, build it from the sample and upload it:" >&2
  echo "  python3 -m src.apriori_local build data/sample/order_products__prior.csv.gz data/curated/sample/transactions_local.txt" >&2
  echo "  docker exec namenode hdfs dfs -mkdir -p /instacart/curated/$RUN_MODE" >&2
  echo "  docker exec namenode hdfs dfs -put -f /data/curated/sample/transactions_local.txt $INPUT" >&2
  exit 1
fi

# Spark writes text output as a folder of part files; a hand-uploaded file is a single file.
if hdfs dfs -test -d "$INPUT"; then CAT_PATH="$INPUT/part-*"; else CAT_PATH="$INPUT"; fi
N=$(hdfs dfs -cat $CAT_PATH | grep -c . || true)
echo "Input: $INPUT ($N baskets) | jar: $STREAMING_JAR | reducers: $REDUCERS"

# pull one job counter out of a saved log, e.g. "Combine input records=12345"
counter() { grep -m1 "$2=" "$1" | sed 's/.*=//' | tr -d ' \r' || true; }

for S in "${SUPPORTS[@]}"; do
  # fraction -> absolute count ceil(s * N); a plain integer is used as the count directly
  if [[ "$S" == *.* ]]; then
    MIN_COUNT=$(awk -v s="$S" -v n="$N" 'BEGIN { c = s * n; print (c == int(c)) ? c : int(c) + 1 }')
  else
    MIN_COUNT=$S
  fi
  TAG=minsup_$S
  DIR=$LOCAL_OUT/$TAG
  mkdir -p "$DIR"
  hdfs dfs -rm -r -f -skipTrash "$OUT/$TAG/items" "$OUT/$TAG/pairs" >/dev/null 2>&1 || true
  echo
  echo "=== min support $S -> min count $MIN_COUNT of $N baskets ==="

  # ---- Stage 1: frequent items. Scripts go to every task with -files and are called by
  # basename. reducer_sum.py --combiner pre-sums on each mapper to shrink the shuffle.
  T0=$(date +%s)
  hadoop jar "$STREAMING_JAR" \
    -D mapreduce.job.name="cp422-apriori-items-$RUN_MODE-$S" \
    -D mapreduce.job.reduces="$REDUCERS" \
    -files "$HERE/mapper_items.py,$HERE/reducer_sum.py" \
    -mapper "python3 mapper_items.py" \
    -combiner "python3 reducer_sum.py --combiner" \
    -reducer "python3 reducer_sum.py" \
    -cmdenv MIN_SUPPORT_COUNT="$MIN_COUNT" \
    -input "$INPUT" -output "$OUT/$TAG/items" 2>&1 | tee "$LOCAL_OUT/logs/${TAG}_stage1.log"
  T1=$(date +%s)

  # merge stage 1's part files into the side file that stage 2 ships to its mappers
  rm -f "$DIR/frequent_items.txt"
  hdfs dfs -getmerge "$OUT/$TAG/items/part-*" "$DIR/frequent_items.txt"
  N_ITEMS=$(grep -c . "$DIR/frequent_items.txt" || true)
  echo "Frequent items: $N_ITEMS"

  # ---- Stage 2: frequent pairs, with frequent_items.txt in the distributed cache.
  hadoop jar "$STREAMING_JAR" \
    -D mapreduce.job.name="cp422-apriori-pairs-$RUN_MODE-$S" \
    -D mapreduce.job.reduces="$REDUCERS" \
    -files "$HERE/mapper_pairs.py,$HERE/reducer_sum.py,$DIR/frequent_items.txt" \
    -mapper "python3 mapper_pairs.py" \
    -combiner "python3 reducer_sum.py --combiner" \
    -reducer "python3 reducer_sum.py" \
    -cmdenv MIN_SUPPORT_COUNT="$MIN_COUNT" \
    -input "$INPUT" -output "$OUT/$TAG/pairs" 2>&1 | tee "$LOCAL_OUT/logs/${TAG}_stage2.log"
  T2=$(date +%s)

  rm -f "$DIR/frequent_pairs.txt"
  hdfs dfs -getmerge "$OUT/$TAG/pairs/part-*" "$DIR/frequent_pairs.txt"
  N_PAIRS=$(grep -c . "$DIR/frequent_pairs.txt" || true)
  echo "$N" > "$DIR/n_baskets.txt"

  L1=$LOCAL_OUT/logs/${TAG}_stage1.log
  L2=$LOCAL_OUT/logs/${TAG}_stage2.log
  echo "$S,$MIN_COUNT,$N,$N_ITEMS,$N_PAIRS,$((T1-T0)),$((T2-T1)),$((T2-T0)),$(counter "$L1" 'Combine input records'),$(counter "$L1" 'Combine output records'),$(counter "$L2" 'Combine input records'),$(counter "$L2" 'Combine output records'),$(counter "$L2" 'Reduce shuffle bytes'),$REDUCERS" >> "$RUNS_CSV"
  echo "Frequent pairs: $N_PAIRS | stage 1 $((T1-T0))s | stage 2 $((T2-T1))s"
done

echo
echo "Done. HDFS: $OUT/minsup_*/{items,pairs} | repo: results/apriori/$RUN_MODE/ (timings in apriori_runs.csv)"