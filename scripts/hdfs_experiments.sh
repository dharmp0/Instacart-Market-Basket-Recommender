#!/bin/bash
# AI-assisted: drafted with Claude, reviewed and modified by Dharm Patel.
# HDFS evidence for the report: row counts, block size and replication experiments.
# Run inside the namenode after load_to_hdfs.sh:
#   docker exec -it namenode bash /scripts/hdfs_experiments.sh
# Results go to /results/hdfs/ (= results/hdfs/ in the repo). RUNS=1 makes it faster.
set -euo pipefail

EVIDENCE=/results/hdfs
TABLES="orders order_products__prior order_products__train products aisles departments"
PRIOR_128=/instacart/raw/order_products__prior/order_products__prior.csv
EXP=/instacart/experiments
PRIOR_64=$EXP/prior_64m/order_products__prior.csv
SCRATCH=/tmp/cp422/experiments
RUNS=${RUNS:-3}
STREAMING_JAR=$(ls "$HADOOP_HOME"/share/hadoop/tools/lib/hadoop-streaming-*.jar | head -n 1)

mkdir -p "$EVIDENCE"
hdfs dfsadmin -safemode wait >/dev/null

# Files written from Jupyter before hdfs-site.xml existed asked for 3 replicas, which
# two datanodes cannot hold; bring everything back to the cluster's factor of 2.
hdfs dfs -setrep 2 /instacart /tmp >/dev/null 2>&1 || true

expected_rows() {
  # Approximate sizes from the project brief ("3.4M", "49.7K", ...) and the rounding
  # each one implies (half a unit of its last digit): "1.4M" covers 1.35M to 1.45M.
  case $1 in
    orders) echo "3400000 50000" ;; order_products__prior) echo "32400000 50000" ;;
    order_products__train) echo "1400000 50000" ;; products) echo "49700 50" ;;
    aisles) echo "134 0" ;; departments) echo "21 0" ;;
  esac
}

# Count data rows from fsck block lines; grep -c exits 1 on zero matches.
count_blocks() { hdfs fsck "$1" -files -blocks 2>/dev/null | grep -cE '^[0-9]+\. BP-' || true; }
fsck_value() { hdfs fsck "$1" 2>/dev/null | grep -m1 "$2" | awk -F: '{gsub(/^[ \t]+/, "", $2); split($2, a, " "); print a[1]}'; }
seconds_since() { awk -v s="$1" -v e="$(date +%s.%N)" 'BEGIN { printf "%.2f", e - s }'; }

echo "================ 1. Row counts: HDFS vs local file vs project brief"
OUT=$EVIDENCE/row_counts.csv
echo "dataset,table,hdfs_rows,local_rows,brief_approx,hdfs_equals_local,matches_brief_rounding" > "$OUT"
FAIL=0
for table in $TABLES; do
  # Minus 1 for the header line.
  hdfs_rows=$(( $(hdfs dfs -cat "/instacart/raw/$table/$table.csv" | wc -l) - 1 ))
  local_rows=$(( $(wc -l < "/data/$table.csv") - 1 ))
  read -r expected tolerance <<< "$(expected_rows "$table")"
  same=$([ "$hdfs_rows" -eq "$local_rows" ] && echo yes || echo no)
  near=$(awk -v r="$hdfs_rows" -v e="$expected" -v t="$tolerance" 'BEGIN { d = r - e; if (d < 0) d = -d; print (d <= t) ? "yes" : "no" }')
  [ "$same" = yes ] && [ "$near" = yes ] || FAIL=1
  printf "  %-24s hdfs=%-10s local=%-10s ~%-9s equal=%s brief=%s\n" "$table" "$hdfs_rows" "$local_rows" "$expected" "$same" "$near"
  echo "full,$table,$hdfs_rows,$local_rows,$expected,$same,$near" >> "$OUT"
done
for table in $TABLES; do
  # -text decompresses the gzipped sample on the fly.
  hdfs_rows=$(( $(hdfs dfs -text "/instacart/sample/$table/$table.csv.gz" | wc -l) - 1 ))
  local_rows=$(( $(zcat "/data/sample/$table.csv.gz" | wc -l) - 1 ))
  same=$([ "$hdfs_rows" -eq "$local_rows" ] && echo yes || echo no)
  [ "$same" = yes ] || FAIL=1
  printf "  sample/%-17s hdfs=%-10s local=%-10s equal=%s\n" "$table" "$hdfs_rows" "$local_rows" "$same"
  echo "sample,$table,$hdfs_rows,$local_rows,,$same," >> "$OUT"
done
[ "$FAIL" -eq 0 ] && echo "  PASS: all row counts verified" || echo "  FAIL: see $OUT"

echo "================ 2. Block size: 128 MB (default) vs 64 MB"
# The same 577 MB file uploaded with half the block size doubles the number of blocks,
# and so the number of input splits and map tasks a MapReduce job launches over it.
hdfs dfs -mkdir -p "$(dirname "$PRIOR_64")"
hdfs dfs -D dfs.blocksize=67108864 -put -f /data/order_products__prior.csv "$PRIOR_64"
hdfs fsck "$(dirname "$PRIOR_64")" -files -blocks -locations 2>/dev/null > "$EVIDENCE/fsck_blocksize_64m.txt"
echo "  128 MB copy: $(count_blocks "$PRIOR_128") blocks | 64 MB copy: $(count_blocks "$PRIOR_64") blocks"

OUT=$EVIDENCE/blocksize_experiment.csv
echo "variant,block_size_mb,blocks,run,map_tasks,data_local_maps,rack_local_maps,seconds,lines" > "$OUT"
hdfs dfs -mkdir -p "$SCRATCH"
for variant in 128m 64m; do
  if [ "$variant" = 128m ]; then input=$PRIOR_128; else input=$PRIOR_64; fi
  blocks=$(count_blocks "$input")
  for run in $(seq 1 "$RUNS"); do
    output=$SCRATCH/wc_${variant}_$run
    hdfs dfs -rm -r -f -skipTrash "$output" >/dev/null 2>&1
    log=$EVIDENCE/job_wc_${variant}_run$run.log
    start=$(date +%s.%N)
    # Map-only job: each map task counts the lines of its own split, so the number of
    # part files equals the number of map tasks and their sum is a second row count.
    hadoop jar "$STREAMING_JAR" \
      -D mapreduce.job.name="cp422-blocksize-$variant-run$run" \
      -D mapreduce.job.reduces=0 \
      -input "$input" -output "$output" -mapper "wc -l" > "$log" 2>&1 \
      || { echo "  Job failed (is YARN up? docker compose ps). Log: results/hdfs/$(basename "$log")" >&2; exit 1; }
    seconds=$(seconds_since "$start")
    maps=$(hdfs dfs -ls "$output" | grep -c 'part-' || true)
    lines=$(hdfs dfs -cat "$output/part-*" | awk '{ s += $1 } END { print s }')
    data_local=$(grep -oP 'Data-local map tasks=\K[0-9]+' "$log" || echo 0)
    rack_local=$(grep -oP 'Rack-local map tasks=\K[0-9]+' "$log" || echo 0)
    printf "  %-5s run %s: %s blocks, %s map tasks (data-local %s, rack-local %s), %ss, %s lines\n" \
      "$variant" "$run" "$blocks" "$maps" "$data_local" "$rack_local" "$seconds" "$lines"
    echo "$variant,${variant%m},$blocks,$run,$maps,$data_local,$rack_local,$seconds,$lines" >> "$OUT"
  done
done

echo "================ 3. Replication factor on the 64 MB copy"
# Replication is per file and can change after upload: the namenode schedules extra
# copies or deletes surplus ones in the background.
OUT=$EVIDENCE/replication_experiment.csv
echo "step,target_replication,avg_block_replication,under_replicated_blocks,disk_consumed_bytes,seconds" > "$OUT"
record() {
  # record <step> <target> <seconds>
  local avg under disk
  avg=$(fsck_value "$PRIOR_64" "Average block replication")
  under=$(fsck_value "$PRIOR_64" "Under-replicated blocks")
  disk=$(hdfs dfs -du -s "$PRIOR_64" | awk '{ print $2 }')
  printf "  %-34s target=%s avg replication=%s under-replicated=%s disk=%s B (%ss)\n" "$1" "$2" "$avg" "$under" "$disk" "$3"
  echo "$1,$2,$avg,$under,$disk,$3" >> "$OUT"
}
record "initial" 2 0
start=$(date +%s.%N); hdfs dfs -setrep -w 1 "$PRIOR_64" >/dev/null 2>&1
record "setrep 1 (half the disk)" 1 "$(seconds_since "$start")"
start=$(date +%s.%N); hdfs dfs -setrep -w 2 "$PRIOR_64" >/dev/null 2>&1
record "setrep 2 (re-replicate)" 2 "$(seconds_since "$start")"
# A factor above the number of datanodes cannot be met: no -w here, it would wait forever.
hdfs dfs -setrep 3 "$PRIOR_64" >/dev/null 2>&1; sleep 5
record "setrep 3 (only 2 datanodes)" 3 0
hdfs fsck "$PRIOR_64" -files -blocks -locations 2>/dev/null > "$EVIDENCE/fsck_replication_3.txt"
hdfs dfs -setrep -w 2 "$PRIOR_64" >/dev/null 2>&1
record "back to 2" 2 0

echo "================ 4. Whole-filesystem health after the experiments"
hdfs fsck / 2>/dev/null | tee "$EVIDENCE/fsck_summary.txt" | grep -E "Total size|Total files|Total blocks|Under-replicated|Missing replicas|Average block replication|Corrupt blocks|is HEALTHY|is CORRUPT"

echo
echo "Evidence written to results/hdfs/. Screenshots to take for report/figures/:"
echo "  - http://localhost:9870/explorer.html#/instacart/raw/order_products__prior (click the file: block IDs + datanodes)"
echo "  - http://localhost:9870/dfshealth.html#tab-datanode (2 live datanodes)"
echo "  - http://localhost:8088/cluster/apps (the cp422-blocksize jobs)"
echo "  - this terminal output"
