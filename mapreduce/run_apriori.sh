#!/bin/bash
# Two-stage Hadoop Streaming Apriori on YARN (M2).
# Run inside the namenode:  docker exec -it namenode bash /mapreduce/run_apriori.sh <min_support_count>
set -euo pipefail

MIN_SUPPORT_COUNT=${1:-100}
INPUT=/instacart/curated/transactions.txt
OUT=/instacart/output/apriori
STREAMING_JAR=$(ls "$HADOOP_HOME"/share/hadoop/tools/lib/hadoop-streaming-*.jar | head -n 1)
HERE=$(cd "$(dirname "$0")" && pwd)

# TODO (M2): stage 1 (mapper_items.py + reducer_sum.py) -> $OUT/items
# TODO (M2): getmerge $OUT/items into frequent_items.txt
# TODO (M2): stage 2 (mapper_pairs.py + reducer_sum.py, -files frequent_items.txt) -> $OUT/pairs
echo "run_apriori.sh is not implemented yet (min support $MIN_SUPPORT_COUNT, jar $STREAMING_JAR, dir $HERE)"
