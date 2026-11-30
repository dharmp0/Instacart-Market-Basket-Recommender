# AI-assisted: drafted with Claude, reviewed and modified by Dharm Patel.
"""Hive tables over the raw data, plus the partitioned curated table (section 3, M1).

Hive runs inside Spark (enableHiveSupport, embedded Derby metastore), so there is no
separate Hive server to start or keep alive. Three layers:

  instacart.<table>_raw        EXTERNAL tables straight over the raw CSV files. Dropping
                               one removes only metastore entries, never the data.
  instacart.<table>            views that cast to the explicit schema and drop the header.
  instacart.order_products_by_dow
                               prior order lines joined with orders, products, aisles and
                               departments, stored as Parquet, partitioned by order_dow.

Every EDA query reads the views or the partitioned table, so it is the same SQL with or
without the cluster.
"""

import time

import pandas as pd

from src import config
from src.benchmarks import timed_runs
from src.schemas import SCHEMAS, load_table
from src.spark_session import hive_enabled

DATABASE = "instacart"
PARTITIONED = DATABASE + ".order_products_by_dow"
PARTITION_LOCATION = config.PATHS.curated + "/order_products_by_dow"
# Per mode, so the default sample run never overwrites the full-data tables the report uses.
EDA_DIR = config.RESULTS_DIR / "eda" / config.RUN_MODE


def hive_format(spark):
    """True when the raw tables can be Hive-format text tables over HDFS table folders.

    A Hive LOCATION must be a folder. On HDFS every table has its own folder, but locally
    all the CSVs sit side by side in data/ or data/sample/, so the fallback registers
    Spark CSV tables over the single files instead (also EXTERNAL, same columns).
    """
    return config.HAS_HDFS and hive_enabled(spark)


def _columns(name, as_strings=False):
    return ",\n  ".join("{} {}".format(field.name, "STRING" if as_strings else field.dataType.simpleString().upper())
                        for field in SCHEMAS[name].fields)


def external_table_ddl(spark, name):
    """CREATE statement for one raw table (printed in the notebook)."""
    raw = "{}.{}_raw".format(DATABASE, name)
    if hive_format(spark):
        if name == "products":
            # Product names contain commas inside quotes ("Three Cheese Ziti, Marinara ..."),
            # which a plain delimited table would split. OpenCSVSerde understands the quotes
            # but returns every column as STRING, so the view casts them. Its default escape
            # character is a backslash, but 120 names write inch marks as 9\""x13\"" (a
            # doubled quote after a literal backslash); escaping with \ splits those rows. An
            # escape character that never occurs (U+0001) leaves "" as the only escape, which
            # reads all 49,688 names exactly as Spark's CSV reader does.
            row_format = ("ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'\n"
                          "WITH SERDEPROPERTIES ('separatorChar'=',', 'quoteChar'='\"', 'escapeChar'='\\u0001')")
            as_strings = True
        else:
            # No quotes in the other five files, so the faster delimited reader is safe; an
            # empty days_since_prior_order (a user's first order) reads as NULL.
            row_format, as_strings = "ROW FORMAT DELIMITED FIELDS TERMINATED BY ','", False
        return ("CREATE EXTERNAL TABLE {raw} (\n  {cols}\n)\n{row_format}\nSTORED AS TEXTFILE\n"
                "LOCATION '{location}'\nTBLPROPERTIES ('skip.header.line.count'='1')").format(
                    raw=raw, cols=_columns(name, as_strings), row_format=row_format,
                    location=config.raw_table_path(name))
    # A table created with an explicit path is EXTERNAL in Spark as well.
    return ("CREATE TABLE {raw} (\n  {cols}\n)\nUSING csv\n"
            "OPTIONS (path '{path}', header 'true', quote '\"', escape '\"')").format(
                raw=raw, cols=_columns(name), path=config.raw_table_path(name))


def view_ddl(name):
    """Typed view over a raw table, without the header line.

    Spark's reader for Hive text tables ignores skip.header.line.count (verified in
    verify_external_tables: every raw table has one extra row), so the header comes back
    as a data row. Its id column is the text "order_id" / "product_id" / ..., which is
    NULL as an INT, so filtering on a valid integer id removes exactly that row. The
    property stays on the tables because Hive itself (beeline, Presto, ...) honours it.
    """
    fields = SCHEMAS[name].fields
    casts = ",\n  ".join("CAST({0} AS {1}) AS {0}".format(f.name, f.dataType.simpleString().upper()) for f in fields)
    return ("CREATE OR REPLACE VIEW {db}.{name} AS\nSELECT\n  {casts}\nFROM {db}.{name}_raw\n"
            "WHERE try_cast({id} AS INT) IS NOT NULL").format(db=DATABASE, name=name, casts=casts, id=fields[0].name)


def create_table(spark, name):
    """(Re)create one raw table and its view. Dropping first keeps reruns and mode switches clean."""
    spark.sql("DROP VIEW IF EXISTS {}.{}".format(DATABASE, name))
    spark.sql("DROP TABLE IF EXISTS {}.{}_raw".format(DATABASE, name))
    spark.sql(external_table_ddl(spark, name))
    spark.sql(view_ddl(name))


def create_external_tables(spark):
    """Create the database, the six EXTERNAL raw tables and their typed views."""
    spark.sql("CREATE DATABASE IF NOT EXISTS {}".format(DATABASE))
    for name in config.TABLES:
        create_table(spark, name)
    return spark.sql("SHOW TABLES IN {}".format(DATABASE))


def verify_external_tables(spark):
    """Row counts of each raw table and view vs the schema-checked DataFrame reader."""
    rows = []
    for name in config.TABLES:
        raw = spark.table("{}.{}_raw".format(DATABASE, name)).count()
        view = spark.table("{}.{}".format(DATABASE, name)).count()
        reader = load_table(spark, name).count()
        rows.append({"table": name, "raw_table_rows": raw, "view_rows": view, "dataframe_rows": reader,
                     "header_rows_in_raw": raw - view, "view_equals_dataframe": view == reader})
    return save_frame(pd.DataFrame(rows), "hive_table_counts")


def hadoop_path(spark, uri):
    """(FileSystem, Path) for an hdfs:// or file:// URI, via the JVM Hadoop API."""
    jvm = spark.sparkContext._jvm
    path = jvm.org.apache.hadoop.fs.Path(uri)
    return path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration()), path


def external_drop_demo(spark, name="departments"):
    """Drop an EXTERNAL table, show its data files survive, then recreate it."""
    location = config.raw_table_path(name)
    fs, path = hadoop_path(spark, location)
    before = fs.getContentSummary(path).getLength()
    spark.sql("DROP VIEW IF EXISTS {}.{}".format(DATABASE, name))
    spark.sql("DROP TABLE {}.{}_raw".format(DATABASE, name))
    tables = [row.tableName for row in spark.sql("SHOW TABLES IN {}".format(DATABASE)).collect()]
    after = fs.getContentSummary(path).getLength() if fs.exists(path) else 0
    create_table(spark, name)
    return {"table": name + "_raw", "in_metastore_after_drop": name + "_raw" in tables,
            "location": location, "bytes_before_drop": before, "bytes_after_drop": after,
            "rows_after_recreate": spark.table("{}.{}".format(DATABASE, name)).count()}


PARTITIONED_SELECT = """SELECT /*+ BROADCAST(p, a, d) */
  op.order_id, o.user_id, o.order_number, o.order_hour_of_day, o.days_since_prior_order,
  op.product_id, op.add_to_cart_order, op.reordered,
  p.aisle_id, p.department_id, a.aisle, d.department,
  o.order_dow
FROM {db}.order_products__prior op
JOIN {db}.orders o ON op.order_id = o.order_id
JOIN {db}.products p ON op.product_id = p.product_id
JOIN {db}.aisles a ON p.aisle_id = a.aisle_id
JOIN {db}.departments d ON p.department_id = d.department_id
DISTRIBUTE BY order_dow""".format(db=DATABASE)


def partitioned_table_ddl():
    # The partition column must come last in the SELECT. DISTRIBUTE BY sends each day to
    # one task, so every order_dow=k folder gets one file instead of one per task (with
    # 8 tasks x 7 days that would be 56 small files: the classic Hive small-files problem).
    # The three dimension tables are tiny (49.7K, 134 and 21 rows), so they are broadcast
    # to every task and only the 32M-row prior table and orders are shuffled.
    return ("CREATE TABLE {table}\nUSING PARQUET\nPARTITIONED BY (order_dow)\nLOCATION '{location}'\nAS\n{select}"
            .format(table=PARTITIONED, location=PARTITION_LOCATION, select=PARTITIONED_SELECT))


def build_partitioned_table(spark):
    """Rebuild instacart.order_products_by_dow; returns the seconds taken."""
    started = time.perf_counter()
    spark.sql("DROP TABLE IF EXISTS {}".format(PARTITIONED))
    # The table is EXTERNAL (it has a LOCATION), so the drop keeps the old files, and
    # CREATE TABLE AS refuses a non-empty location: delete them explicitly.
    fs, path = hadoop_path(spark, PARTITION_LOCATION)
    fs.delete(path, True)
    spark.sql(partitioned_table_ddl())
    return time.perf_counter() - started


def partition_sizes(spark):
    """Files and bytes in each order_dow=k folder of the partitioned table."""
    rows = []
    for row in spark.sql("SHOW PARTITIONS {}".format(PARTITIONED)).collect():
        fs, path = hadoop_path(spark, "{}/{}".format(PARTITION_LOCATION, row.partition))
        summary = fs.getContentSummary(path)
        files = [s for s in fs.listStatus(path) if s.getPath().getName().endswith(".parquet")]
        rows.append({"partition": row.partition, "files": len(files), "bytes": summary.getLength()})
    sizes = pd.DataFrame(rows)
    sizes["share_of_bytes"] = sizes["bytes"] / sizes["bytes"].sum()
    return sizes


def _find_scan(node):
    """Depth-first search of a JVM physical plan for its file scan node.

    With AQE on, the executed plan is wrapped in AdaptiveSparkPlan and split into query
    stages; each stage hides its subtree behind .plan(), not .children().
    """
    if node.getClass().getSimpleName() == "FileSourceScanExec":
        return node
    name = node.getClass().getSimpleName()
    if name == "AdaptiveSparkPlanExec":
        children = [node.executedPlan()]
    elif "QueryStage" in name:
        children = [node.plan()]
    else:
        seq = node.children()
        children = [seq.apply(i) for i in range(seq.size())]
    for child in children:
        found = _find_scan(child)
        if found is not None:
            return found
    return None


def _scan_metrics(df, label):
    """Run df and return what its file scan actually read, from the SQL metrics.

    These are the same numbers the Spark UI's SQL tab shows on the scan node. The job
    description makes the query easy to find there: it replaces "collect at <file:line>"
    in the Description column.
    """
    context = df.sparkSession.sparkContext
    context.setJobDescription("Partition pruning evidence: " + label)
    try:
        df.collect()
    finally:
        context.setJobDescription(None)
    scan = _find_scan(df._jdf.queryExecution().executedPlan())
    metrics = scan.metrics()
    # scanTime is summed over all scan tasks: the total work, not the wall-clock latency.
    return {"partitions_read": metrics.apply("numPartitions").value(),
            "files_read": metrics.apply("numFiles").value(),
            "bytes_read": metrics.apply("filesSize").value(),
            "rows_read": metrics.apply("numOutputRows").value(),
            "scan_time_ms_all_tasks": metrics.apply("scanTime").value()}


PRUNING_QUERY = "SELECT sum(reordered) AS reorders, count(*) AS lines FROM {} {}"


def partition_pruning_evidence(spark, day=0, runs=5):
    """Same aggregate over one day vs all days: plan, data read and timing.

    The day filter is on the partition column, so Spark resolves it against the
    metastore's partition list before reading anything (PartitionFilters in the plan)
    and only opens the order_dow=<day> folder.
    """

    pruned_sql = PRUNING_QUERY.format(PARTITIONED, "WHERE order_dow = {}".format(day))
    full_sql = PRUNING_QUERY.format(PARTITIONED, "")
    plan = spark.sql("EXPLAIN FORMATTED " + pruned_sql).first()[0]
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    (EDA_DIR / "partition_pruning_explain.txt").write_text(pruned_sql + "\n\n" + plan, encoding="utf-8")

    # One untimed pass of each first: the first query in a session pays for JIT and
    # cold HDFS reads, which would otherwise be charged to whichever query runs first.
    spark.sql(pruned_sql).collect()
    spark.sql(full_sql).collect()
    scans = pd.DataFrame([
        dict(query="order_dow = {}".format(day),
             **_scan_metrics(spark.sql(pruned_sql), "WHERE order_dow = {}".format(day))),
        dict(query="all days", **_scan_metrics(spark.sql(full_sql), "all days (no filter)")),
    ])
    scans["share_of_bytes"] = scans["bytes_read"] / scans["bytes_read"].max()

    # Fresh timing file each run (timed_runs appends).
    timing_file = EDA_DIR / "pruning_timing.csv"
    timing_file.unlink(missing_ok=True)
    timing = pd.DataFrame([
        timed_runs("partition_pruning", label, lambda q=sql: spark.sql(q).collect(), runs=runs, output=timing_file)
        for label, sql in (("order_dow = {}".format(day), pruned_sql), ("all days", full_sql))
    ])
    save_frame(scans, "partition_pruning_scan")
    return plan, scans, timing


def save_frame(frame, name):
    """Write a pandas result to results/eda/<mode>/<name>.csv (LF endings) and return it."""
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(EDA_DIR / "{}.csv".format(name), index=False, lineterminator="\n")
    return frame


def save_query(df, name):
    """Collect a (small, aggregated) Spark result to pandas and save it as CSV."""
    return save_frame(df.toPandas(), name)
