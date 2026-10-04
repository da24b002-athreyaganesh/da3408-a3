import os
import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    to_timestamp,
    unix_timestamp,
    udf,
)
from pyspark.sql.types import DoubleType


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRIP_PATH = os.path.join(BASE_DIR, "data", "taxi")
ZONE_PATH = os.path.join(BASE_DIR, "data", "zones", "taxi_zone_lookup.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "output", "spark_result")


# ============================================================
# PYTHON UDF
# ============================================================

def calculate_average_speed(distance, duration_seconds):
    """
    Calculate average speed in miles per hour.

    This is intentionally implemented as a Python UDF because
    the assignment requires measuring Python UDF overhead in Spark.
    """
    if distance is None or duration_seconds is None:
        return None

    if duration_seconds <= 0:
        return None

    return float(distance / (duration_seconds / 3600.0))


average_speed_udf = udf(
    calculate_average_speed,
    DoubleType()
)


# ============================================================
# SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("DA3408-Spark-Clean")
    .config("spark.executor.cores", "1")
    .config("spark.executor.memory", "512m")
    .config("spark.cores.max", "2")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

overall_start = time.time()


# ============================================================
# 1. INGESTION
# ============================================================

print("\n" + "=" * 60)
print("[1/5] INGESTION")
print("=" * 60)

ingestion_start = time.time()

trip_files = [
    os.path.join(TRIP_PATH, "yellow_tripdata_2024-01.parquet"),
    os.path.join(TRIP_PATH, "yellow_tripdata_2024-02.parquet"),
    os.path.join(TRIP_PATH, "yellow_tripdata_2024-03.parquet"),
]

for path in trip_files:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing input file: {path}")

if not os.path.exists(ZONE_PATH):
    raise FileNotFoundError(f"Missing zone lookup file: {ZONE_PATH}")

trips = spark.read.parquet(*trip_files)

zones = spark.read.csv(
    ZONE_PATH,
    header=True,
    inferSchema=True
)

print("Trip schema:")
trips.printSchema()

print("\nZone schema:")
zones.printSchema()

ingestion_time = time.time() - ingestion_start

print(
    "\nIngestion completed in:",
    round(ingestion_time, 3),
    "seconds"
)


# ============================================================
# 2. CLEANSING
# ============================================================

print("\n" + "=" * 60)
print("[2/5] CLEANSING")
print("=" * 60)

clean_start = time.time()

required_columns = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "fare_amount",
]

missing_columns = [
    c for c in required_columns
    if c not in trips.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required trip columns: {missing_columns}"
    )

cleaned = (
    trips
    .filter(col("tpep_pickup_datetime").isNotNull())
    .filter(col("tpep_dropoff_datetime").isNotNull())
    .filter(col("PULocationID").isNotNull())
    .filter(col("DOLocationID").isNotNull())
    .filter(col("trip_distance").isNotNull())
    .filter(col("fare_amount").isNotNull())
)

# Format timestamps explicitly.
cleaned = (
    cleaned
    .withColumn(
        "pickup_timestamp",
        to_timestamp(col("tpep_pickup_datetime"))
    )
    .withColumn(
        "dropoff_timestamp",
        to_timestamp(col("tpep_dropoff_datetime"))
    )
)

# Calculate trip duration in seconds.
cleaned = cleaned.withColumn(
    "trip_duration_seconds",
    unix_timestamp(col("dropoff_timestamp"))
    - unix_timestamp(col("pickup_timestamp"))
)

# Keep physically meaningful trip durations.
cleaned = cleaned.filter(
    (col("trip_duration_seconds") > 0)
    & (col("trip_duration_seconds") <= 86400)
)

# Required duplicate removal.
cleaned = cleaned.dropDuplicates()

clean_time = time.time() - clean_start

print(
    "Cleansing transformations constructed in:",
    round(clean_time, 3),
    "seconds"
)


# ============================================================
# 3. HEAVY JOIN
# ============================================================

print("\n" + "=" * 60)
print("[3/5] HEAVY JOIN")
print("=" * 60)

join_start = time.time()

# Rename lookup columns to avoid ambiguity.
pickup_zones = zones.select(
    col("LocationID").alias("PULocationID"),
    col("Borough").alias("pickup_borough"),
    col("Zone").alias("pickup_zone"),
    col("service_zone").alias("pickup_service_zone"),
)

joined = cleaned.join(
    pickup_zones,
    on="PULocationID",
    how="left"
)

join_time = time.time() - join_start

print(
    "Join transformation constructed in:",
    round(join_time, 3),
    "seconds"
)


# ============================================================
# 4. PYTHON UDF
# ============================================================

print("\n" + "=" * 60)
print("[4/5] PYTHON UDF")
print("=" * 60)

udf_start = time.time()

result = joined.withColumn(
    "average_speed_mph",
    average_speed_udf(
        col("trip_distance"),
        col("trip_duration_seconds")
    )
)

# Select a structured output suitable for ML.
result = result.select(
    "PULocationID",
    "DOLocationID",
    "pickup_timestamp",
    "dropoff_timestamp",
    "trip_distance",
    "fare_amount",
    "trip_duration_seconds",
    "pickup_borough",
    "pickup_zone",
    "pickup_service_zone",
    "average_speed_mph",
)

udf_construction_time = time.time() - udf_start

print(
    "Python UDF transformation constructed in:",
    round(udf_construction_time, 3),
    "seconds"
)

print(
    "\nNOTE: Spark transformations are lazy."
    "\nThe actual Python UDF execution occurs when the"
    "\nParquet write below triggers the Spark job."
)


# ============================================================
# 5. EXPORT
# ============================================================

print("\n" + "=" * 60)
print("[5/5] EXPORT")
print("=" * 60)

export_start = time.time()

# Remove an old result so that each benchmark run starts clean.
if os.path.exists(OUTPUT_PATH):
    import shutil
    shutil.rmtree(OUTPUT_PATH)

# This action executes the entire pipeline:
# ingestion -> cleansing -> duplicate removal -> join
# -> Python UDF -> Parquet export.
result.write.mode("overwrite").parquet(OUTPUT_PATH)

export_time = time.time() - export_start

print(
    "Parquet export completed in:",
    round(export_time, 3),
    "seconds"
)


# ============================================================
# FINAL TIMING
# ============================================================

total_time = time.time() - overall_start

print("\n" + "=" * 60)
print("SPARK PIPELINE COMPLETE")
print("=" * 60)

print("Output:", OUTPUT_PATH)
print("Ingestion time:", round(ingestion_time, 3), "seconds")
print("Cleansing setup:", round(clean_time, 3), "seconds")
print("Join setup:", round(join_time, 3), "seconds")
print("UDF setup:", round(udf_construction_time, 3), "seconds")
print("Export/action time:", round(export_time, 3), "seconds")
print("TOTAL WALL-CLOCK TIME:", round(total_time, 3), "seconds")

print(
    "\nIMPORTANT FOR REPORT:"
    "\nThe Export/action time contains the actual execution"
    "\nof the Python UDF because Spark uses lazy evaluation."
    "\nUse the Spark UI (port 4040) to identify the Python UDF"
    "\nstage and measure its actual execution overhead."
)

spark.stop()
