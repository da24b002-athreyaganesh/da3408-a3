import os
import time
import json
import shutil

import ray
import ray.data as rd
from ray.data import DataContext


# ============================================================
# RAY DATA MEMORY CONFIGURATION
# ============================================================

context = DataContext.get_current()

# Memory-safe settings for the 3.3 GiB VM.
context.target_max_block_size = 32 * 1024 * 1024
context.target_min_block_size = 4 * 1024 * 1024

# The dataset is much larger than the available Ray object-store memory.
# Use disk-based shuffle for the global deduplication and join.
context.use_disk_based_hash_shuffle = True

# Keep shuffle batches small on the 3.3 GiB VM.
context.shuffle_input_batch_bytes = 8 * 1024 * 1024

# Isolate PyArrow read workers so their memory is not retained by
# workers subsequently executing downstream transformations.
context.isolate_read_workers = True

# Keep shuffle/read parallelism modest for the 3.3 GiB VM.
context.default_hash_shuffle_parallelism = 4
context.min_parallelism = 6
context.read_op_min_num_blocks = 6
context.max_hash_shuffle_aggregators = 1

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

TRIP_PATH = os.path.join(
    BASE_DIR,
    "data",
    "taxi",
)

ZONE_PATH = os.path.join(
    BASE_DIR,
    "data",
    "zones",
    "taxi_zone_lookup.csv",
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "output",
    "ray_result",
)

BENCHMARK_DIR = os.path.join(
    BASE_DIR,
    "benchmarks",
)


# ============================================================
# TIMING HELPER
# ============================================================

def elapsed_seconds(start):
    return round(time.time() - start, 3)


# ============================================================
# TIMESTAMP + DURATION TRANSFORMATION
# ============================================================

def format_timestamps_and_duration(batch):
    """
    Convert pickup/dropoff timestamps and calculate
    trip duration in seconds.

    This is implemented as a Pandas/Ray Data transformation.
    """

    import pandas as pd

    batch = batch.copy()

    pickup = pd.to_datetime(
        batch["tpep_pickup_datetime"],
        errors="coerce",
    )

    dropoff = pd.to_datetime(
        batch["tpep_dropoff_datetime"],
        errors="coerce",
    )

    batch["pickup_timestamp"] = pickup
    batch["dropoff_timestamp"] = dropoff

    duration = (
        dropoff.astype("int64")
        - pickup.astype("int64")
    ) / 1_000_000_000

    # Invalid pandas NaT values can produce very large
    # negative/positive values, so convert those to NaN.
    duration = duration.where(
        pickup.notna() & dropoff.notna()
    )

    batch["trip_duration_seconds"] = duration

    return batch


# ============================================================
# FULL-ROW DEDUPLICATION KEY
# ============================================================

def add_dedup_key(batch):
    """
    Create a deterministic hash from every column.

    Spark equivalent:

        dropDuplicates()

    Ray Data 2.59 does not expose Dataset.distinct(),
    so a complete-row hash is used as the grouping key.
    """

    import pandas as pd

    batch = batch.copy()

    columns = list(batch.columns)

    row_hash = pd.util.hash_pandas_object(
        batch[columns],
        index=False,
    )

    batch["_dedup_key"] = row_hash.astype("uint64")

    return batch


def keep_first_row(batch):
    """
    Keep one row from each duplicate group.

    The grouping operation guarantees that this function
    receives one duplicate group at a time.
    """

    return batch.iloc[[0]]


# ============================================================
# PYTHON-NATIVE AVERAGE SPEED
# ============================================================

def calculate_average_speed(distance, duration_seconds):
    """
    Calculate average speed in miles per hour.

    This is intentionally Python-native because the assignment
    requires a comparison between Spark's Python UDF and
    Ray's Python-native transformation.
    """

    if distance is None or duration_seconds is None:
        return None

    if duration_seconds <= 0:
        return None

    return float(
        distance / (duration_seconds / 3600.0)
    )


def add_average_speed(batch):
    """
    Python-native Ray transformation for average speed.
    """

    batch = batch.copy()

    batch["average_speed_mph"] = [
        calculate_average_speed(
            distance,
            duration,
        )
        for distance, duration in zip(
            batch["trip_distance"],
            batch["trip_duration_seconds"],
        )
    ]

    return batch


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("DA3408 Assignment 3 - RAY DATA CLEAN")
    print("=" * 60)

    # --------------------------------------------------------
    # CONNECT TO RAY
    # --------------------------------------------------------

    print("\nConnecting to Ray cluster...")

    ray.init(address="auto")

    print("Ray cluster connected.")

    print("Cluster resources:")
    print(ray.cluster_resources())

    overall_start = time.time()

    # ========================================================
    # [1/5] INGESTION
    # ========================================================

    print("\n" + "=" * 60)
    print("[1/5] INGESTION")
    print("=" * 60)

    ingestion_start = time.time()

    trip_files = [
        os.path.join(
            TRIP_PATH,
            "yellow_tripdata_2024-01.parquet",
        ),
        os.path.join(
            TRIP_PATH,
            "yellow_tripdata_2024-02.parquet",
        ),
        os.path.join(
            TRIP_PATH,
            "yellow_tripdata_2024-03.parquet",
        ),
    ]

    for path in trip_files:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing input file: {path}"
            )

    if not os.path.exists(ZONE_PATH):
        raise FileNotFoundError(
            f"Missing zone lookup file: {ZONE_PATH}"
        )

    # --------------------------------------------------------
    # IMPORTANT MEMORY SETTINGS
    #
    # num_cpus=1 prevents Ray from launching read tasks
    # without accounting for CPU resources.
    #
    # parallelism=6 keeps the number of generated read blocks
    # reasonable for the 3.3 GiB VM.
    # --------------------------------------------------------

    trips = rd.read_parquet(
        trip_files,
        parallelism=6,
        concurrency=1,
        num_cpus=1,
    )

    zones = rd.read_csv(
        ZONE_PATH,
    )

    ingestion_time = elapsed_seconds(
        ingestion_start
    )

    print(
        "Ingestion completed in:",
        ingestion_time,
        "seconds",
    )

    # ========================================================
    # [2/5] CLEANSING
    # ========================================================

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

    # --------------------------------------------------------
    # Required-column null filtering
    # --------------------------------------------------------

    trips = trips.filter(
        lambda row: (
            row["tpep_pickup_datetime"] is not None
            and row["tpep_dropoff_datetime"] is not None
            and row["PULocationID"] is not None
            and row["DOLocationID"] is not None
            and row["trip_distance"] is not None
            and row["fare_amount"] is not None
        )
    )

    # --------------------------------------------------------
    # Timestamp formatting + duration
    #
    # Small batch size limits the amount of Pandas memory
    # required by an individual Ray task.
    # --------------------------------------------------------

    trips = trips.map_batches(
        format_timestamps_and_duration,
        batch_format="pandas",
        batch_size=1024,
    )

    # --------------------------------------------------------
    # Duration validity
    # --------------------------------------------------------

    trips = trips.filter(
        lambda row: (
            row["trip_duration_seconds"] is not None
            and row["trip_duration_seconds"] > 0
            and row["trip_duration_seconds"] <= 86400
        )
    )

    # --------------------------------------------------------
    # Full-row duplicate removal
    #
    # Spark equivalent:
    #
    #     dropDuplicates()
    #
    # Ray 2.59 Dataset.groupby() supports num_partitions.
    # Two partitions are deliberately used to reduce the
    # amount of memory required by the hash shuffle.
    # --------------------------------------------------------

    trips = trips.map_batches(
        add_dedup_key,
        batch_format="pandas",
        batch_size=1024,
    )

    trips = (
        trips
        .groupby(
            "_dedup_key",
            num_partitions=2,
        )
        .map_groups(
            keep_first_row,
            batch_format="pandas",
        )
        .drop_columns(
            [
                "_dedup_key",
            ]
        )
    )

    clean_time = elapsed_seconds(
        clean_start
    )

    print(
        "Cleansing transformations constructed in:",
        clean_time,
        "seconds",
    )

    # ========================================================
    # [3/5] HEAVY JOIN
    # ========================================================

    print("\n" + "=" * 60)
    print("[3/5] HEAVY JOIN")
    print("=" * 60)

    join_start = time.time()

    pickup_zones = zones.select_columns(
        [
            "LocationID",
            "Borough",
            "Zone",
            "service_zone",
        ]
    )

    pickup_zones = pickup_zones.rename_columns(
        {
            "LocationID": "PULocationID",
            "Borough": "pickup_borough",
            "Zone": "pickup_zone",
            "service_zone": "pickup_service_zone",
        }
    )

    # --------------------------------------------------------
    # Ray 2.59 uses "left_outer" rather than "left".
    # --------------------------------------------------------

    joined = trips.join(
        pickup_zones,
        join_type="left_outer",
        num_partitions=2,
        on=("PULocationID",),
    )

    join_time = elapsed_seconds(
        join_start
    )

    print(
        "Join transformation constructed in:",
        join_time,
        "seconds",
    )

    # ========================================================
    # [4/5] PYTHON-NATIVE TRANSFORMATION
    # ========================================================

    print("\n" + "=" * 60)
    print("[4/5] PYTHON UDF")
    print("=" * 60)

    udf_start = time.time()

    result = joined.map_batches(
        add_average_speed,
        batch_format="pandas",
        batch_size=1024,
    )

    result = result.select_columns(
        [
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
        ]
    )

    udf_construction_time = elapsed_seconds(
        udf_start
    )

    print(
        "Python transformation constructed in:",
        udf_construction_time,
        "seconds",
    )

    # ========================================================
    # [5/5] EXPORT
    # ========================================================

    print("\n" + "=" * 60)
    print("[5/5] EXPORT")
    print("=" * 60)

    export_start = time.time()

    # --------------------------------------------------------
    # Remove previous Ray output.
    # --------------------------------------------------------

    if os.path.exists(OUTPUT_PATH):
        shutil.rmtree(OUTPUT_PATH)

    # --------------------------------------------------------
    # This is the first major ACTION in the pipeline.
    #
    # Ray Data transformations above are lazy. Therefore,
    # actual ingestion, filtering, deduplication, join,
    # Python transformation and writing occur here.
    # --------------------------------------------------------

    result.write_parquet(
        OUTPUT_PATH,
        try_create_dir=True,
    )

    export_time = elapsed_seconds(
        export_start
    )

    overall_time = elapsed_seconds(
        overall_start
    )

    print(
        "\nExport completed in:",
        export_time,
        "seconds",
    )

    print(
        "Total wall-clock time:",
        overall_time,
        "seconds",
    )

    # ========================================================
    # BENCHMARK OUTPUT
    # ========================================================

    os.makedirs(
        BENCHMARK_DIR,
        exist_ok=True,
    )

    benchmark = {
        "framework": "Ray Data",
        "ray_version": ray.__version__,
        "pipeline": {
            "ingestion": ingestion_time,
            "cleansing_construction": clean_time,
            "join_construction": join_time,
            "python_udf_construction": udf_construction_time,
            "export_action": export_time,
            "total_wall_clock": overall_time,
        },
        "configuration": {
            "read_parallelism": 6,
            "read_num_cpus": 1,
            "dedup_num_partitions": 2,
            "join_num_partitions": 2,
            "map_batch_size": 1024,
            "target_max_block_size": 32 * 1024 * 1024,
            "target_min_block_size": 4 * 1024 * 1024,
            "default_hash_shuffle_parallelism": 8,
            "hash_shuffle_reduce_batch_size": 4,
            "max_hash_shuffle_aggregators": 2,
        },
        "output": OUTPUT_PATH,
    }

    benchmark_path = os.path.join(
        BENCHMARK_DIR,
        "ray_benchmark.json",
    )

    with open(
        benchmark_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            benchmark,
            f,
            indent=2,
        )

    print(
        "\nBenchmark written to:",
        benchmark_path,
    )

    print(
        "\nRay pipeline completed successfully."
    )

    print(
        "Output:",
        OUTPUT_PATH,
    )

    # --------------------------------------------------------
    # Do not shut down Ray here.
    #
    # Keeping the cluster alive makes it possible to inspect
    # the Ray Dashboard after the run.
    # --------------------------------------------------------


if __name__ == "__main__":
    main()
