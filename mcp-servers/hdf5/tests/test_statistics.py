"""Statistics on real HDF5 datasets: sampling coverage and weighted aggregation."""

import h5py

from hdf5_mcp.statistics import compute_dataset_stats, format_statistics


STATS = ["mean", "min", "max", "sum", "count"]


def write_data(path):
    with h5py.File(path, "w") as file:
        # Real 534 MiB logical dataset, without allocating 534 MiB in a test.
        file.create_dataset("large", shape=(70_000_000,), dtype="f8", fillvalue=1)
        file.create_dataset("small", data=[2.0, 4.0])
        file.create_dataset("single", data=[9.0])


def test_large_sample_reports_its_coverage(tmp_path):
    path = tmp_path / "stats.h5"
    write_data(path)
    with h5py.File(path, "r") as file:
        large = compute_dataset_stats(file, "large", STATS)
        small = compute_dataset_stats(file, "small", STATS)
    assert large["sampled"]
    assert large["elements_processed"] == large["count"] == 700_000
    assert large["total_elements"] == 70_000_000
    assert large["sum"] == 700_000 and large["mean"] == 1
    assert not small["sampled"]
    assert small["sum"] == 6.0 and small["mean"] == 3.0
    assert small["min"] == 2.0 and small["max"] == 4.0
    summary = format_statistics({"large": large, "small": small}, STATS)
    assert "700,000 of 70,000,000" in summary
    assert "Total sum:" not in summary and "Global max:" not in summary


def test_full_data_aggregation_weights_mean_even_without_count_requested(tmp_path):
    path = tmp_path / "stats.h5"
    write_data(path)
    with h5py.File(path, "r") as file:
        results = {
            name: compute_dataset_stats(file, name, ["mean"])
            for name in ["small", "single"]
        }
    summary = format_statistics(results, ["mean"])
    assert "Overall mean: 5.000000" in summary  # (2 + 4 + 9) / 3
