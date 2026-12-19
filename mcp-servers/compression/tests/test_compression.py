import gzip

import pytest

from compression_mcp.capabilities.compression_base import compress_file, decompress_file


@pytest.mark.asyncio
async def test_round_trip_restores_exact_bytes_and_reports_real_sizes(tmp_path):
    payload = b"clio compression round trip\n" * 200
    source = tmp_path / "data.txt"
    source.write_bytes(payload)

    result = await compress_file(str(source))
    gz_path = tmp_path / "data.txt.gz"
    assert result["compressed_file"] == str(gz_path)
    assert result["original_size"] == len(payload) == 5600
    assert result["compressed_size"] == gz_path.stat().st_size
    assert result["compression_ratio"] == round(
        (1 - gz_path.stat().st_size / len(payload)) * 100, 2
    )
    assert result["compression_ratio"] > 90
    assert gzip.decompress(gz_path.read_bytes()) == payload

    source.unlink()
    restored = await decompress_file(str(gz_path))
    assert restored["decompressed_file"] == str(source)
    assert restored["decompressed_size"] == 5600
    assert source.read_bytes() == payload


@pytest.mark.asyncio
async def test_empty_file_reports_zero_ratio(tmp_path):
    source = tmp_path / "empty.txt"
    source.write_bytes(b"")

    result = await compress_file(str(source))

    assert result["original_size"] == 0
    assert result["compression_ratio"] == 0.0
    assert gzip.decompress((tmp_path / "empty.txt.gz").read_bytes()) == b""


@pytest.mark.asyncio
async def test_existing_outputs_are_not_overwritten(tmp_path):
    source = tmp_path / "c.txt"
    source.write_bytes(b"payload\n" * 50)
    await compress_file(str(source))
    compressed = (tmp_path / "c.txt.gz").read_bytes()

    with pytest.raises(FileExistsError):
        await compress_file(str(source))
    assert (tmp_path / "c.txt.gz").read_bytes() == compressed

    source.write_bytes(b"KEEPME")
    with pytest.raises(FileExistsError):
        await decompress_file(str(tmp_path / "c.txt.gz"))
    assert source.read_bytes() == b"KEEPME"


@pytest.mark.asyncio
async def test_failed_decompress_leaves_no_partial_output(tmp_path):
    bad = tmp_path / "notgz.gz"
    bad.write_bytes(b"this is not gzip")

    with pytest.raises(OSError):
        await decompress_file(str(bad))
    assert not (tmp_path / "notgz").exists()
