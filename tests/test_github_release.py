"""Tests for packing model directories into release assets."""

from self_derived_skills.github_release import pack_directory, unpack_archive


def test_unpacking_restores_the_directory_under_its_own_name(tmp_path):
    """The ablation runner expects an adapter archive to unpack to <parent>/final_adapter."""
    source = tmp_path / "final_adapter"
    (source / "nested").mkdir(parents=True)
    (source / "adapter_model.safetensors").write_bytes(b"weights")
    (source / "nested" / "config.json").write_text("{}")
    archive = tmp_path / "adapter.tar"

    pack_directory(source, archive)
    unpack_archive(archive, tmp_path / "restored")

    restored = tmp_path / "restored" / "final_adapter"
    assert (restored / "adapter_model.safetensors").read_bytes() == b"weights"
    assert (restored / "nested" / "config.json").read_text() == "{}"
