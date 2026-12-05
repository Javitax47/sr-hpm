from pathlib import Path

from srhpm import platform as plat
from types import SimpleNamespace

from srhpm.requant import mix, plan


def test_detect_returns_a_usable_host():
    h = plat.detect()
    assert h.os in ("windows", "linux", "darwin")
    assert h.ram_gib > 0 and h.cores >= 1
    assert h.vram_free_gib >= 0
    assert isinstance(h.large_pages, bool) and h.large_pages_note
    assert isinstance(h.vnni, bool)


def test_vnni_name_heuristic():
    match = plat._VNNI_NAME.search
    assert match("AMD Ryzen 9 7950X 16-Core Processor")
    assert match("13th Gen Intel(R) Core(TM) i7-13700H")
    assert not match("AMD Ryzen 7 5800H with Radeon Graphics")
    assert not match("Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz")


def test_requant_plan_has_all_steps():
    a = SimpleNamespace(out="out", llama_dir=str(Path.home() / "src/llama.cpp"), source="src_dir", imatrix="im.gguf",
                        recipe="speed", calib="calib.txt")
    steps = plan(a, Path("out/types-speed.txt"))
    names = [Path(s[0]).name if not s[0].endswith("python.exe") else Path(s[1]).name for s in steps]
    assert names[0] == "convert_hf_to_gguf.py"  # safetensors source: converted first
    assert any("quantize" in n for n in names)
    assert sum("--kl-divergence" in s for s in steps) == 1
    a.source = "model-Q8_0.gguf"
    assert Path(plan(a, Path("t.txt"))[0][0]).name.startswith("llama-quantize")  # GGUF source: no conversion


def test_kernel_aware_mix():
    tt = {"blk.3.ffn_up.weight": "IQ3_S", "blk.30.ffn_up.weight": "IQ3_S", "blk.30.attn_qkv.weight": "IQ3_XXS",
          "blk.30.ffn_down.weight": "IQ4_XS", "output.weight": "Q5_K"}
    q = mix(tt, "quality", 20)
    assert q["blk.3.ffn_up.weight"] == "IQ3_S"  # GPU layer: unchanged
    assert q["blk.30.ffn_up.weight"] == "IQ4_XS" and q["blk.30.attn_qkv.weight"] == "IQ4_XS"
    s = mix(tt, "speed", 20)
    assert s["blk.30.ffn_up.weight"] == "Q3_K" and s["blk.30.attn_qkv.weight"] == "IQ4_XS"
    assert s["blk.30.ffn_down.weight"] == "IQ4_XS" and s["output.weight"] == "Q5_K"


def _host(vram=5.0, ram=31.0):
    return SimpleNamespace(vram_free_gib=vram, vram_total_gib=6.0, ram_gib=ram, cores=8, large_pages=False)


def _model(**kw):
    m = {"arch": "x", "bytes": 0, "layer_bytes": {}, "out_bytes": 0, "types": {}, "moe": False, "recurrent": False,
         "dflash": False, "expert_types": set(), "ple": False, "iq3_exp_bytes": 0, "ple_bytes": 0, "ckpt": False}
    m.update(kw)
    return m


def test_split_gguf_shards():
    from srhpm.launch import shards
    assert shards("m.gguf") == ["m.gguf"]
    assert shards("a/M-IQ3-00001-of-00002.gguf") == ["a/M-IQ3-00001-of-00002.gguf", "a/M-IQ3-00002-of-00002.gguf"]


def test_moe_track_plan(monkeypatch):
    import srhpm.launch as L
    gib = 2**30
    moe = _model(bytes=27 * gib, moe=True, ckpt=True, expert_types={"IQ3_XXS"}, iq3_exp_bytes=int(13.6 * gib),
                 ple=True, ple_bytes=int(10.7 * gib))
    monkeypatch.setattr(L, "inspect", lambda p: moe)
    env, args, why = L.plan("m.gguf", None, 32768, _host(), track="moe")
    assert env["SRHPM_IQ3_LUT"] == "1" and env["GGML_OP_OFFLOAD_MIN_BATCH"] == "128" and env["SRHPM_CKPT_TAIL"] == "512"
    assert "-ot" not in args and "-ngl" not in args  # upstream --fit places the experts; an override would turn it off
    for flag in ("-fitt", "--cache-ram", "-ctxcp", "-lzm"):
        assert flag in args
    env, args, why = L.plan("m.gguf", None, 32768, _host(ram=16.0), track="moe")
    assert "SRHPM_IQ3_LUT" not in env and "skipped" in why  # not enough RAM for the copies
    moe["expert_types"] = {"Q4_K"}
    env, _, _ = L.plan("m.gguf", None, 32768, _host(), track="moe")
    assert "SRHPM_IQ3_LUT" not in env  # the table kernels only exist for IQ3 experts


def test_small_hybrid_on_moe_track(monkeypatch):
    import srhpm.launch as L
    monkeypatch.setattr(L, "inspect", lambda p: _model(bytes=2**30, ckpt=True))
    env, args, why = L.plan("m.gguf", None, 8192, _host(), track="moe")
    assert env == {"SRHPM_CKPT_TAIL": "512"} and "-ngl" in args and "fits in VRAM" in why
