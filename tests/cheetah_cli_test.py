#!/usr/bin/env python3
"""Comprehensive end-to-end & hostile-input test suite for the `cheetah` CLI."""

import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys
import tempfile

EMU_PREFIX = []
CLI_EXE = ""


def run(cmd, *, timeout=60, cwd=None):
    full_cmd = list(EMU_PREFIX) + list(cmd) if (EMU_PREFIX and cmd and cmd[0] == CLI_EXE) else list(cmd)
    return subprocess.run(full_cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main():
    global EMU_PREFIX, CLI_EXE
    if len(sys.argv) < 2:
        sys.exit("Usage: cheetah_cli_test.py [emulator args ...] <path-to-cheetah-binary>")
    exe = os.path.abspath(sys.argv[-1])
    assert os.path.isfile(exe), f"CLI binary not found: {exe}"
    CLI_EXE = exe
    if len(sys.argv) > 2:
        EMU_PREFIX = [a for a in sys.argv[1:-1] if a]
    elif os.environ.get("CHEETAH_CLI_EMULATOR"):
        EMU_PREFIX = shlex.split(os.environ["CHEETAH_CLI_EMULATOR"])
    else:
        EMU_PREFIX = []

    # 1. --version, --help, info (--json)
    r = run([exe, "--version"])
    assert r.returncode == 0 and r.stdout.startswith("cheetah 3.1.0 "), r.stdout + r.stderr

    r = run([exe, "--help"])
    assert r.returncode == 0 and "selftest" in r.stdout

    r = run([exe, "info", "--json"])
    assert r.returncode == 0, r.stderr
    info = json.loads(r.stdout)
    assert info["version"] == "3.1.0" and info["api_version"] == 2 and info["has_shard_ec"] is True
    assert "SCALAR" in info["supported_isas"]

    r = run([exe, "info", "-k", "10", "-r", "4", "-s", "4096", "--json"])
    assert r.returncode == 0, r.stderr
    pinfo = json.loads(r.stdout)["plan"]
    assert pinfo["resolved_engine"] == "DIRECT"
    assert pinfo["verify_supported"] is True and pinfo["verify_workspace_bytes"] == 0
    assert pinfo["correct_supported"] is True and pinfo["max_unknown_errors"] == 2

    # DIRECT GF16 zero-workspace verify support (native 260+20 and portable/scalar 2000+4)
    for extra_args in (
        ["-k", "260", "-r", "20", "-s", "1024", "--engine", "direct"],
        ["-k", "2000", "-r", "4", "-s", "1024", "--engine", "direct", "--isa", "scalar"],
    ):
        r = run([exe, "info"] + extra_args + ["--json"])
        assert r.returncode == 0, r.stderr
        pi = json.loads(r.stdout)["plan"]
        assert pi["resolved_engine"] == "DIRECT", pi
        assert pi["verify_supported"] is True and pi["verify_workspace_bytes"] == 0, pi

    # 2. selftest (verifies DIRECT GF16 260+20, GF256_LCH, TOWER_LCH16 + Shard-EC!)
    r = run([exe, "selftest", "--json"], timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    st = json.loads(r.stdout)
    assert st["status"] == "pass"
    names = {c["name"] for c in st["checks"]}
    assert "DIRECT_GF16_260+20" in names and "TOWER_LCH16_300+64" in names

    # Unknown engine / ISA names must be rejected cleanly by CLI argument parsing;
    # "avx512" must be recognized as CHEETAH_ISA_AVX512 (distinct from "avx512_gfni").
    for bad_eng in ("invalid_engine", "unknown", "bogus"):
        rb = run([exe, "info", "-k", "10", "-r", "4", "-s", "64", "--engine", bad_eng])
        assert rb.returncode != 0, f"expected CLI rejection for --engine {bad_eng}"
    rb = run([exe, "info", "-k", "10", "-r", "4", "-s", "64", "--isa", "bogus_isa"])
    assert rb.returncode != 0 and "unknown --isa" in rb.stderr, rb.stderr
    r_help = run([exe, "info", "--help"])
    assert r_help.returncode == 0 and "avx512," in r_help.stdout and "avx512_gfni" in r_help.stdout, r_help.stdout
    for cli_isa, canon_isa in (("avx512", "AVX512"), ("avx512_gfni", "AVX512_GFNI")):
        r_isa = run([exe, "info", "-k", "10", "-r", "4", "-s", "64", "--isa", cli_isa, "--json"])
        if canon_isa in info["supported_isas"]:
            assert r_isa.returncode == 0, r_isa.stderr
            assert json.loads(r_isa.stdout)["plan"]["resolved_isa"] == canon_isa, r_isa.stdout
        else:
            assert r_isa.returncode == 1, f"expected rc=1 for unsupported --isa {cli_isa}, got {r_isa.returncode}"
            assert "unknown --isa" not in r_isa.stderr, r_isa.stderr
            assert "CHEETAH_PLATFORM_UNSUPPORTED" in r_isa.stderr, r_isa.stderr

    # 3. bench (human, --json, --csv, strict error bounds, --max-mem-mb cap)
    r = run([exe, "bench", "-k", "10", "-r", "4", "-s", "4096", "--iters", "3", "--warmup", "1", "--json"])
    assert r.returncode == 0, r.stderr
    bjson = json.loads(r.stdout)
    ops = {row["op"] for row in bjson["results"]}
    assert {"encode", "decode", "verify", "correct_clean", "locate", "correct"}.issubset(ops)

    r = run([exe, "bench", "-k", "10", "-r", "4", "-s", "4096", "--iters", "2", "--warmup", "0", "--csv"])
    assert r.returncode == 0 and "median_ms" in r.stdout
    for c4_args in (
        ["bench", "-k", "10", "-r", "4", "-s", "923", "--iters", "2", "--warmup", "0"],
        ["bench", "-k", "260", "-r", "20", "-s", "66", "--iters", "2", "--warmup", "0"],
        ["bench", "-k", "256", "-r", "4", "-s", "68", "--engine", "philch32", "--iters", "2", "--warmup", "0"],
    ):
        rc4 = run([exe] + c4_args)
        assert rc4.returncode == 0, rc4.stderr

    # Verify explicit CHEETAH_INVALID_SIZE diagnostic on granularity-incompatible shard sizes
    for bad_sz in (
        ["bench", "-k", "260", "-r", "20", "-s", "63"],
        ["bench", "-k", "256", "-r", "4", "-s", "66", "--engine", "philch32"],
        ["bench", "-k", "70000", "-r", "4", "-s", "66"],
    ):
        rsz = run([exe] + bad_sz)
        assert rsz.returncode == 1 and "CHEETAH_INVALID_SIZE" in rsz.stderr, (
            f"Expected CHEETAH_INVALID_SIZE for {bad_sz}, got rc={rsz.returncode}: {rsz.stderr}"
        )

    # Strict validation: reject out-of-radius -e, invalid --erasures, invalid ints, tiny --max-mem-mb
    for bad in [
        ["bench", "-k", "0", "-r", "1"],
        ["bench", "-k", "-1", "-r", "1"],
        ["bench", "-k", "10abc", "-r", "1"],
        ["bench", "-k", "260", "-r", "20", "-s", "63"],
        ["bench", "-k", "70000", "-r", "4", "-s", "66"],
        ["bench", "-k", "10", "-r", "4", "-s", "0"],
        ["bench", "-k", "10", "-r", "4", "-e", "3"],  # 2*3 = 6 > 4
        ["bench", "-k", "10", "-r", "4", "--mode", "decode", "--erasures", "0"],
        ["bench", "-k", "10", "-r", "4", "--mode", "decode", "--erasures", "5"],
        ["bench", "-k", "4", "-r", "10", "--mode", "all", "--erasures", "6"],
        ["bench", "-k", "10", "-r", "4", "--mode", "all", "--erasures", "0"],
        ["bench", "-k", "10", "-r", "0", "--mode", "all", "--erasures", "1"],
        ["bench", "-k", "10", "-r", "0", "--mode", "all", "-e", "1"],
        ["bench", "-k", "100", "-r", "50", "-s", "65536", "--max-mem-mb", "1"],
        ["bench", "-k", "1024", "-r", "1024", "-s", "64", "--engine", "direct", "--isa", "scalar", "--max-mem-mb", "3"],
        ["bench", "-k", "16300", "-r", "0", "-s", "64", "--max-mem-mb", "1"],
    ]:
        r = run([exe] + bad)
        assert r.returncode == 1, f"Expected rc=1 for {bad}, got {r.returncode}: {r.stdout}"

    with tempfile.TemporaryDirectory(prefix="cheetah_cli_test_") as td:
        # 4. 0-byte file round-trip + R=0 stripe verify
        empty_in = os.path.join(td, "empty.bin")
        open(empty_in, "wb").close()
        empty_stripe = os.path.join(td, "empty_stripe")
        r = run([exe, "encode", "-k", "4", "-r", "2", empty_in, "-o", empty_stripe])
        assert r.returncode == 0, r.stderr
        assert run([exe, "verify", empty_stripe]).returncode == 0
        os.remove(os.path.join(empty_stripe, "data_000000.bin"))
        empty_out = os.path.join(td, "empty_out.bin")
        assert run([exe, "decode", empty_stripe, "-o", empty_out]).returncode == 0
        assert os.path.getsize(empty_out) == 0

        r0_stripe = os.path.join(td, "r0_stripe")
        assert run([exe, "encode", "-k", "4", "-r", "0", empty_in, "-o", r0_stripe]).returncode == 0
        assert run([exe, "verify", r0_stripe, "--json"]).returncode == 0

        # Direct GF16 zero-workspace verify execution check (clean -> rc=0, terminal-byte corrupt -> rc=2)
        gf16_in = os.path.join(td, "gf16_in.bin")
        with open(gf16_in, "wb") as f16:
            f16.write(bytes((i * 73 + 19) & 0xFF for i in range(260 * 66)))
        gf16_stripe = os.path.join(td, "gf16_zero_ws_stripe")
        r16 = run([exe, "encode", "-k", "260", "-r", "4", "-s", "66", "--engine", "direct", gf16_in, "-o", gf16_stripe])
        assert r16.returncode == 0, r16.stderr
        assert run([exe, "verify", gf16_stripe]).returncode == 0
        p16_last = os.path.join(gf16_stripe, "parity_000003.bin")
        raw_p16 = bytearray(open(p16_last, "rb").read())
        raw_p16[-1] ^= 0x80
        open(p16_last, "wb").write(raw_p16)
        assert run([exe, "verify", gf16_stripe]).returncode == 2

        # 5. Real file round-trip: encode -> verify -> corrupt -> locate -> correct -> decode
        sample = os.path.join(td, "sample.bin")
        payload = bytes((i * 173 + 29) & 0xFF for i in range(50001))
        with open(sample, "wb") as f:
            f.write(payload)

        stripe = os.path.join(td, "stripe")
        r = run([exe, "encode", "-k", "10", "-r", "4", sample, "-o", stripe, "--json"])
        assert r.returncode == 0, r.stderr
        enc_j = json.loads(r.stdout)
        assert enc_j["original_file_bytes"] == len(payload)

        # Dirty out_dir guard + atomic no-clobber: re-encode without --force MUST fail; with --force cleans stale shards!
        r = run([exe, "encode", "-k", "4", "-r", "2", empty_in, "-o", stripe])
        assert r.returncode == 1
        assert os.path.isfile(os.path.join(stripe, "data_000009.bin"))  # untouched!

        # Nested newly created directory (tests recursive parent-dir fsync on creation)
        nested_dir = os.path.join(td, "nested_a", "nested_b")
        assert run([exe, "encode", "-k", "2", "-r", "1", empty_in, "-o", nested_dir]).returncode == 0
        assert run([exe, "verify", nested_dir]).returncode == 0
        # Existing non-empty directory with single stale shard refuses no-clobber without --force
        r = run([exe, "encode", "-k", "2", "-r", "1", sample, "-o", nested_dir])
        assert r.returncode == 1
        # Forced retry after manifest already removed (durability barrier path)
        os.remove(os.path.join(nested_dir, "cheetah_stripe.json"))
        assert run([exe, "encode", "-k", "2", "-r", "1", "--force", sample, "-o", nested_dir]).returncode == 0
        assert run([exe, "verify", nested_dir]).returncode == 0
        # POSIX symlink + `..` output directory creation resolves real parent for sync
        if os.name == "posix":
            vault_sub = os.path.join(td, "vault", "sub")
            work_dir = os.path.join(td, "work")
            os.makedirs(vault_sub)
            os.makedirs(work_dir)
            os.symlink(vault_sub, os.path.join(work_dir, "alias"))
            sym_out = os.path.join(work_dir, "alias", "..", "sym_stripe")
            assert run([exe, "encode", "-k", "2", "-r", "1", empty_in, "-o", sym_out]).returncode == 0
            assert os.path.isfile(os.path.join(td, "vault", "sym_stripe", "cheetah_stripe.json"))
            assert run([exe, "verify", os.path.join(td, "vault", "sym_stripe")]).returncode == 0

        dirty_test = os.path.join(td, "dirty_force")
        assert run([exe, "encode", "-k", "6", "-r", "3", sample, "-o", dirty_test]).returncode == 0
        assert os.path.isfile(os.path.join(dirty_test, "data_000005.bin"))
        assert run([exe, "encode", "-k", "4", "-r", "2", "--force", empty_in, "-o", dirty_test]).returncode == 0
        assert not os.path.exists(os.path.join(dirty_test, "data_000005.bin"))
        assert not os.path.exists(os.path.join(dirty_test, "parity_000002.bin"))
        assert run([exe, "verify", dirty_test]).returncode == 0

        # Self-destructive -o inside stripe_dir MUST be rejected (including relative missing basename in cwd=stripe_dir)!
        r = run([exe, "decode", stripe, "-o", os.path.join(stripe, "cheetah_stripe.json")])
        assert r.returncode == 1
        r = run([exe, "correct", stripe, "-o", os.path.join(stripe, "data_000000.bin")])
        assert r.returncode == 1
        cwd_stripe = os.path.join(td, "cwd_collision")
        assert run([exe, "encode", "-k", "4", "-r", "2", sample, "-o", cwd_stripe]).returncode == 0
        os.remove(os.path.join(cwd_stripe, "data_000000.bin"))
        r = run([exe, "decode", ".", "-o", "data_000000.bin"], cwd=cwd_stripe)
        assert r.returncode == 1 and not os.path.exists(os.path.join(cwd_stripe, "data_000000.bin"))
        r = run([exe, "correct", ".", "-o", "data_000000.bin"], cwd=cwd_stripe)
        assert r.returncode == 1

        # 6. Codeword-collision integrity check:
        #    Encode 4+1 RAID-5, flip bit 0 of BOTH data_000000 and parity_000000 -> valid RS codeword,
        #    invalid payload FNV-1a64! verify MUST exit 2 (NOT 0), locate MUST exit 3 (NOT 0)!
        r5_stripe = os.path.join(td, "r5_collision")
        assert run([exe, "encode", "-k", "4", "-r", "1", sample, "-o", r5_stripe]).returncode == 0
        for fname in ("data_000000.bin", "parity_000000.bin"):
            p = os.path.join(r5_stripe, fname)
            b = bytearray(open(p, "rb").read())
            b[0] ^= 0x01
            open(p, "wb").write(b)
        r = run([exe, "verify", r5_stripe, "--json"])
        assert r.returncode == 2 and json.loads(r.stdout)["status"] == "corrupted", r.stdout
        r = run([exe, "locate", r5_stripe, "--json"])
        assert r.returncode == 3 and json.loads(r.stdout)["status"] == "uncorrectable", r.stdout
        r = run([exe, "correct", r5_stripe, "--json"])
        assert r.returncode == 3 and json.loads(r.stdout)["mutated_files"] == 0, r.stdout
        r = run([exe, "decode", r5_stripe, "-o", os.path.join(td, "bad_r5.bin"), "--json"])
        assert r.returncode == 3 and json.loads(r.stdout)["status"] == "uncorrectable", r.stdout
        assert not os.path.exists(os.path.join(td, "bad_r5.bin"))

        # 6b. RAID-5 missing parity + corrupted data -> locate MUST exit 3 (uncorrectable), NEVER 2 (located)!
        os.remove(os.path.join(r5_stripe, "parity_000000.bin"))
        r = run([exe, "locate", r5_stripe, "--json"])
        assert r.returncode == 3 and json.loads(r.stdout)["status"] == "uncorrectable", r.stdout

        # 7. Non-zero tail padding check: flip last padding byte in BOTH data_000003 and parity_000000
        r5_pad = os.path.join(td, "r5_pad")
        assert run([exe, "encode", "-k", "4", "-r", "1", sample, "-o", r5_pad]).returncode == 0
        for fname in ("data_000003.bin", "parity_000000.bin"):
            p = os.path.join(r5_pad, fname)
            b = bytearray(open(p, "rb").read())
            b[-1] ^= 0x80
            open(p, "wb").write(b)
        r = run([exe, "verify", r5_pad, "--json"])
        assert r.returncode == 2 and json.loads(r.stdout)["tail_nonzero"] is True, r.stdout

        # 8. --data-only honest reporting when only parity is damaged (0 files written)
        stripe_p_only = os.path.join(td, "stripe_p_only")
        assert run([exe, "encode", "-k", "10", "-r", "4", sample, "-o", stripe_p_only]).returncode == 0
        p0 = os.path.join(stripe_p_only, "parity_000000.bin")
        b = bytearray(open(p0, "rb").read())
        b[0] ^= 0xFF
        open(p0, "wb").write(b)
        r = run([exe, "correct", "--data-only", stripe_p_only, "--json"])
        assert r.returncode == 0, r.stderr
        cj = json.loads(r.stdout)
        assert cj["shards_written"] == 0 and cj["status"] == "data_clean_parity_unmodified", cj

        # 8b. --data-only with BOTH data & parity damaged -> honest "healed_data_only" status!
        d0 = os.path.join(stripe_p_only, "data_000000.bin")
        bd0 = bytearray(open(d0, "rb").read())
        bd0[0] ^= 0x55
        open(d0, "wb").write(bd0)
        r = run([exe, "correct", "--data-only", stripe_p_only, "--json"])
        assert r.returncode == 0, r.stderr
        cj2 = json.loads(r.stdout)
        assert cj2["shards_written"] == 1 and cj2["status"] == "healed_data_only", cj2

        # 9. Beyond-radius atomicity (e=3 > floor(4/2)=2): exit 3, 0 bytes mutated
        stripe_over = os.path.join(td, "stripe_over")
        assert run([exe, "encode", "-k", "10", "-r", "4", sample, "-o", stripe_over]).returncode == 0
        for idx in ("000000", "000001", "000002"):
            p = os.path.join(stripe_over, f"data_{idx}.bin")
            b = bytearray(open(p, "rb").read())
            b[7] ^= 0xAA
            open(p, "wb").write(b)
        before_hashes = {
            fn: sha256_file(os.path.join(stripe_over, fn))
            for fn in sorted(os.listdir(stripe_over))
        }
        r = run([exe, "correct", stripe_over, "--json"])
        assert r.returncode == 3 and json.loads(r.stdout)["mutated_files"] == 0
        after_hashes = {
            fn: sha256_file(os.path.join(stripe_over, fn))
            for fn in sorted(os.listdir(stripe_over))
        }
        assert before_hashes == after_hashes

        # 10. Real self-healing (e=1, s=2) + POSIX 0600 mode preservation + decode (4 missing) + exit 3 (5 missing)
        d2 = os.path.join(stripe, "data_000002.bin")
        if os.name == "posix":
            os.chmod(d2, 0o600)
        b = bytearray(open(d2, "rb").read())
        b[0] ^= 0xFF
        b[-1] ^= 0x01
        open(d2, "wb").write(b)
        assert run([exe, "verify", stripe]).returncode == 2
        os.remove(os.path.join(stripe, "data_000005.bin"))
        os.remove(os.path.join(stripe, "parity_000001.bin"))
        r = run([exe, "locate", stripe, "--json"])
        assert r.returncode == 2
        lj = json.loads(r.stdout)
        assert lj["corrupted_indices"] == [2] and lj["missing_indices"] == [5, 11]

        healed = os.path.join(td, "healed.bin")
        r = run([exe, "correct", stripe, "-o", healed, "--json"])
        assert r.returncode == 0, r.stderr
        assert open(healed, "rb").read() == payload
        if os.name == "posix":
            assert stat.S_IMODE(os.stat(d2).st_mode) == 0o600
        assert run([exe, "verify", stripe]).returncode == 0

        for idx in ("000000", "000001", "000002", "000003"):
            os.remove(os.path.join(stripe, f"data_{idx}.bin"))
        decoded = os.path.join(td, "decoded.bin")
        assert run([exe, "decode", stripe, "-o", decoded]).returncode == 0
        assert open(decoded, "rb").read() == payload

        # 5 missing > R=4 -> decode exits 3!
        os.remove(os.path.join(stripe, "data_000004.bin"))
        r = run([exe, "decode", stripe, "-o", os.path.join(td, "fail_dec.bin"), "--json"])
        assert r.returncode == 3 and json.loads(r.stdout)["result"] == "CHEETAH_NEED_MORE_DATA"

        # 11. POSIX-specific checks: FIFO non-blocking rejection, symlink rejection, -- leading-dash path, /dev/full stdout check
        if os.name == "posix":
            fifo = os.path.join(td, "evil.fifo")
            os.mkfifo(fifo)
            r = run([exe, "encode", "-k", "4", "-r", "2", fifo, "-o", os.path.join(td, "fifo_out")], timeout=5)
            assert r.returncode == 1

            # Leading-dash input file via `--`
            dash_file = os.path.join(td, "-weird.bin")
            open(dash_file, "wb").write(b"hello-cheetah")
            dash_out = os.path.join(td, "dash_stripe")
            r = run([exe, "encode", "-k", "2", "-r", "1", "-o", dash_out, "--", dash_file])
            assert r.returncode == 0, r.stderr
            assert run([exe, "verify", dash_out]).returncode == 0

            # /dev/full stdout write failure MUST exit non-zero!
            if os.path.exists("/dev/full"):
                with open("/dev/full", "wb") as df:
                    full_cmd = list(EMU_PREFIX) + [exe, "info", "--json"]
                    pr = subprocess.run(full_cmd, stdout=df, stderr=subprocess.PIPE)
                    assert pr.returncode != 0, "Expected non-zero exit on /dev/full stdout failure!"

            # Zero-reported-size procfs file MUST be rejected by tail EOF check (never silent empty stripe!)
            # Note: use /proc/version rather than /proc/cpuinfo because qemu-user virtualizes /proc/cpuinfo
            # into a regular non-zero-st_size temporary file while leaving /proc/version as true st_size==0 procfs.
            proc_probe = "/proc/version" if os.path.exists("/proc/version") else "/proc/cpuinfo"
            if os.path.exists(proc_probe) and os.stat(proc_probe).st_size == 0:
                r = run([exe, "encode", "-k", "2", "-r", "1", proc_probe, "-o", os.path.join(td, "proc_out")])
                assert r.returncode == 1, f"Expected rc=1 on {proc_probe}, got {r.returncode}: {r.stdout}"

            # Write+execute-only (non-listable 0300) output directory MUST fail scan (when not root)!
            if hasattr(os, "geteuid") and os.geteuid() != 0:
                nolist_dir = os.path.join(td, "nolist_dir")
                assert run([exe, "encode", "-k", "2", "-r", "1", empty_in, "-o", nolist_dir]).returncode == 0
                os.chmod(nolist_dir, 0o300)
                try:
                    r = run([exe, "encode", "-k", "2", "-r", "1", sample, "-o", nolist_dir])
                    assert r.returncode == 1, f"Expected rc=1 on non-listable dir, got {r.returncode}"
                finally:
                    os.chmod(nolist_dir, 0o700)

        # 12. Valid \uXXXX manifest escape acceptance, embedded-NUL rejection, & bench samples --max-mem-mb cap
        u_stripe = os.path.join(td, "u_stripe")
        assert run([exe, "encode", "-k", "2", "-r", "1", empty_in, "-o", u_stripe]).returncode == 0
        mp = os.path.join(u_stripe, "cheetah_stripe.json")
        orig_mtxt = open(mp, "r", encoding="utf-8").read()
        mtxt = orig_mtxt.replace('"auto"', '"\\u0061uto"')
        open(mp, "w", encoding="utf-8").write(mtxt)
        assert run([exe, "verify", u_stripe]).returncode == 0

        # Embedded NUL (\u0000) in engine / resolved_engine / cheetah_version MUST fail closed (rc == 1)!
        nul_eng = orig_mtxt.replace('"engine": "auto"', '"engine": "direct\\u0000corrupt_suffix"')
        assert nul_eng != orig_mtxt
        open(mp, "w", encoding="utf-8").write(nul_eng)
        r_nul_eng = run([exe, "verify", u_stripe])
        assert r_nul_eng.returncode == 1 and "invalid engine in manifest" in (r_nul_eng.stderr + r_nul_eng.stdout)

        nul_res = orig_mtxt.replace('"resolved_engine": "', '"resolved_engine": "direct\\u0000')
        assert nul_res != orig_mtxt
        open(mp, "w", encoding="utf-8").write(nul_res)
        r_nul_res = run([exe, "verify", u_stripe])
        assert r_nul_res.returncode == 1 and "invalid resolved_engine in manifest" in (r_nul_res.stderr + r_nul_res.stdout)

        nul_ver = orig_mtxt.replace('"cheetah_version": "', '"cheetah_version": "3.1.0\\u0000')
        assert nul_ver != orig_mtxt
        open(mp, "w", encoding="utf-8").write(nul_ver)
        r_nul_ver = run([exe, "verify", u_stripe])
        assert r_nul_ver.returncode == 1 and "invalid cheetah_version in manifest" in (r_nul_ver.stderr + r_nul_ver.stdout)

        # `cheetah bench` --max-mem-mb MUST account for `samples(iters)` (`100,000 * 8 B = 800 KB`):
        # at k=8, r=4, s=32768 (384 KiB stripe), --iters 1 fits inside --max-mem-mb 1 while --iters 100000 exceeds it!
        r_bench_ok = run([exe, "bench", "-k", "8", "-r", "4", "-s", "32768", "--warmup", "0", "--iters", "1", "--max-mem-mb", "1"])
        assert r_bench_ok.returncode == 0, r_bench_ok.stderr
        r_bench_mem = run([exe, "bench", "-k", "8", "-r", "4", "-s", "32768", "--warmup", "0", "--iters", "100000", "--max-mem-mb", "1"])
        assert r_bench_mem.returncode == 1 and "exceeds --max-mem-mb cap" in (r_bench_mem.stderr + r_bench_mem.stdout)

    print("[PASS] cheetah_cli_test: all CLI functional, integrity, atomicity, and hostile-input checks passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
