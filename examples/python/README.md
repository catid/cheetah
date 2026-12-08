# Cheetah-RS Python Example App

Self-contained Python file-protection and zero-copy throughput demo using the
`cheetah_rs` Python package (zero third-party dependencies).

## Install & Run

From the repository root:

```bash
pip install .
python3 examples/python/file_protect.py demo
```

## Protect, Corrupt, Verify, and Self-Heal a Real File

```bash
# Encode any file into 16 data + 4 parity shards
python3 examples/python/file_protect.py encode README.md /tmp/shards -k 16 -r 4

# Verify intact shards
python3 examples/python/file_protect.py verify /tmp/shards

# Delete 1 shard and silently corrupt 1 shard (2*1 + 1 = 3 <= 4), then self-heal:
rm /tmp/shards/data_000000.bin
python3 -c 'p="/tmp/shards/data_000003.bin"; b=bytearray(open(p,"rb").read()); b[0]^=0xFF; open(p,"wb").write(b)'
python3 examples/python/file_protect.py verify /tmp/shards || true
python3 examples/python/file_protect.py heal /tmp/shards /tmp/README.restored.md
cmp README.md /tmp/README.restored.md && echo "Bit-exact match!"
```
