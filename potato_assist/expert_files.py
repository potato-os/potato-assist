"""Files of mixture-of-experts models that are larger than the RAM and stay on the SSD (Inkling 2 Mini Potato Ternary).

  expert_files.py control8 FILE         store the f32 loop control matrices as Q8_0_R8, in place

The engine memory-maps the file: Linux keeps the parts in use in free RAM and gives that RAM back to Home Assistant
when something else needs it. The engine reads the most used experts when it starts (inkling2_heat.json) and missing
ones as soon as the router chose them. Nothing is locked.
"""

import os
import re
import struct
import sys

GGML_F32, GGML_Q8_0_R8 = 0, 208
FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
CONTROL = re.compile(r"\.loop_[a-z]+_ctrl_[a-z]+\.weight$")


def read_header(f):
    """(tensors sorted by position, alignment, start of the data); a tensor is
    [name, dimensions, type, position in the data, place of its type field in the header]."""
    def u32():
        return struct.unpack("<I", f.read(4))[0]

    def u64():
        return struct.unpack("<Q", f.read(8))[0]

    def skip(kind):
        if kind == 8:
            f.seek(u64(), 1)
        elif kind == 9:
            item, n = u32(), u64()
            if item in (8, 9):
                for _ in range(n):
                    skip(item)
            else:
                f.seek(n * FIXED[item], 1)
        else:
            return f.read(FIXED[kind])

    if f.read(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    u32()
    n_tensors, n_keys, align = u64(), u64(), 32
    for _ in range(n_keys):
        key = f.read(u64())
        value = skip(u32())
        if key == b"general.alignment":
            align = struct.unpack("<I", value)[0]
    tensors = []
    for _ in range(n_tensors):
        name = f.read(u64()).decode()
        dims = [u64() for _ in range(u32())]
        tensors.append([name, dims, u32(), u64(), f.tell() - 12])
    return sorted(tensors, key=lambda t: t[3]), align, -(-f.tell() // align) * align


def q8_0_r8(x):
    """Rows of floats -> Q8_0 in groups of 8 rows, 4 inputs of each row next to each other."""
    import numpy as np
    rows, n = x.shape
    blocks = x.reshape(rows, n // 32, 32)
    scale = np.abs(blocks).max(-1) / np.float32(127)
    inverse = np.where(scale > 0, 1 / np.where(scale > 0, scale, 1), 0).astype(np.float32)
    scaled = blocks * inverse[..., None]
    quants = (np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)).astype(np.int8)
    quants = quants.reshape(rows // 8, 8, n // 32, 8, 4).transpose(0, 2, 3, 1, 4).reshape(rows // 8, n // 32, 256)
    half = scale.astype(np.float16).reshape(rows // 8, 8, n // 32).transpose(0, 2, 1)
    out = np.empty((rows // 8, n // 32, 272), np.uint8)
    out[..., :16] = np.ascontiguousarray(half).view(np.uint8).reshape(rows // 8, n // 32, 16)
    out[..., 16:] = quants.view(np.uint8)
    return out.tobytes()


def control8(path):
    """The loop control matrices as 8 bit: 79 MiB less to read per token. Every tensor moves towards the start of the
    file, never past data that was not read yet, so this needs no second copy. Not restartable: use it on a temporary file."""
    import numpy as np
    with open(path, "r+b") as f:
        tensors, align, base = read_header(f)
        f.seek(0)
        head = bytearray(f.read(base))
        size = f.seek(0, 2)
        ends = [t[3] for t in tensors[1:]] + [size - base]
        at = changed = 0
        for (name, dims, kind, pos, field), end in zip(tensors, ends):
            f.seek(base + at)
            f.write(b"\0" * (-at % align))
            at += -at % align
            struct.pack_into("<Q", head, field + 4, at)
            if kind == GGML_F32 and CONTROL.search(name) and dims[0] % 32 == 0 and dims[1] % 8 == 0:
                f.seek(base + pos)
                data = q8_0_r8(np.frombuffer(f.read(4 * dims[0] * dims[1]), np.float32).reshape(dims[1], dims[0]))
                struct.pack_into("<I", head, field, GGML_Q8_0_R8)
                f.seek(base + at)
                f.write(data)
                at += len(data)
                changed += 1
                continue
            while pos < end:
                f.seek(base + pos)
                data = f.read(min(end - pos, 16 << 20))
                f.seek(base + at)
                f.write(data)
                pos += len(data)
                at += len(data)
        f.truncate(base + at)
        f.seek(0)
        f.write(head)
        f.flush()
        os.fsync(f.fileno())
    print(f"{changed} control matrices to 8 bit, {(size - base - at) >> 20} MiB smaller")


if __name__ == "__main__":
    {"control8": control8}[sys.argv[1]](*sys.argv[2:])
