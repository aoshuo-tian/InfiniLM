"""Generate the gfx936 NineToothed RMSNorm + indexed AdaLN AOT sources."""

import argparse
import os
from pathlib import Path
import re
import subprocess

import ninetoothed as nt
from ninetoothed import language as ntl
from triton.runtime import driver


def arrange(output, x, indices, weight, scale, shift, eps):
    output = output.tile((1, 8192))
    rows = indices.tile((1,)).unsqueeze(1).expand(output.shape)
    gamma = weight.tile((8192,)).unsqueeze(0).expand(output.shape)
    scale = scale.flatten().tile((1,)).unsqueeze(1).expand(output.shape)
    shift = shift.flatten().tile((1,)).unsqueeze(1).expand(output.shape)
    return output, x.tile((1, 8192)), rows, gamma, scale, shift, eps


def rmsnorm_adaln(output, x, indices, weight, scale, shift, eps):
    row = ntl.expand_dims(output.offsets(0), 1)
    feature = ntl.expand_dims(output.offsets(1), 0)
    valid_row = row < indices.source.shape[0]
    index = ntl.load(indices.source.data_ptr() + row, mask=valid_row, other=0)
    valid = valid_row & (index >= 0) & (index < scale.source.shape[0]) & (feature < 5376)
    index = ntl.cast(ntl.where(valid, index, 0), ntl.int32)
    scale_value = ntl.load(scale.source.data_ptr() + index * scale.source.stride(0) + feature,
                           mask=valid, other=0)
    shift_value = ntl.load(shift.source.data_ptr() + index * shift.source.stride(0) + feature,
                           mask=valid, other=0)

    # Preserve the 256-lane reduction and the intermediate BF16 rounding.
    values = ntl.cast(x, ntl.float32)
    chunks = ntl.reshape(values, (32, 256))
    partial = ntl.zeros((1, 256), dtype=ntl.float32)
    for chunk in range(21):
        tile = ntl.gather(chunks, ntl.full((1, 256), chunk, ntl.int32), axis=0)
        partial = ntl.fma(tile, tile, partial)
    left, right = ntl.split(ntl.trans(ntl.reshape(partial, (2, 128))))
    partial = left + right
    left, right = ntl.split(ntl.trans(ntl.reshape(partial, (2, 64))))
    partial = left + right
    left, right = ntl.split(ntl.trans(ntl.reshape(partial, (2, 32))))
    partial = left + right
    left, right = ntl.split(ntl.trans(ntl.reshape(partial, (2, 16))))
    partial = left + right
    left, right = ntl.split(ntl.trans(ntl.reshape(partial, (2, 8))))
    partial = left + right
    left, right = ntl.split(ntl.trans(ntl.reshape(partial, (2, 4))))
    partial = left + right
    left, right = ntl.split(ntl.trans(ntl.reshape(partial, (2, 2))))
    partial = left + right
    mean_square = ntl.sum(partial) * (1.0 / 5376.0)
    inverse_rms = ntl.rsqrt(mean_square + eps)
    norm = ntl.cast(values * inverse_rms * ntl.cast(weight, ntl.float32), ntl.bfloat16)
    normalized = ntl.cast(norm, ntl.float32)
    product = ntl.cast(normalized * ntl.cast(scale_value, ntl.float32), ntl.bfloat16)
    summed = ntl.cast(normalized + ntl.cast(product, ntl.float32), ntl.bfloat16)
    output = ntl.where(valid, ntl.cast(summed, ntl.float32) + ntl.cast(shift_value, ntl.float32), 0)


def build(output_dir):
    target = driver.active.get_current_target()
    if (target.backend, target.arch, target.warp_size) != ("hip", "gfx936", 64):
        raise RuntimeError(f"Unexpected target {target}")
    os.environ["NINETOOTHED_AOT_VARIANTS"] = "inner32"
    os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"
    name = "h3_indexed_rmsnorm_adaln"
    tensors = tuple(nt.Tensor(rank, dtype=dtype) for rank, dtype in (
        (2, nt.bfloat16), (2, nt.bfloat16), (1, nt.int64), (1, nt.bfloat16),
        (2, nt.bfloat16), (2, nt.bfloat16), (0, nt.float32),
    ))
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        nt.make(arrange, rmsnorm_adaln, tensors, caller="cuda", kernel_name=name,
                output_dir=output_dir, num_warps=4, num_stages=1)
    except subprocess.CalledProcessError as error:
        if not isinstance(error.cmd, (list, tuple)) or "--offload-host-only" not in error.cmd:
            raise
    dispatch = output_dir / f"{name}.cpp"
    header = output_dir / f"{name}.h"
    variants = sorted(output_dir.glob(f"{name}.*.cpp"))
    if not dispatch.is_file() or not header.is_file() or not variants:
        raise RuntimeError("NineToothed did not produce the RMSNorm AdaLN AOT sources")
    for variant in variants:
        symbol = "launch_" + variant.stem.replace(".", "_")
        source = variant.read_text()
        if symbol + "(" not in source:
            source, count = re.subn(
                r'(extern "C" NineToothedResult )launch_\w+\[ctx_id\]\.\w+(?=\()',
                rf'\g<1>{symbol}', source,
            )
            if count != 1:
                raise RuntimeError(f"Unexpected generated launcher in {variant.name}")
            variant.write_text(source)
    for path in (dispatch, header, *variants):
        text = re.sub(r'#include "[^"]*/ninetoothed\.h"', '#include "../../abi/ninetoothed.h"',
                      path.read_text())
        path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output.resolve())
