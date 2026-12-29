# SPDX-License-Identifier: Apache-2.0
"""Convert a TinyASR language pack into the files that AnySpeechRecognizer's `TinyASRSpeechModel` loads.

Usage:
    uv run python convert.py --pack en-es-it-pt
    uv run python convert.py --pack en-es-it-pt --weights float16

The output directory holds the compiled audio encoder, the weights of the parts that run in Swift, the configuration,
and a conversion record. The encoder has one function for each window length, and the functions share their weights.
With `--weights shipped`, which is the default, the encoder keeps the integer codes and the scales of the pack.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil.passes.graph_pass import AbstractGraphPass
from coremltools.models.utils import _apply_graph_pass

import notices
import pack as packs
import runtime
import tinyasr
from zapformer import Zapformer
from zipformer import Zipformer

DEPLOYMENT_TARGET = ct.target.iOS18
# Smaller constants stay in float16.
MINIMUM_ELEMENTS = 1024


def make_encoder(pack: packs.Pack, frames: int):
    return {"zipformer": Zipformer, "zapformer": Zapformer}[pack.architecture](pack, frames).eval()


class ShippedWeights(AbstractGraphPass):
    """Replaces the float16 constants of an encoder with the codes and scales that they came from.

    A constant is found by its exact values, so a weight that the converter changed stays in float16.
    The tables of relative positions become slices of the longest window's tables, which every window can share.
    """

    def __init__(self, pack: packs.Pack, tables: list[np.ndarray]):
        self.weights = {}
        for name, tensor in pack.tensors.items():
            if tensor.codes is not None and tensor.codes.size >= MINIMUM_ELEMENTS:
                self.weights[tensor.dense().astype(np.float16).tobytes()] = (name, tensor)
        self.tables = [table.astype(np.float16) for table in tables]
        self.replaced: set[str] = set()

    def table(self, value: np.ndarray) -> tuple[np.ndarray, int] | None:
        """The longest table with these values around its center, and the first column of the values in it."""
        for table in self.tables:
            start = (table.shape[-1] - value.shape[-1]) // 2
            if (
                table.shape[:-1] == value.shape[:-1]
                and start > 0
                and np.array_equal(table[..., start : start + value.shape[-1]], value)
            ):
                return table, start
        return None

    def apply(self, prog) -> None:
        for function in prog.functions.values():
            for operation in list(function.operations):
                value = operation.outputs[0].val if operation.op_type == "const" else None
                if not isinstance(value, np.ndarray) or value.size < MINIMUM_ELEMENTS:
                    continue
                with function:
                    if replacement := self.replacement(value, operation):
                        function.replace_uses_of_var_after_op(
                            anchor_op=operation, old_var=operation.outputs[0], new_var=replacement, force_replace=True
                        )
                        function.remove_ops([operation])

    def replacement(self, value: np.ndarray, operation):
        if found := self.weights.get(value.astype(np.float16).tobytes()):
            name, tensor = found
            codes, scales = tensor.blocks()
            trailing = (1,) * (value.ndim - 2)
            if scales.shape[1] > 1 and trailing:
                raise ValueError(f"{name} has several scales for each row of a convolution.")
            self.replaced.add(name)
            return mb.constexpr_blockwise_shift_scale(
                data=codes.reshape(value.shape).astype(types.np_int4_dtype if tensor.bits == 4 else np.int8),
                scale=scales.astype(np.float16).reshape(*scales.shape, *trailing),
                before_op=operation,
                name=f"{operation.name}_shipped",
            )
        if value.ndim == 4 and (found := self.table(value)):
            table, start = found
            return mb.slice_by_index(
                x=mb.const(val=table, before_op=operation, name=f"{operation.name}_table"),
                begin=[0, 0, 0, start],
                end=[*value.shape[:-1], start + value.shape[-1]],
                before_op=operation,
                name=f"{operation.name}_slice",
            )
        return None


def export(pack: packs.Pack, frames: int, longest, weights: str) -> tuple[ct.models.MLModel, set[str]]:
    """The encoder for one window, and the tensors that keep their codes."""
    encoder = make_encoder(pack, frames)
    width = encoder.languages.shape[1]
    example = (torch.zeros(1, 2 * frames + 7, 80), torch.zeros(1, 1, width), torch.ones(1, frames))
    with torch.no_grad():
        traced = torch.jit.trace(encoder, example, check_trace=False)
    model = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[
            ct.TensorType(name=name, shape=tuple(value.shape), dtype=np.float16)
            for name, value in zip(("features", "language", "valid"), example)
        ],
        outputs=[ct.TensorType(name="encoded", dtype=np.float16)],
        minimum_deployment_target=DEPLOYMENT_TARGET,
        # A sum over a whole segment is not exact enough in float16.
        compute_precision=ct.transform.FP16ComputePrecision(op_selector=lambda op: op.op_type != "cumsum"),
        skip_model_load=True,
    )
    if weights == "float16":
        return model, set()
    shipped = ShippedWeights(pack, longest.tables())
    model = _apply_graph_pass(model, shipped, spec_version=model.get_spec().specificationVersion, skip_model_load=True)
    quantized = encoder.used & {name for name, _ in shipped.weights.values()}
    if missing := quantized - shipped.replaced - encoder.folded:
        raise SystemExit(f"error: these tensors lost their codes: {', '.join(sorted(missing))}")
    return model, shipped.replaced


def function_name(frames: int) -> str:
    return f"window_{frames}"


def convert(name: str, pack: packs.Pack, windows: list[int], weights: str, destination: Path) -> int:
    """Writes the compiled encoder, and returns the number of tensors that keep their codes."""
    longest = make_encoder(pack, max(windows))
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        work = Path(directory)
        functions = ct.utils.MultiFunctionDescriptor()
        for frames in windows:
            model, replaced = export(pack, frames, longest, weights)
            path = work / f"{frames}.mlpackage"
            model.short_description = f"TinyASR {name} audio encoder"
            model.author = "AnySpeechRecognizer"
            model.license = tinyasr.attribution(name)
            model.version = "1"
            model.user_defined_metadata["source"] = f"{tinyasr.REPOSITORY}@{tinyasr.REVISION}"
            model.save(str(path))
            functions.add_function(str(path), "main", function_name(frames))
            print(f"Exported the window of {frames} frames")
        functions.default_function_name = function_name(windows[0])
        package = work / f"{Path(tinyasr.ENCODER).stem}.mlpackage"
        ct.utils.save_multifunction(functions, str(package))
        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", str(package), str(work)], check=True, stdout=subprocess.DEVNULL
        )
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(work / tinyasr.ENCODER), str(destination))
    return len(replaced)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pack", choices=tinyasr.PACKS, required=True)
    parser.add_argument("--weights", choices=["shipped", "float16"], default="shipped")
    parser.add_argument("--windows", type=int, nargs="+", default=list(tinyasr.WINDOWS), help="In frames of 20 ms.")
    parser.add_argument("--output-dir", type=Path, help="Default: build/<pack>, or build/<pack>-float16.")
    arguments = parser.parse_args()
    windows = sorted(set(arguments.windows))
    if any(frames < 16 or frames % 16 for frames in windows):
        parser.error("a window must be a multiple of 16 frames")
    started = time.monotonic()
    suffix = "" if arguments.weights == "shipped" else f"-{arguments.weights}"
    output = (arguments.output_dir or tinyasr.BUILD_DIRECTORY / f"{arguments.pack}{suffix}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    tinyasr.CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    source = tinyasr.download(f"{arguments.pack}.tzf")
    detector = tinyasr.download("silero_vad.onnx")
    pack = packs.read(source)
    count = convert(arguments.pack, pack, windows, arguments.weights, output / tinyasr.ENCODER)
    runtime.write(pack, arguments.pack, windows, detector, output)
    notices.write(output)
    record = {
        "pack": arguments.pack,
        "source": {
            "repository": tinyasr.REPOSITORY,
            "revision": tinyasr.REVISION,
            "sha256": {path.name: tinyasr.sha256(path) for path in (source, detector)},
        },
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "tools": tinyasr.environment(),
        "conversion": {
            "architecture": pack.architecture,
            "languages": pack.languages,
            "weights": arguments.weights,
            "shipped_tensors": count,
            "compute_precision": "float16",
            "windows": windows,
            "contract_version": runtime.CONTRACT_VERSION,
            "minimum_deployment_target": "iOS18 (macOS 15)",
        },
        "license": tinyasr.LICENSE,
        "attribution": tinyasr.attribution(arguments.pack),
        "files": tinyasr.tree_files(output),
    }
    tinyasr.write_json(output / tinyasr.CONVERSION, record)
    size = sum(entry["size"] for entry in record["files"])
    print(f"Wrote {output}: {size / 1e6:.1f} MB ({time.monotonic() - started:.0f} s)")


if __name__ == "__main__":
    main()
