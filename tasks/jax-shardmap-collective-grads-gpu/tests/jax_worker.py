"""Runs one sharded case with the candidate's JAX, as an unprivileged user.

Started by verifier_lib.run_unprivileged_observation_worker: ``env -i``,
``python -I``, the read-only snapshot of the candidate's ``jax`` package appended
to ``sys.path`` after the standard library and the root-owned site-packages.
It only reports raw arrays; the trusted parent computes the references and
decides pass/fail.
"""

import argparse
import base64
import json
import os
import sys
import traceback

# sm_cases.py sits next to this script in a root-owned directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import sm_cases  # noqa: E402


def decode(spec):
    data = base64.b64decode(spec["b64"])
    return np.frombuffer(data, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()


def encode(value):
    arr = np.array(value, dtype=np.float32, order="C")
    return {"dtype": "<f4", "shape": list(arr.shape),
            "b64": base64.b64encode(arr.astype("<f4").tobytes()).decode("ascii")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with open(args.input) as stream:
        payload = json.load(stream)
    result = {"run_nonce": payload["run_nonce"]}
    try:
        import jax
        result["jax_file"] = getattr(jax, "__file__", None)
        inputs = {k: decode(v) for k, v in payload["inputs"].items()}
        out = sm_cases.run_sharded(payload["case"], inputs, jax)
        result["outputs"] = {k: encode(v) for k, v in out.items()}
    except BaseException as exc:  # report everything; the parent fails closed
        result["error"] = (f"{type(exc).__name__}: {exc}\n"
                           + "".join(traceback.format_exc()[-3000:]))[:6000]
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as stream:
        json.dump(result, stream)


if __name__ == "__main__":
    main()
