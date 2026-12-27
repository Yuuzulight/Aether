"""Offline tests. Never execute the build, download or Drive cells."""
import ast
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import nbformat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NB = nbformat.read(HERE / "aether_imatrix_quantizer.ipynb", as_version=nbformat.NO_CONVERT)
CODE = [c.source for c in NB.cells if c.cell_type == "code"]


def helpers():
    scope = {}
    for cell in CODE[:2]:
        exec(cell, scope)
    return scope


class Colab(unittest.TestCase):
    def test_notebook(self):
        self.assertEqual(NB.nbformat, 4)
        nbformat.validate(NB)
        self.assertEqual(len(CODE), 5)
        for code in CODE:
            for node in ast.walk(ast.parse(code)):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if node.value.startswith(("from huggingface_hub", "from gguf")):
                        ast.parse(node.value)
        self.assertFalse(any(c.get("outputs") for c in NB.cells))

    def test_source(self):
        def read(path):
            return (ROOT / path).read_text(encoding="utf8")
        h = read("include/aether/format/gguf.hpp")
        layout = read("src/format/gguf.cpp")
        cpu = read("src/quant/formats.cpp")
        loader = read("src/model/transformer.cpp")
        cuda = read("src/backend/cuda_backend.cpp")
        self.assertIn("gguf.tensor_bytes(name)", loader)
        self.assertIn("info->type, true", loader)
        self.assertIn("matvec_gguf_cpu", loader)
        scope = helpers()
        self.assertEqual(scope["FLOATS"], {0, 1, 30})
        self.assertEqual(scope["PRESETS"], {"Q4_K_M": {12,13,14}, "Q5_K_M": {13,14}, "Q6_K": {14}})
        for n, name, size in [(0,"F32",4),(1,"F16",2),(30,"BF16",2),
                              (12,"Q4_K",144),(13,"Q5_K",176),(14,"Q6_K",210)]:
            self.assertRegex(h, rf"\b{name}\s*=\s*{n}\b")
            case = f"case GgmlType::{name}:"
            self.assertIn(case + f" return {{{1 if n in scope['FLOATS'] else 256}, {size}}}", layout)
            self.assertIn(f"case static_cast<uint32_t>(GgmlType::{name})", cuda)
            if n in scope["FLOATS"]:
                self.assertIn(case + " dt = DType::" + name, layout)
                continue
            self.assertIn(f"ggml_type == {n})", cpu)
            self.assertRegex(cuda, rf"ggml_type == {n}\)[^}}]*fn = fn_mv_q{n-8}k_")

    def test_mix(self):
        check = helpers()["check_mix"]
        check({0,12,14},"Q4_K_M")
        for ids, preset in [({12},None), ({0,14},"Q4_K_M"), ({13,20},"Q5_K_M"),
                            ({14,39},"Q6_K"), (set(),None)]:
            with self.assertRaises(ValueError):
                check(ids,preset)

    def test_secrecy_and_split(self):
        generate = helpers()["corpus"]
        clean = generate()
        with patch.dict(os.environ, {"HF_TOKEN":"canary_do_not_emit","HOME":"private_home"}), \
             patch("builtins.open",side_effect=AssertionError), \
             patch("pathlib.Path.open",side_effect=AssertionError):
            self.assertEqual(clean, generate())
        body = "\n".join(clean.values())
        self.assertNotRegex(body, r"(?i)canary|private_home|hf_\w{12}|sk-\w{12}|ghp_|AKIA|private key|password|bearer|\w@\w|/home/|[a-z]:\\")
        self.assertIn("@@ -1 +1 @@", clean["calibration"])
        self.assertIn("def scale_", clean["calibration"])
        self.assertIn("hikers", clean["calibration"])
        for name in ("tools","coding"):
            self.assertFalse(set(filter(str.strip,clean[name].splitlines())) & set(clean["calibration"].splitlines()))
        for line in clean["tools"].splitlines():
            self.assertEqual(json.loads(line)["name"],"sort_records")

    def test_ppl(self):
        parse = helpers()["parse_ppl"]
        self.assertEqual(parse("Final estimate: PPL = 2.34 +/- 0.1"),2.34)
        for bad in ("", "Final estimate: PPL = nan ", "Final estimate: PPL = 0 "):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_simulated_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            dest = work/"drive"
            dest.mkdir()
            base = work/"base.gguf"
            base.write_bytes(b"test")
            calls = []

            def run(tool,*args,**kw):
                calls.append(tool.name)
                if tool.name == "llama-imatrix":
                    self.assertEqual(args[-1].suffix,".gguf")
                    args[-1].write_bytes(b"GGUF")
                elif tool.name == "llama-quantize":
                    self.assertEqual(args[:2],("--imatrix",work/"calibration.gguf"))
                    args[-2].write_bytes(b"test")
                    return "loaded 10 importance matrix entries"
                else:
                    return "Final estimate: PPL = 3.0 +/- 0.5"

            scope = helpers()
            scope.update(work=work,dest=dest,base=base,bin_dir=work,run=run,
                         inspect_model=lambda *_:{},report={"ppl":{},"types":{}},print=lambda *_:None)
            exec(CODE[-1],scope)
            self.assertEqual(calls.count("llama-perplexity"),6)
            self.assertEqual({p.name for p in dest.iterdir()},
                             {"base.gguf","Q4_K_M.gguf","Q5_K_M.gguf","results.json","calibration.imatrix"})


if __name__ == "__main__":
    unittest.main()
