"""Diagnostic: where does aarch64 ORT diverge for the FP16 Gemm artifact?"""
import sys, tempfile, os, platform
import numpy as np, onnx, onnxruntime as ort
sys.path.insert(0, "tests")
from corpus.corpus_101 import wave2_entries
from corpus import runner

print("platform", platform.machine(), "ort", ort.__version__)
def sqnr(ref, x):
    ref = ref.astype(np.float64); x = x.astype(np.float64)
    return 10*np.log10((ref**2).mean() / max(((ref-x)**2).mean(), 1e-300))

for name in ("arch24_outlier_smoothquant_int8", "arch99_fp8_thor_matmul"):
    e = wave2_entries()[name]
    with tempfile.TemporaryDirectory() as d:
        m = runner.measure_full(e, d)
        art = os.path.join(d, name + ".onnx")
        print(name, "ort_sqnr", m.ort_sqnr_db, "fx_sqnr", m.fidelity_sqnr_db, flush=True)
        inputs = runner._entry_inputs(e)
        import torch
        torch.manual_seed(e.seed)
        ref = runner._primary(e.build()(*inputs)).detach().numpy()
        feeds = {"x": inputs[0].numpy()}
        for lvl in ("ORT_DISABLE_ALL", "ORT_ENABLE_BASIC", "ORT_ENABLE_ALL"):
            so = ort.SessionOptions()
            so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, lvl)
            so.optimized_model_filepath = os.path.join(d, lvl + ".onnx")
            s = ort.InferenceSession(art, so, providers=["CPUExecutionProvider"])
            out = s.run(None, {s.get_inputs()[0].name: feeds["x"]})[0]
            opt = onnx.load(so.optimized_model_filepath)
            print(" ", lvl, "sqnr_vs_fp32=%.3f" % sqnr(ref, out), [n.op_type for n in opt.graph.node], flush=True)
        # per-op: fp16 Gemm in isolation vs numpy fp32-of-fp16 inputs
        p = onnx.load(art)
        g = [n for n in p.graph.node if n.op_type == "Gemm"][0]
        w = onnx.numpy_helper.to_array([i for i in p.graph.initializer if i.name == g.input[1]][0])
        b = onnx.numpy_helper.to_array([i for i in p.graph.initializer if i.name == g.input[2]][0])
        xh = feeds["x"].astype(np.float16)
        exact = xh.astype(np.float64) @ w.astype(np.float64).T + b.astype(np.float64)
        gm = onnx.helper.make_model(onnx.helper.make_graph(
            [onnx.helper.make_node("Gemm", ["a", "w", "b"], ["y"], transB=1)], "g",
            [onnx.helper.make_tensor_value_info("a", 10, list(xh.shape))],
            [onnx.helper.make_tensor_value_info("y", 10, [xh.shape[0], w.shape[0]])],
            [onnx.numpy_helper.from_array(w, "w"), onnx.numpy_helper.from_array(b, "b")]),
            opset_imports=[onnx.helper.make_opsetid("", 13)])
        gm.ir_version = 10
        y = ort.InferenceSession(gm.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"a": xh})[0]
        print("  isolated fp16 Gemm sqnr vs fp64 exact: %.3f" % sqnr(exact, y), flush=True)
