#!/usr/bin/env python3
"""
将 SmolVLA SigLIP vision1/vision2 ONNX 中超 A1000B0 1.25 MB DBUF 上限的
6 层 /f2*/MatMul ([1, 1024, 3072] x [3072, 768]) 数学等价改写为 4D NCHW 分块 1x1 卷积：
  [1, 1024, 3072] -> Reshape [1, 32, 32, 3072] -> Transpose [1, 3072, 32, 32]
  -> Split(axis=1, 2x1536) -> 2x Conv1x1(1536->768) -> Add
  -> Transpose [1, 32, 32, 768] -> Reshape [1, 1024, 768]

优势：
1. 通道减半（3072 -> 1536）且空间重排为 32x32，大幅压低 A1000B0 DBUF 占用，彻底消除 1.25 MB 溢出；
2. 显式使用标准 4D Conv，绕开 bstnnx 8.3.1 在 3D MatMul+Add 转换时的 bst_style_transpose 拓扑排序缺陷；
3. 与原模型数学严格等价（仅 FP32 累加顺序差异，rel_l2 < 1e-6，cosine > 0.999999）。
"""

import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference
import onnxruntime as ort


def split_f2_matmul_to_conv4d(src_path: Path, dst_path: Path, splits: int = 2, h: int = 32, w: int = 32) -> None:
    """将所有 /f2*/MatMul 节点替换为 4D NCHW 分块 1x1 Conv 并校验数学等价性。"""
    model = onnx.load(str(src_path))
    graph = model.graph
    init_map = {init.name: init for init in graph.initializer}

    new_nodes = []
    replaced = 0
    for node in graph.node:
        if node.op_type == "MatMul" and "/f2" in node.name and node.input[1] in init_map:
            w_init = init_map[node.input[1]]
            weight = numpy_helper.to_array(w_init).astype(np.float32)
            if weight.ndim == 2 and weight.shape[0] % splits == 0:
                k_total, n_out = weight.shape
                k_chunk = k_total // splits
                x_name = node.input[0]
                y_name = node.output[0]
                pfx = node.name.strip("/").replace("/", "_")

                # 1. [1, 1024, 3072] -> [1, 32, 32, 3072] -> [1, 3072, 32, 32]
                shape_in4d = f"{pfx}_shape_in4d"
                graph.initializer.append(
                    numpy_helper.from_array(np.array([1, h, w, k_total], dtype=np.int64), name=shape_in4d)
                )
                x_nhwc = f"{pfx}_x_nhwc"
                x_nchw = f"{pfx}_x_nchw"
                new_nodes.append(
                    helper.make_node("Reshape", inputs=[x_name, shape_in4d], outputs=[x_nhwc], name=f"{node.name}_in_reshape")
                )
                new_nodes.append(
                    helper.make_node("Transpose", inputs=[x_nhwc], outputs=[x_nchw], name=f"{node.name}_in_transpose", perm=[0, 3, 1, 2])
                )

                # 2. Split 沿 channel 维 (axis=1) 切分为 splits 路 [1, 1536, 32, 32]
                split_sizes_name = f"{pfx}_split_sizes"
                graph.initializer.append(
                    numpy_helper.from_array(np.array([k_chunk] * splits, dtype=np.int64), name=split_sizes_name)
                )
                x_parts = [f"{pfx}_x_p{i}" for i in range(splits)]
                new_nodes.append(
                    helper.make_node(
                        "Split",
                        inputs=[x_nchw, split_sizes_name],
                        outputs=x_parts,
                        name=f"{node.name}_c_split",
                        axis=1,
                    )
                )

                # 3. 各路执行 1x1 Conv (Cin=1536, Cout=768)
                conv_outs = []
                for i in range(splits):
                    w_sub = np.ascontiguousarray(weight[i * k_chunk : (i + 1) * k_chunk, :].T.reshape(n_out, k_chunk, 1, 1))
                    w_sub_name = f"{node.input[1]}_conv_p{i}"
                    graph.initializer.append(numpy_helper.from_array(w_sub, name=w_sub_name))
                    out_i = f"{pfx}_conv_p{i}"
                    conv_outs.append(out_i)
                    new_nodes.append(
                        helper.make_node(
                            "Conv",
                            inputs=[x_parts[i], w_sub_name],
                            outputs=[out_i],
                            name=f"{node.name}_conv_p{i}",
                            kernel_shape=[1, 1],
                            strides=[1, 1],
                            pads=[0, 0, 0, 0],
                        )
                    )

                # 4. 4D 通道相加 [1, 768, 32, 32]
                acc = conv_outs[0]
                for i in range(1, splits):
                    out_add = f"{pfx}_add_p{i}"
                    new_nodes.append(
                        helper.make_node(
                            "Add",
                            inputs=[acc, conv_outs[i]],
                            outputs=[out_add],
                            name=f"{node.name}_c_add_{i}",
                        )
                    )
                    acc = out_add

                # 5. [1, 768, 32, 32] -> [1, 32, 32, 768] -> [1, 1024, 768]
                y_nhwc = f"{pfx}_y_nhwc"
                shape_out3d = f"{pfx}_shape_out3d"
                graph.initializer.append(
                    numpy_helper.from_array(np.array([1, h * w, n_out], dtype=np.int64), name=shape_out3d)
                )
                new_nodes.append(
                    helper.make_node("Transpose", inputs=[acc], outputs=[y_nhwc], name=f"{node.name}_out_transpose", perm=[0, 2, 3, 1])
                )
                new_nodes.append(
                    helper.make_node("Reshape", inputs=[y_nhwc, shape_out3d], outputs=[y_name], name=f"{node.name}_out_reshape")
                )
                replaced += 1
                continue
        new_nodes.append(node)

    del graph.node[:]
    graph.node.extend(new_nodes)

    # 清理不再被引用的原始 3072x768 权重 initializer
    used_inputs = {inp for n in graph.node for inp in n.input}
    kept_inits = [init for init in graph.initializer if init.name in used_inputs]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)

    inferred = shape_inference.infer_shapes(model)
    onnx.checker.check_model(inferred)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(inferred, str(dst_path))
    print(f"Saved {dst_path} (replaced {replaced} f2 MatMul nodes -> 4D Conv, splits={splits})")

    # 使用 ORT 做随机输入数值等价校验
    s_orig = ort.InferenceSession(str(src_path), providers=["CPUExecutionProvider"])
    s_new = ort.InferenceSession(str(dst_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    feeds = {}
    for inp in s_orig.get_inputs():
        shape = [int(d) if isinstance(d, int) else 1 for d in inp.shape]
        feeds[inp.name] = rng.standard_normal(shape).astype(np.float32) * 0.5
    o1 = s_orig.run(None, feeds)
    o2 = s_new.run(None, feeds)
    for idx, (a, b) in enumerate(zip(o1, o2)):
        diff = float(np.max(np.abs(a - b)))
        rel = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))
        cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        print(f"  ORT check output[{idx}] shape={a.shape} max_abs={diff:.3e} rel_l2={rel:.3e} cos={cos:.10f}")
        assert rel < 1e-5 and cos > 0.999999, f"Mismatch too large: rel={rel}, cos={cos}"


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="将 SmolVLA vision f2 MatMul 改写为 4D 分块 1x1 Conv")
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--dst", required=True, type=Path)
    parser.add_argument("--splits", type=int, default=2)
    args = parser.parse_args()
    split_f2_matmul_to_conv4d(args.src, args.dst, args.splits)


if __name__ == "__main__":
    main()
