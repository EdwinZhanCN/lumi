"""Fix the input shape of an ONNX model and optionally reduce a CTC head.

A dimension written as `?` stays dynamic. `--ctc-argmax` replaces the final
`[N, T, C]` probability output with the per-step class index (int32) and its
probability, which is all that greedy CTC decoding reads.
"""

import argparse

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def parse_shape(text):
    return [None if dim == "?" else int(dim) for dim in text.split(",")]


def set_input_shape(model, shape):
    [graph_input] = [i for i in model.graph.input if i.name not in {t.name for t in model.graph.initializer}]
    dims = graph_input.type.tensor_type.shape.dim
    if len(dims) != len(shape):
        raise SystemExit(f"{graph_input.name} has rank {len(dims)}, not {len(shape)}")
    for index, (dim, value) in enumerate(zip(dims, shape)):
        if value is None:
            if not dim.dim_param:
                dim.Clear()
                dim.dim_param = f"d{index}"
        else:
            dim.Clear()
            dim.dim_value = value
    # Output and intermediate shapes are inferred again by the importer.
    del model.graph.value_info[:]
    for output in model.graph.output:
        for index, dim in enumerate(output.type.tensor_type.shape.dim):
            dim.Clear()
            dim.dim_param = f"{output.name}_{index}"


def explicit_same_pads(model):
    """Rewrites stride-1 SAME padding as explicit pads.

    With stride 1 the SAME padding is (kernel - 1) * dilation for any input
    size, so the rewrite is exact. The IREE importer cannot lower SAME padding
    on dynamic dimensions.
    """
    for node in model.graph.node:
        attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        mode = attributes.get("auto_pad", b"NOTSET")
        mode = mode.decode() if isinstance(mode, bytes) else mode
        if mode not in ("SAME_UPPER", "SAME_LOWER"):
            continue
        kernel = attributes["kernel_shape"]
        strides = attributes.get("strides", [1] * len(kernel))
        dilations = attributes.get("dilations", [1] * len(kernel))
        if any(stride != 1 for stride in strides):
            raise SystemExit(f"{node.name}: SAME padding with stride {strides} depends on the input size")
        totals = [(k - 1) * d for k, d in zip(kernel, dilations)]
        begin = [t // 2 if mode == "SAME_UPPER" else t - t // 2 for t in totals]
        end = [t - b for t, b in zip(totals, begin)]
        kept = [a for a in node.attribute if a.name not in ("auto_pad", "pads")]
        del node.attribute[:]
        node.attribute.extend(kept)
        node.attribute.append(helper.make_attribute("pads", begin + end))


def explicit_pool_pads(model):
    """Moves MaxPool padding into a Pad node filled with the lowest float.

    Max pooling ignores padded cells, so padding with the lowest float is
    exact. The IREE importer cannot lower padded MaxPool on dynamic
    dimensions.
    """
    nodes = []
    for node in model.graph.node:
        pads = next((helper.get_attribute_value(a) for a in node.attribute if a.name == "pads"), None)
        if node.op_type == "MaxPool" and pads and any(pads):
            rank = len(pads) // 2
            name = f"{node.name or node.output[0]}_pad"
            model.graph.initializer.extend([
                helper.make_tensor(f"{name}_amounts", TensorProto.INT64, [2 * (rank + 2)],
                                   [0, 0, *pads[:rank], 0, 0, *pads[rank:]]),
                helper.make_tensor(f"{name}_value", TensorProto.FLOAT, [], [-3.4028234663852886e38]),
            ])
            nodes.append(helper.make_node("Pad", [node.input[0], f"{name}_amounts", f"{name}_value"],
                                          [f"{name}_out"], mode="constant"))
            node.input[0] = f"{name}_out"
            kept = [a for a in node.attribute if a.name != "pads"]
            del node.attribute[:]
            node.attribute.extend(kept)
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def pixel_shuffle_transposed_convs(model):
    """Rewrites ConvTranspose whose kernel equals its stride as Conv + DepthToSpace.

    Such a layer maps each input pixel to its own output block, so a 1x1
    convolution to `k * k * C_out` channels followed by DepthToSpace is the
    same computation. IREE cannot compile the transposed convolution on
    dynamic dimensions, and its CRD DepthToSpace is wrong, so the channels
    are ordered for DCR.
    """
    initializers = {t.name: t for t in model.graph.initializer}
    nodes = []
    for node in model.graph.node:
        attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        kernel = attributes.get("kernel_shape")
        if (
            node.op_type != "ConvTranspose"
            or kernel is None
            or len(set(kernel)) != 1
            or attributes.get("strides") != kernel
            or any(attributes.get("pads", [0]))
            or attributes.get("group", 1) != 1
            or any(d != 1 for d in attributes.get("dilations", [1]))
            or attributes.get("output_padding")
            or node.input[1] not in initializers
        ):
            nodes.append(node)
            continue
        block = kernel[0]
        weight = numpy_helper.to_array(initializers[node.input[1]])  # [C_in, C_out, k, k]
        channels_in, channels_out = weight.shape[:2]
        name = f"{node.name or node.output[0]}_shuffle"
        # DCR reads output channel (i * k + j) * C_out + c for block cell (i, j).
        conv_weight = weight.transpose(2, 3, 1, 0).reshape(block * block * channels_out, channels_in, 1, 1)
        model.graph.initializer.append(numpy_helper.from_array(conv_weight, f"{name}_weight"))
        inputs = [node.input[0], f"{name}_weight"]
        if len(node.input) > 2 and node.input[2]:
            bias = np.tile(numpy_helper.to_array(initializers[node.input[2]]), block * block)
            model.graph.initializer.append(numpy_helper.from_array(bias, f"{name}_bias"))
            inputs.append(f"{name}_bias")
        nodes.append(helper.make_node("Conv", inputs, [f"{name}_conv"], kernel_shape=[1, 1]))
        nodes.append(helper.make_node("DepthToSpace", [f"{name}_conv"], list(node.output),
                                      blocksize=block, mode="DCR"))
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def reduce_ctc_head(model):
    """Replaces the final softmax with its argmax and maximum.

    The maximum softmax probability is 1 / sum(exp(logits - max(logits))),
    so the softmax itself is never materialized.
    """
    [output] = model.graph.output
    [softmax] = [n for n in model.graph.node if output.name in n.output]
    if softmax.op_type != "Softmax":
        raise SystemExit(f"expected the output to come from Softmax, not {softmax.op_type}")
    logits = softmax.input[0]
    model.graph.node.remove(softmax)
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    index, probability = "ctc_index", "ctc_probability"

    def reduce(op, source, target, keepdims):
        if opset >= 18 or (op == "ReduceSum" and opset >= 13):
            return helper.make_node(op, [source, "ctc_axes"], [target], keepdims=keepdims)
        return helper.make_node(op, [source], [target], axes=[2], keepdims=keepdims)

    model.graph.initializer.append(helper.make_tensor("ctc_axes", TensorProto.INT64, [1], [2]))
    model.graph.node.extend([
        helper.make_node("ArgMax", [logits], ["ctc_index_i64"], axis=2, keepdims=0),
        helper.make_node("Cast", ["ctc_index_i64"], [index], to=TensorProto.INT32),
        reduce("ReduceMax", logits, "ctc_max", 1),
        helper.make_node("Sub", [logits, "ctc_max"], ["ctc_shifted"]),
        helper.make_node("Exp", ["ctc_shifted"], ["ctc_exp"]),
        reduce("ReduceSum", "ctc_exp", "ctc_sum", 0),
        helper.make_node("Reciprocal", ["ctc_sum"], [probability]),
    ])
    del model.graph.output[:]
    model.graph.output.extend([
        helper.make_tensor_value_info(index, TensorProto.INT32, ["batch", "steps"]),
        helper.make_tensor_value_info(probability, TensorProto.FLOAT, ["batch", "steps"]),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--input-shape", required=True, type=parse_shape)
    parser.add_argument("--ctc-argmax", action="store_true")
    args = parser.parse_args()
    model = onnx.load(args.source)
    set_input_shape(model, args.input_shape)
    explicit_same_pads(model)
    explicit_pool_pads(model)
    pixel_shuffle_transposed_convs(model)
    if args.ctc_argmax:
        reduce_ctc_head(model)
    onnx.checker.check_model(model)
    onnx.save(model, args.output)


if __name__ == "__main__":
    main()
