"""Convert a downloaded NeuML checkpoint to a portable CPU inference artifact."""
import argparse
import gzip
from pathlib import Path
import shutil
import tempfile

import torch
from transformers import AutoModel, AutoModelForSequenceClassification
from onnxruntime.quantization import quantize_dynamic, QuantType
from shared.paths import ARTIFACTS


def convert(source, role):
    target = ARTIFACTS / ('biomed_' + role)
    target.mkdir(exist_ok=True)
    factory = AutoModel if role == 'encoder' else AutoModelForSequenceClassification
    net = factory.from_pretrained(source, attn_implementation='eager').eval()

    class Export(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = net

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids, return_dict=False)[0]

    torch.set_num_threads(2)
    x = torch.ones(1, 8, dtype=torch.long)
    inputs = ['input_ids', 'attention_mask', 'token_type_ids']
    output = 'last_hidden_state' if role == 'encoder' else 'logits'
    axes = {key: {0:'batch', 1:'sequence'} for key in inputs}
    axes[output] = {0:'batch', 1:'sequence'} if role == 'encoder' else {0:'batch'}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'full.onnx'
        torch.onnx.export(Export().eval(), (x, x, torch.zeros_like(x)), str(path),
                          input_names=inputs, output_names=[output], dynamic_axes=axes,
                          opset_version=17, dynamo=False)
        quantized = Path(tmp) / 'int8.onnx'
        quantize_dynamic(str(path), str(quantized), weight_type=QuantType.QInt8)
        with quantized.open('rb') as src, gzip.open(target / 'model.onnx.gz', 'wb', compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
    shutil.copyfile(Path(source) / 'tokenizer.json', target / 'tokenizer.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=['encoder','reranker'])
    parser.add_argument('checkpoint')
    args = parser.parse_args()
    convert(args.checkpoint, args.role)
