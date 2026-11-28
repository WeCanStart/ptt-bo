"""Extract fixed-chain NAS-Bench-101 operations without TensorFlow.

Reads the official 108-epoch TFRecord, first checking its published SHA-256.
The chain topology is fixed a priori; each of five internal nodes chooses one
of the three NAS-Bench-101 operators. Validation and test accuracies are means
over the recorded independent training repetitions.
"""
import argparse
import base64
import csv
import hashlib
import json
import math
import struct
from collections import defaultdict
from pathlib import Path

SHA256 = '4c39c3936e36a85269881d659e44e61a245babcb72cb374eacacf75d0e5f4fd1'
OPS = {'conv3x3-bn-relu': 0., 'conv1x1-bn-relu': .5, 'maxpool3x3': 1.}


def varint(buf, pos):
    value = shift = 0
    while pos < len(buf) and shift < 70:
        byte = buf[pos]; pos += 1
        value |= (byte & 127) << shift
        if not byte & 128:
            return value, pos
        shift += 7
    raise ValueError('invalid protobuf varint')


def fields(buf):
    pos = 0
    while pos < len(buf):
        tag, pos = varint(buf, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            value, pos = varint(buf, pos)
        elif wire == 1:
            value, pos = buf[pos:pos + 8], pos + 8
        elif wire == 2:
            length, pos = varint(buf, pos)
            value, pos = buf[pos:pos + length], pos + length
        elif wire == 5:
            value, pos = buf[pos:pos + 4], pos + 4
        else:
            raise ValueError(f'unsupported protobuf wire type {wire}')
        if pos > len(buf):
            raise ValueError('truncated protobuf')
        yield field, wire, value


def final_metrics(encoded):
    evaluations = [value for field, wire, value in fields(base64.b64decode(encoded)) if field == 1 and wire == 2]
    if len(evaluations) < 3:
        raise ValueError('missing evaluations')
    metrics = {field: struct.unpack('<d', value)[0] for field, wire, value in fields(evaluations[-1])
               if wire == 1 and field in (1, 4, 5)}
    if not math.isclose(metrics[1], 108.) or not 0 <= metrics[4] <= 1 or not 0 <= metrics[5] <= 1:
        raise ValueError('invalid final NAS metrics')
    return metrics[4], metrics[5]


def records(path):
    with path.open('rb') as f:
        while True:
            header = f.read(12)
            if not header:
                return
            if len(header) != 12:
                raise ValueError('truncated TFRecord header')
            length = struct.unpack('<Q', header[:8])[0]
            if length > 10_000_000:
                raise ValueError('implausible TFRecord length')
            data, crc = f.read(length), f.read(4)
            if len(data) != length or len(crc) != 4:
                raise ValueError('truncated TFRecord body')
            yield json.loads(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    h = hashlib.sha256()
    with args.input.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    if h.hexdigest() != SHA256:
        raise ValueError('input SHA-256 does not match official NAS-Bench-101 file')
    chain = ''.join('1' if j == i + 1 else '0' for i in range(7) for j in range(7))
    table = defaultdict(list)
    count = 0
    for _, epochs, adjacency, operations, metric_bytes in records(args.input):
        count += 1
        if epochs != 108 or adjacency != chain:
            continue
        labels = operations.split(',')
        if len(labels) != 7 or labels[0] != 'input' or labels[-1] != 'output':
            raise ValueError('unexpected chain operations')
        key = tuple(OPS[x] for x in labels[1:-1])
        table[key].append(final_metrics(metric_bytes))
    if len(table) != 3 ** 5 or any(len(v) != 3 for v in table.values()):
        raise ValueError(f'expected 243 architectures with 3 repeats; got {len(table)}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        for key, scores in sorted(table.items()):
            writer.writerow([*key, 1 - sum(x[0] for x in scores) / 3, 1 - sum(x[1] for x in scores) / 3])
    print(f'Read {count} records; wrote {len(table)} fixed-chain architectures to {args.output}')


if __name__ == '__main__':
    main()
