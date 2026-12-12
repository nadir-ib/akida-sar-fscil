"""A7: protocol-versus-code constant check (blocks the freeze, gates G5/G6).
The frozen protocol holds exactly one fenced block opened by a line '```v7-constants' and closed by '```', containing one
JSON object {"CONST": {...}, "STREAM": {...}, "MODE_CODE": {...}, "BOOT_SEED": [...], "SHOT_MODES": [...]}. This script
compares it key by key (recursively) with v7_common and exits 1 on any mismatch, missing key or extra key, or if the
block is absent or duplicated. Values are compared after a JSON round trip (tuples = lists; floats exact).
It prints key names and constant values only (no accuracy exists here).

Usage: v7_check_constants.py [--protocol FILE]          (default: v7_common.PROTOCOL)
       v7_check_constants.py --write-block OUT.json     (writes the block JSON generated from v7_common)"""
import os, sys, json, re, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_common as vc

FENCE = re.compile(r'^```v7-constants[ \t]*\n(.*?)^```[ \t]*$', re.M | re.S)


def code_block():
    """The registered constants exactly as the code holds them (JSON-normalised)."""
    return json.loads(json.dumps(dict(CONST=vc.CONST, STREAM=vc.STREAM, MODE_CODE=vc.MODE_CODE, BOOT_SEED=vc.BOOT_SEED,
                                      SHOT_MODES=list(vc.SHOT_MODES)), default=vc._jsonable))


def extract(text):
    blocks = FENCE.findall(text)
    if len(blocks) != 1:
        raise ValueError(f'expected exactly one ```v7-constants block, found {len(blocks)}')
    return json.loads(blocks[0])


def compare(proto, code, prefix=''):
    """List of mismatch strings (empty = identical)."""
    out = []
    if isinstance(proto, dict) and isinstance(code, dict):
        for k in sorted(set(proto) | set(code)):
            p = f'{prefix}.{k}' if prefix else k
            if k not in proto:
                out.append(f'missing in protocol: {p}')
            elif k not in code:
                out.append(f'not in code (extra in protocol): {p}')
            else:
                out += compare(proto[k], code[k], p)
        return out
    if type(proto) is not type(code) and not (isinstance(proto, (int, float)) and isinstance(code, (int, float))
                                               and not isinstance(proto, bool) and not isinstance(code, bool)):
        return [f'type differs at {prefix}: protocol {type(proto).__name__} != code {type(code).__name__}']
    if isinstance(proto, list):
        if len(proto) != len(code):
            return [f'length differs at {prefix}: protocol {len(proto)} != code {len(code)}']
        for i, (a, b) in enumerate(zip(proto, code)):
            out += compare(a, b, f'{prefix}[{i}]')
        return out
    if proto != code:                                   # 2 == 2.0 counts as equal; bool vs number is a type error above
        return [f'value differs at {prefix}: protocol {proto!r} != code {code!r}']
    return []


def check(protocol_path):
    if not os.path.exists(protocol_path):
        return [f'protocol file not found: {protocol_path}']
    try:
        proto = extract(open(protocol_path).read())
    except (ValueError, json.JSONDecodeError) as e:
        return [f'constants block unreadable: {e}']
    return compare(proto, code_block())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--protocol', default=vc.PROTOCOL); ap.add_argument('--write-block')
    a = ap.parse_args(argv)
    if a.write_block:
        vc.atomic_json(a.write_block, code_block()); print(a.write_block); return 0
    errs = check(a.protocol)
    for e in errs:
        print(e, file=sys.stderr)
    print(f'{a.protocol}: {"constants match v7_common" if not errs else f"{len(errs)} mismatch(es)"}')
    return 1 if errs else 0


if __name__ == '__main__':
    sys.exit(main())
