#!/usr/bin/env python3
"""Calibrate the Gemma3-1B Q8 TFLite model (decode + prefill_128) with the
litert_quantizer profiler-based calibrator, running real prefill chunks and
decode steps while carrying KV cache between calls."""
import argparse, json, os, resource, sys, time
import numpy as np
from litert_quantizer import calibrator, recipe
from litert_quantizer.utils import qsv_utils

CACHE_LEN = 1280
MASK_FILL = -100.0  # keep int16 mask quantization range sane

def make_mask(rows, start_pos):
    mask = np.full((1, 1, rows, CACHE_LEN), MASK_FILL, dtype=np.float32)
    for i in range(rows):
        allowed = min(start_pos + i + 1, CACHE_LEN)
        mask[0, 0, i, :allowed] = 0.0
    return mask

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('out')
    ap.add_argument('--tokens', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calib_tokens.json'))
    ap.add_argument('--prompts', type=int, default=3)
    ap.add_argument('--chunks', type=int, default=2)
    ap.add_argument('--steps', type=int, default=16)
    args = ap.parse_args()

    seqs = json.load(open(args.tokens))[:args.prompts]
    t0 = time.time()
    ci = calibrator.CalibrationInterpreter(
        args.model,
        mode=calibrator.CalibrationMode.CALIBRATION_PROFILER_BASED,
        qsv_update_func=qsv_utils.min_max_update,
        quantization_recipe=recipe.static_wi8_ai16(),
    )
    rp = ci.get_signature_runner('prefill_128')
    rd = ci.get_signature_runner('decode')
    dets_p = rp.get_input_details()
    dets_d = rd.get_input_details()
    print('loaded %.1fs rss=%dMB' % (time.time()-t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024), flush=True)
    # Templates for zero KV.
    zero_kv = {}
    for name, d in dets_p.items():
        if name.startswith('kv_cache_'):
            zero_kv[name] = np.zeros(d['shape'], dtype=np.float32)
    assert len(zero_kv) == 52, len(zero_kv)

    for pi, seq in enumerate(seqs):
        seq = [int(x) for x in seq]
        nchunks = min(args.chunks, max(1, len(seq)//128))
        kv = {k: v.copy() for k, v in zero_kv.items()}
        pos = 0
        for c in range(nchunks):
            start = c * 128
            toks = seq[start:start+128]
            if len(toks) < 128:
                toks = toks + [1] * (128 - len(toks))
            feed = {}
            for name, d in dets_p.items():
                if name == 'tokens':
                    feed[name] = np.array(toks, dtype=np.int32).reshape(1, 128)
                elif name == 'input_pos':
                    feed[name] = np.arange(start, start+128, dtype=np.int32)
                elif name == 'mask':
                    feed[name] = make_mask(128, start)
                else:
                    feed[name] = kv[name]
            t1 = time.time()
            out = rp(**feed)
            print('prompt %d prefill chunk %d pos=%d %.2fs' % (pi, c, start, time.time()-t1), flush=True)
            kv = {k: np.array(out[k], copy=True) for k in zero_kv}
            pos = start + 128
        nsteps = min(args.steps, max(0, len(seq) - pos))
        if nsteps == 0:
            nsteps = args.steps
        next_tok = None
        for st in range(nsteps):
            if pos + st < len(seq):
                tok = seq[pos + st]
            elif next_tok is not None:
                tok = next_tok
            else:
                tok = seq[pos - 1] if pos > 0 else 2
            p = pos + st
            feed = {}
            for name, d in dets_d.items():
                if name == 'tokens':
                    feed[name] = np.array([[tok]], dtype=np.int32)
                elif name == 'input_pos':
                    feed[name] = np.array([p], dtype=np.int32)
                elif name == 'mask':
                    feed[name] = make_mask(1, p)
                else:
                    feed[name] = kv[name]
            t1 = time.time()
            out = rd(**feed)
            print('prompt %d decode %d pos=%d tok=%d %.2fs' % (pi, st, p, tok, time.time()-t1), flush=True)
            kv = {k: np.array(out[k], copy=True) for k in zero_kv}
            logits = np.asarray(out['logits'])
            next_tok = int(np.argmax(logits.reshape(-1)))
            if st == 0:
                print('  logits shape %s min %.3f max %.3f next %d' % (logits.shape, float(logits.min()), float(logits.max()), next_tok), flush=True)
    q = ci.get_calibration_results()
    print('calibration done: %d qsv tensors, rss=%dMB' % (len(q), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024), flush=True)
    ci.save_calibration_result(args.out)
    print('saved', args.out, os.path.getsize(args.out), flush=True)

if __name__ == '__main__':
    main()
