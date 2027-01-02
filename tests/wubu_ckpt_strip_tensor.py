#!/usr/bin/env python3
"""Test helper: rewrite a .wubu checkpoint without the named tensors.

Removes the tensor records, renumbers the tensor descriptors, and restamps
the descriptor CRC, tensor CRC, section table, file size, tensor manifest
and header checksum so the result is a valid checkpoint that simply lacks
those tensors, the way a checkpoint saved before they existed does.

usage: wubu_ckpt_strip_tensor.py <src.wubu> <dst.wubu> <tensor-name> ...
"""
import os
import struct
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import wubu_ckpt_tool as T

def strip(src, dst, drop):
    raw = open(src, 'rb').read()
    H = T.HEADER_SIZE
    magic, n_kv, n_tensors, step, tok, bv, ll, ck = struct.unpack_from(T.HEADER_FMT, raw, 0)
    pos = H
    kvs = []
    for i in range(n_kv):
        (klen,) = struct.unpack_from('<I', raw, pos); pos += 4
        key = bytes(raw[pos:pos+klen]); pos += klen
        vt, vl = struct.unpack_from('<II', raw, pos); pos += 8
        kvs.append([key, vt, bytearray(raw[pos:pos+vl])])
        pos += vl
    tstart = pos
    recs = []
    for i in range(n_tensors):
        r0 = pos
        (nlen,) = struct.unpack_from('<I', raw, pos); pos += 4
        name = bytes(raw[pos:pos+nlen]).decode(); pos += nlen
        (nel,) = struct.unpack_from('<Q', raw, pos); pos += 8
        pos += nel * 4
        recs.append((name, r0, pos))
    tend = pos
    trailer = raw[tend:]
    keep = [r for r in recs if r[0] not in drop]
    body = b''.join(raw[a:b] for _, a, b in keep)
    kd = {k.decode(): e for e in kvs for k in [e[0]]}
    if 'tensor_descriptors' in kd:
        old = kd['tensor_descriptors'][2]
        descs = []
        newoff = 0
        for idx, (name, a, b) in enumerate(recs):
            bo, nel, crc, q = struct.unpack_from('<QQII', old, idx * 24)
            assert bo == a - tstart, (name, bo, a - tstart)
            if name in drop:
                continue
            descs.append(struct.pack('<QQII', newoff, nel, crc, q))
            newoff += b - a
        blob = b''.join(descs)
        kd['tensor_descriptors'][2] = bytearray(blob)
        if 'tensor_descriptor_count' in kd:
            kd['tensor_descriptor_count'][2] = bytearray(struct.pack('<I', len(descs)))
        if 'tensor_descriptor_bytes' in kd:
            kd['tensor_descriptor_bytes'][2] = bytearray(struct.pack('<I', len(blob)))
        if 'tensor_descriptor_crc32c' in kd:
            kd['tensor_descriptor_crc32c'][2] = bytearray(struct.pack('<I', T.crc32c(blob)))
    def build():
        out = bytearray()
        for key, vt, val in kvs:
            out += struct.pack('<I', len(key)) + key + struct.pack('<II', vt, len(val)) + val
        return out
    kvb = build()
    new_tstart = H + len(kvb)
    tcrc = T.crc32c(body)
    total = new_tstart + len(body) + len(trailer)
    if 'crc32c_tensors' in kd:
        kd['crc32c_tensors'][2] = bytearray(struct.pack('<I', tcrc))
    if 'file_size_bytes' in kd:
        kd['file_size_bytes'][2] = bytearray(struct.pack('<Q', total))
    if 'tensor_manifest_fnv1a' in kd:
        mh = T.FNV_OFFSET
        q = 0
        for _ in range(len(keep)):
            (nlen,) = struct.unpack_from('<I', body, q); q += 4 + nlen
            (nel,) = struct.unpack_from('<Q', body, q); q += 8
            th = T.fnv1a_64_update(T.FNV_OFFSET, body[q:q + nel*4]); q += nel*4
            mh = T.fnv1a_64_update(mh, struct.pack('<Q', th))
        kd['tensor_manifest_fnv1a'][2] = bytearray(struct.pack('<Q', mh))
    kvb = build()
    assert H + len(kvb) == new_tstart
    if 'section_table' in kd:
        # locate section value offset within kv bytes
        p = 0; sval = None
        for key, vt, val in kvs:
            vstart = p + 4 + len(key) + 8
            if key == b'section_table':
                sval = vstart
            p = vstart + len(val)
        st = kd['section_table'][2]
        struct.pack_into('<Q', st, 16 + 16, sval)
        struct.pack_into('<Q', st, 16 + 32 + 8, len(kvb))
        struct.pack_into('<Q', st, 16 + 32 + 16, len(body))
        struct.pack_into('<I', st, 16 + 32 + 24, tcrc)
        struct.pack_into('<I', st, 16 + 24, T.crc32c(kvb[:sval]))
        kvb = build()
    out = bytearray(raw[:H]) + kvb + body + trailer
    assert len(out) == total
    struct.pack_into('<I', out, 12, len(keep))
    hz = bytearray(out[:H]); struct.pack_into('<Q', hz, 48, 0)
    c = T.fnv1a_64_update(T.FNV_OFFSET, bytes(hz))
    c = T.fnv1a_64_update(c, bytes(out[H:]))
    struct.pack_into('<Q', out, 48, c)
    open(dst, 'wb').write(out)
    print('dropped', [r[0] for r in recs if r[0] in drop], 'kept', len(keep), 'of', len(recs))

if __name__ == '__main__':
    strip(sys.argv[1], sys.argv[2], set(sys.argv[3:]))
