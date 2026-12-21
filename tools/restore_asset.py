#!/usr/bin/env python3
"""Rebuild a model file from an .alfm asset: ALFM header, AES-CTR body, deflate inside."""
import argparse
import hashlib
import hmac
import sys
import zlib

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

OBF = [-83, -44, 61, -54, -81, -39, -88, 45, 61, 76, -25, -108, 14, 100, -97, -108,
       108, 91, 52, 114, -50, -84, 69, -29, 111, 13, -39, 22, 74, 27, -44, -66]
MASK = [-97, 82, 94, -57, 67, 71, 43, 1, 94, 91, 9, 76, -92, -121, -66, -48,
        -54, -10, 69, -64, -50, 58, -94, 59, -3, -41, -86, -88, -97, -67, 30, 65]
KEY = bytes(((a & 0xFF) ^ (b & 0xFF)) for a, b in zip(OBF, MASK))
MAC_KEY = hashlib.sha256(KEY + b"alfareed-model-mac").digest()


def restore(path):
    data = open(path, "rb").read()
    if data[:4] != b"ALFM":
        raise SystemExit("%s does not start with ALFM" % path)
    iv, body, tag = data[5:21], data[21:-32], data[-32:]
    if hmac.new(MAC_KEY, body, hashlib.sha256).digest() != tag:
        raise SystemExit("%s failed its MAC" % path)
    dec = Cipher(algorithms.AES(KEY), modes.CTR(iv)).decryptor()
    plain = dec.update(body) + dec.finalize()
    try:
        return zlib.decompress(plain, 15)
    except zlib.error:
        return plain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--sha256", default="")
    a = ap.parse_args()
    plain = restore(a.input)
    got = hashlib.sha256(plain).hexdigest()
    print("restored %s bytes=%d sha256=%s" % (a.input, len(plain), got))
    if a.sha256 and got != a.sha256:
        print("expected sha256=%s" % a.sha256)
        sys.exit(1)
    open(a.output, "wb").write(plain)
    print("wrote %s" % a.output)


main()
