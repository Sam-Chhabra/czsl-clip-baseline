"""Download one file over HTTP(S), also from servers with an incomplete certificate chain.

    python starter/fetch_url.py <url> <output file>

wget and curl give up when a server does not send its intermediate certificate: from the
DISI nodes, vision.cs.utexas.edu (UT-Zappos) fails with "doesn't have a known issuer".
Browsers then fetch the missing certificate from the address written in the server's own
certificate (Authority Information Access). This script does the same, and the full chain
is still verified against the trusted root certificates, so nothing is downloaded from a
server that can't prove who it is. Python's own certificate bundle is tried first.
"""
import os
import socket
import ssl
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request


def download(url, out, context):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (dataset download)"})
    https = urllib.request.HTTPSHandler(context=context)
    with urllib.request.build_opener(https).open(req, timeout=120) as r, open(out + ".part", "wb") as f:
        total, done, shown = int(r.headers.get("Content-Length") or 0), 0, 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total and done - shown >= total // 10:
                print(f"  {100 * done // total}% of {total / 1e6:.0f} MB", flush=True)
                shown = done
    if total and done != total:
        raise IOError(f"incomplete download: {done} of {total} bytes")
    os.replace(out + ".part", out)
    print(f"saved {out} ({done / 1e6:.0f} MB)")


def issuer_urls(pem):
    """CA Issuers addresses written in a certificate (Authority Information Access)."""
    with tempfile.NamedTemporaryFile("w", suffix=".pem", delete=False) as f:
        f.write(pem)
    try:
        return list(ssl._ssl._test_decode_cert(f.name).get("caIssuers", ()))
    finally:
        os.unlink(f.name)


def missing_chain(host, port=443, depth=3):
    """The intermediate certificates the server should have sent, fetched via AIA."""
    peek = ssl.create_default_context()
    peek.check_hostname = False
    peek.verify_mode = ssl.CERT_NONE   # only to read the server certificate; nothing is trusted from here
    with socket.create_connection((host, port), timeout=30) as s, peek.wrap_socket(s, server_hostname=host) as t:
        pem = ssl.DER_cert_to_PEM_cert(t.getpeercert(binary_form=True))
    chain = []
    for _ in range(depth):
        urls = issuer_urls(pem)
        if not urls:
            break
        data = urllib.request.urlopen(urls[0], timeout=60).read()
        pem = data.decode() if data.lstrip().startswith(b"-----BEGIN") else ssl.DER_cert_to_PEM_cert(data)
        print(f"  fetched issuer certificate from {urls[0]}")
        chain.append(pem)
    return chain


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def https_endpoint(url):
    """(host, port) that finally serves the file over TLS, following plain-http redirects."""
    for _ in range(5):
        p = urllib.parse.urlparse(url)
        if p.scheme == "https":
            return p.hostname, p.port or 443
        try:
            urllib.request.build_opener(_NoRedirect).open(urllib.request.Request(url, method="HEAD"), timeout=60)
            break   # served over plain http, no redirect
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                url = urllib.parse.urljoin(url, e.headers["Location"])
            else:
                break
    p = urllib.parse.urlparse(url)
    return p.hostname, p.port or 443


def main(url, out):
    try:
        download(url, out, ssl.create_default_context())
        return
    except Exception as e:   # urllib wraps the certificate error in URLError
        if "CERTIFICATE_VERIFY_FAILED" not in str(e):
            raise
        print(f"certificate problem ({e}); fetching the missing intermediate certificate")
    host, port = https_endpoint(url)
    ctx = ssl.create_default_context()
    ctx.verify_flags &= ~getattr(ssl, "VERIFY_X509_PARTIAL_CHAIN", 0)   # the chain must still end at a trusted root
    for pem in missing_chain(host, port):
        ctx.load_verify_locations(cadata=pem)
    download(url, out, ctx)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        main(sys.argv[1], sys.argv[2])
    except Exception as e:
        sys.exit(f"download failed: {e}")
