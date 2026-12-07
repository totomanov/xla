"""Loads the LZ4 library (WORKSPACE builds only; bzlmod builds use the BCR module)."""

load("//third_party:repo.bzl", "tf_http_archive", "tf_mirror_urls")

_LZ4_VERSION = "1.10.0"

# curl -L https://github.com/lz4/lz4/archive/v<_LZ4_VERSION>.zip | shasum -a 256
_LZ4_SHA256 = "3224b4c80f351f194984526ef396f6079bd6332dd9825c72ac0d7a37b3cdc565"

def repo():
    tf_http_archive(
        name = "lz4",
        strip_prefix = "lz4-%s" % _LZ4_VERSION,
        sha256 = _LZ4_SHA256,
        urls = tf_mirror_urls("https://github.com/lz4/lz4/archive/v%s.zip" % _LZ4_VERSION),
        build_file = "//third_party/lz4:lz4.BUILD",
    )
