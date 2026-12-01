# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Anonymous listing and download of the WIS2 global cache bucket over HTTPS."""

import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

# Public bucket of the WIS2 global cache hosted on AWS; no credentials are needed.
BUCKET_URL = os.environ.get(
    "WIS2_CACHE_URL", "https://wis2globalcache.s3.amazonaws.com"
)
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
ATTEMPTS = 5


def list_page(prefix, delimiter=False, token=None):
    query = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
    if delimiter:
        query["delimiter"] = "/"
    if token:
        query["continuation-token"] = token
    url = f"{BUCKET_URL}/?{urllib.parse.urlencode(query)}"
    for attempt in range(ATTEMPTS):
        try:
            return ET.fromstring(urllib.request.urlopen(url, timeout=90).read())
        except Exception:
            if attempt == ATTEMPTS - 1:
                raise


def _pages(prefix, delimiter):
    token = None
    while True:
        page = list_page(prefix, delimiter, token)
        yield page
        if page.findtext("s:IsTruncated", namespaces=NS) != "true":
            return
        token = page.findtext("s:NextContinuationToken", namespaces=NS)


def _objects(page):
    return [
        (
            c.findtext("s:Key", namespaces=NS),
            c.findtext("s:Size", namespaces=NS),
            c.findtext("s:LastModified", namespaces=NS),
        )
        for c in page.findall("s:Contents", NS)
    ]


def list_objects(prefix):
    """Every (key, size, LastModified) below ``prefix``, as the strings S3 returns."""
    return [row for page in _pages(prefix, False) for row in _objects(page)]


def list_children(prefix):
    """Sub-prefixes one level below ``prefix`` and the number of objects directly in it."""
    children, objects = [], 0
    for page in _pages(prefix, True):
        children += [
            p.findtext("s:Prefix", namespaces=NS)
            for p in page.findall("s:CommonPrefixes", NS)
        ]
        objects += len(page.findall("s:Contents", NS))
    return children, objects


def fetch(key, attempts=4):
    """Object bytes, or None after ``attempts`` failed requests."""
    url = f"{BUCKET_URL}/{urllib.parse.quote(key)}"
    for _ in range(attempts):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except Exception:
            pass
    return None
