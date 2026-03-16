def lsh(signatures, bands=5):

    rows = len(signatures[0]) // bands

    buckets = {}

    for doc_id, sig in enumerate(signatures):

        for band in range(bands):

            start = band * rows
            end = start + rows

            band_hash = hash(tuple(sig[start:end]))

            if band_hash not in buckets:
                buckets[band_hash] = []

            buckets[band_hash].append(doc_id)

    return buckets