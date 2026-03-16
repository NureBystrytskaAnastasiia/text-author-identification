def rabin_karp_search(text, pattern):

    d = 256
    q = 101

    m = len(pattern)
    n = len(text)

    p = 0
    t = 0
    h = 1

    for i in range(m-1):
        h = (h * d) % q

    for i in range(m):
        p = (d * p + ord(pattern[i])) % q
        t = (d * t + ord(text[i])) % q

    positions = []

    for i in range(n - m + 1):

        if p == t:

            if text[i:i+m] == pattern:
                positions.append(i)

        if i < n - m:

            t = (d * (t - ord(text[i]) * h) + ord(text[i+m])) % q

            if t < 0:
                t = t + q

    return positions