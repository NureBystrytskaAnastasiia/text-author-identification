import heapq
from collections import Counter


class Node:
    def __init__(self, char, freq):
        self.char = char
        self.freq = freq
        self.left = None
        self.right = None

    def __lt__(self, other):
        return self.freq < other.freq


def build_huffman_tree(text):

    frequency = Counter(text)

    heap = []

    for char, freq in frequency.items():
        heapq.heappush(heap, Node(char, freq))

    while len(heap) > 1:

        left = heapq.heappop(heap)
        right = heapq.heappop(heap)

        merged = Node(None, left.freq + right.freq)
        merged.left = left
        merged.right = right

        heapq.heappush(heap, merged)

    return heap[0]


def build_codes(node, prefix="", codebook=None):

    if codebook is None:
        codebook = {}

    if node.char is not None:
        codebook[node.char] = prefix

    else:
        build_codes(node.left, prefix + "0", codebook)
        build_codes(node.right, prefix + "1", codebook)

    return codebook


def huffman_compress(text):

    tree = build_huffman_tree(text)

    codes = build_codes(tree)

    encoded = ""

    for char in text:
        encoded += codes[char]

    return encoded, codes


def compression_ratio(original, encoded):

    original_bits = len(original) * 8
    compressed_bits = len(encoded)

    return compressed_bits / original_bits