def lz77_compress(text, window_size=255, lookahead_size=15):
    """
    Стиснення тексту алгоритмом LZ77.
    
    Повертає список токенів (offset, length, next_char).
    - offset: відстань назад у sliding window
    - length: довжина збігу
    - next_char: наступний символ після збігу
    """
    tokens = []
    pos = 0
    n = len(text)

    while pos < n:
        # Границі sliding window
        win_start = max(0, pos - window_size)
        window = text[win_start:pos]

        best_offset = 0
        best_length = 0

        # Шукаємо найдовший збіг у вікні
        lookahead = text[pos:pos + lookahead_size]

        for length in range(len(lookahead), 0, -1):
            substr = lookahead[:length]
            idx = window.rfind(substr)
            if idx != -1:
                best_offset = len(window) - idx
                best_length = length
                break

        if best_length > 0:
            next_char = text[pos + best_length] if pos + best_length < n else ''
            tokens.append((best_offset, best_length, next_char))
            pos += best_length + 1
        else:
            tokens.append((0, 0, text[pos]))
            pos += 1

    return tokens


def lz77_decompress(tokens):
    """
    Розпакування LZ77 токенів назад у текст.
    """
    result = []

    for offset, length, next_char in tokens:
        if length > 0:
            start = len(result) - offset
            for i in range(length):
                result.append(result[start + i])
        if next_char:
            result.append(next_char)

    return ''.join(result)


def compression_ratio_lz77(text):
    """
    Рахує коефіцієнт стиснення LZ77.
    Кожен токен (offset, length, char) займає фіксовано 3 байти умовно.
    """
    tokens = lz77_compress(text)
    original_bits = len(text) * 8
    # 1 байт offset + 1 байт length + 1 байт char = 3 байти = 24 біти на токен
    compressed_bits = len(tokens) * 24
    return compressed_bits / original_bits if original_bits > 0 else 1.0