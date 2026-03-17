def build_automaton(pattern, alphabet=None):
    """
    Будує скінченний автомат для пошуку підрядка.
    
    Повертає таблицю переходів delta:
        delta[state][char] -> next_state
    """
    m = len(pattern)
    
    # Збираємо алфавіт з патерну якщо не передано
    if alphabet is None:
        alphabet = set(pattern)
    
    # Таблиця переходів: список словників
    delta = [{} for _ in range(m + 1)]
    
    for state in range(m + 1):
        for char in alphabet:
            # Знаходимо найдовший префікс патерну що є суфіксом pattern[:state] + char
            k = min(m, state + 1)
            while k > 0:
                if (pattern[:state] + char).endswith(pattern[:k]):
                    break
                k -= 1
            delta[state][char] = k
    
    return delta


def automaton_search(text, pattern):
    """
    Пошук pattern у text за допомогою КМП-автомата.
    Повертає список позицій входжень.
    """
    if not pattern or not text:
        return []
    
    alphabet = set(text) | set(pattern)
    delta = build_automaton(pattern, alphabet)
    
    m = len(pattern)
    state = 0
    positions = []
    
    for i, char in enumerate(text):
        state = delta[state].get(char, 0)
        if state == m:
            positions.append(i - m + 1)
    
    return positions