class HashTableChaining:

    def __init__(self, size=1000):
        self.size = size
        self.table = [[] for _ in range(size)]

    def hash(self, key):
        return hash(key) % self.size

    def insert(self, key):

        index = self.hash(key)

        if key not in self.table[index]:
            self.table[index].append(key)

    def search(self, key):

        index = self.hash(key)

        return key in self.table[index]
class HashTableLinear:

    def __init__(self, size=1000):
        self.size = size
        self.table = [None] * size

    def hash(self, key):
        return hash(key) % self.size

    def insert(self, key):

        index = self.hash(key)

        while self.table[index] is not None:

            index = (index + 1) % self.size

        self.table[index] = key

    def search(self, key):

        index = self.hash(key)

        start = index

        while self.table[index] is not None:

            if self.table[index] == key:
                return True

            index = (index + 1) % self.size

            if index == start:
                break

        return False
    
def hash_ngrams(ngrams_list, size=1000):

    table = HashTableChaining(size)

    for ngram in ngrams_list:

        table.insert(ngram)

    return table   