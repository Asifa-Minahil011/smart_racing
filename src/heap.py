"""Binary min-heap carried over from the original Person C draft.
push / pop: O(log n); peek: O(1); heapify: O(n).
Counters record comparisons and swaps for Experiment 4."""


class MinHeap:
    def __init__(self, less=None):
        self.a = []
        self.less = less if less is not None else (lambda x, y: x < y)
        self.comparisons = 0
        self.swaps = 0
        self.pushes = 0
        self.pops = 0

    def __len__(self):
        return len(self.a)

    def _lt(self, x, y):
        self.comparisons += 1
        return self.less(x, y)

    def peek(self):
        if not self.a:
            raise IndexError("peek from empty heap")
        return self.a[0]

    def push(self, item):
        self.pushes += 1
        a = self.a
        a.append(item)
        i = len(a) - 1
        while i > 0:                              # sift up
            parent = (i - 1) // 2
            if self._lt(a[i], a[parent]):
                a[i], a[parent] = a[parent], a[i]
                self.swaps += 1
                i = parent
            else:
                break

    def _sift_down(self, i):
        a, n = self.a, len(self.a)
        while True:
            l, r, s = 2 * i + 1, 2 * i + 2, i
            if l < n and self._lt(a[l], a[s]):
                s = l
            if r < n and self._lt(a[r], a[s]):
                s = r
            if s == i:
                return
            a[i], a[s] = a[s], a[i]
            self.swaps += 1
            i = s

    def pop(self):
        if not self.a:
            raise IndexError("pop from empty heap")
        self.pops += 1
        a = self.a
        top = a[0]
        last = a.pop()
        if a:
            a[0] = last
            self._sift_down(0)
        return top

    def replace_top(self, item):
        """Pop the minimum and push item in one sift (used by top-k)."""
        top = self.peek()
        self.a[0] = item
        self._sift_down(0)
        return top

    def heapify(self, items):
        """Build the heap from a list in O(n) (bottom-up)."""
        self.a = list(items)
        for i in range(len(self.a) // 2 - 1, -1, -1):
            self._sift_down(i)

    def ops(self):
        return {"comparisons": self.comparisons, "swaps": self.swaps,
                "pushes": self.pushes, "pops": self.pops}
