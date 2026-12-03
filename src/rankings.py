"""Championship order and the algorithms shared by gameplay and the Lab."""
import heapq
from dataclasses import dataclass

from src.counters import notify

POINTS = (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)


@dataclass
class Entry:
    racer_id: int
    name: str
    points: int = 0
    wins: int = 0
    positions: int = 0
    best_lap: float = float("inf")


def ranking_key(row):
    return -row.points, -row.wins, row.positions, row.best_lap, row.racer_id


class Ranked:
    def __init__(self, row, stats, observer, reverse=False):
        self.row = row
        self.key = ranking_key(row)
        self.stats = stats
        self.observer = observer
        self.reverse = reverse

    def __lt__(self, other):
        if self.stats is not None:
            self.stats["comparisons"] = self.stats.get("comparisons", 0) + 1
        notify(self.observer, "compare", left=self.row.racer_id, right=other.row.racer_id)
        return self.key > other.key if self.reverse else self.key < other.key


def merge_sort(rows, stats=None, observer=None):
    def sort(items):
        if len(items) < 2:
            return items
        mid = len(items) // 2
        left, right = sort(items[:mid]), sort(items[mid:])
        i = j = 0
        merged = []
        while i < len(left) and j < len(right):
            if right[j] < left[i]:
                merged.append(right[j])
                j += 1
            else:
                merged.append(left[i])
                i += 1
        return merged + left[i:] + right[j:]

    return [item.row for item in sort([Ranked(row, stats, observer) for row in rows])]


def quick_sort(rows, stats=None, observer=None):
    items = [Ranked(row, stats, observer) for row in rows]
    pending = [(0, len(items) - 1)]
    while pending:
        lo, hi = pending.pop()
        while lo < hi:
            pivot = items[(lo + hi) // 2]
            low = scan = lo
            high = hi
            while scan <= high:
                if items[scan] < pivot:
                    items[low], items[scan] = items[scan], items[low]
                    low += 1
                    scan += 1
                elif pivot < items[scan]:
                    items[scan], items[high] = items[high], items[scan]
                    high -= 1
                else:
                    scan += 1
            notify(observer, "partition", first=lo, last=hi, pivot=pivot.row.racer_id)
            if low - lo < hi - high:
                pending.append((high + 1, hi))
                hi = low - 1
            else:
                pending.append((lo, low - 1))
                lo = high + 1
    return [item.row for item in items]


def heap_sort(rows, stats=None, observer=None):
    items = [Ranked(row, stats, observer) for row in rows]

    def sift(root, end):
        while 2 * root + 1 < end:
            child = 2 * root + 1
            if child + 1 < end and items[child] < items[child + 1]:
                child += 1
            if not items[root] < items[child]:
                break
            items[root], items[child] = items[child], items[root]
            notify(observer, "swap", first=root, second=child)
            root = child

    for root in range(len(items) // 2 - 1, -1, -1):
        sift(root, len(items))
    for end in range(len(items) - 1, 0, -1):
        items[0], items[end] = items[end], items[0]
        notify(observer, "swap", first=0, second=end)
        sift(0, end)
    return [item.row for item in items]


def top_k(rows, k, stats=None, observer=None):
    """Keep the worst of the current winners at the root of a size-k heap."""
    if k <= 0:
        return []
    heap = []
    for row in rows:
        item = Ranked(row, stats, observer, reverse=True)
        if len(heap) < k:
            heapq.heappush(heap, item)
            notify(observer, "push", racer=row.racer_id)
        elif heap[0] < item:
            dropped = heapq.heapreplace(heap, item)
            notify(observer, "replace", added=row.racer_id, removed=dropped.row.racer_id)
    return [heapq.heappop(heap).row for _ in range(len(heap))][::-1]
