import time as t
from contextlib import contextmanager

_times = dict()

@contextmanager
def time(name: str):
    start = t.perf_counter()
    yield
    end = t.perf_counter()
    duration = end - start
    if name in _times: _times[name] += duration
    else: _times[name] = duration

def get_time(name: str):
    """Return the total accumulated time for a given name."""
    return _times[name]

def reset(name: str):
    """Reset the stored times for a given name."""
    _times[name] = 0


if __name__ == '__main__':
    # Example with Fibonacci
    def fib1(n):
        if n <= 1: return n
        return fib1(n - 1) + fib1(n - 2)

    def fib2(n):
        a, b = 0, 1
        for _ in range(n): a, b = b, a + b
        return a

    for i in range(30):
        with time('fib1'):
            f1 = fib1(i)
        with time('fib2'):
            f2 = fib2(i)
    
    print(f'fib1: {get_time("fib1"):.6f} seconds')
    print(f'fib2: {get_time("fib2"):.6f} seconds')

