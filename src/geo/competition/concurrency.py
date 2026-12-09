"""Bounded I/O jobs: preserve input order, stop scheduling after a failure."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


def bounded_map(function, items, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    iterator = iter(enumerate(items))
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = {}

        def submit_next():
            item = next(iterator, None)
            if item is not None:
                index, value = item
                pending[executor.submit(function, value)] = index

        for _ in range(workers):
            submit_next()
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                # Resolve all completed jobs before scheduling anything else.
                for future in done:
                    results[pending.pop(future)] = future.result()
                for _ in done:
                    submit_next()
        except BaseException:
            for future in pending:
                future.cancel()
            # Running jobs finish and save checkpoints before the error propagates.
            raise
    return [results[index] for index in range(len(results))]
