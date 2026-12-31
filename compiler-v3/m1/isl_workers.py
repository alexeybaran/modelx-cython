"""Separate Python surfaces for the two ISL-generated Cython workers."""
import numpy as np


class _Bound:
    def __init__(self, runtime, image, directory, *, program_id):
        if image.program_id != program_id:
            raise ValueError("Unexpected program")
        self._ids, self._fields = runtime.read(directory)
        self._partition = runtime.partition
        for column in self._fields.values():
            column.flags.writeable = False

    @staticmethod
    def _check_width(workers):
        if type(workers) is not int or workers not in (1, 4):
            raise ValueError("Expected 1 or 4 workers")


class Queries(_Bound):
    """Only explicit time-query roots are admitted. Publish the batch atomically."""

    def __init__(self, runtime, image, directory, *, program_id):
        super().__init__(runtime, image, directory, program_id=program_id)
        self._rows = {i: r for r, i in enumerate(self._ids)}
        self._slots = {name: slot for slot, name in enumerate(image.root_names)}
        self._validate = image.validate
        self._pack = image.pack_requests

    def query(self, name, item, month):
        values, _ = self.batch([(name, item, month)])
        return float(values[0])

    def batch(self, requests, *, workers=1):
        self._check_width(workers)
        rows, slots, months = self._pack(requests, self._rows, self._slots)
        batch = self._validate(self._fields, rows, slots, months)

        def part(first, stop):
            return batch.run(first, stop, stats=True)

        pieces = self._partition(len(rows), workers, part)
        ranges = [dict(info, queries_completed=len(values), **stats)
                  for (values, stats), info in pieces]
        return np.concatenate([values for (values, _), _info in pieces]), ranges


class Reports(_Bound):
    """Publish just the selected ordered portfolio columns and the declared item sum."""

    def __init__(self, runtime, image, directory, *, program_id):
        super().__init__(runtime, image, directory, program_id=program_id)
        self.columns = tuple(image.quantity_names)
        self.sum_column = image.policy_column
        self._run = image.run

    def reports(self, *, workers=1):
        self._check_width(workers)

        def part(first, stop):
            return self._run(self._fields, first, stop)

        pieces = self._partition(len(self._ids), workers, part)
        total = pieces[0][0][0]
        for (partial, _, _), _info in pieces[1:]:
            total += partial
        if not np.isfinite(total).all():
            raise ValueError("Nonfinite portfolio output")
        sums = np.concatenate([s for (_, s, _), _info in pieces])
        lengths = np.concatenate([h for (_, _, h), _info in pieces])
        if not np.isfinite(sums).all():
            raise ValueError("Nonfinite item sum")
        ranges = [dict(info, policies_completed=len(h), month_calls=int(h.sum()))
                  for (_, _, h), info in pieces]
        return total, sums, dict(point_ids=self._ids.tolist(), policy_horizons=lengths.tolist(),
                                 quantity_names=self.columns, policy_column=self.sum_column,
                                 workers=workers, worker_ranges=ranges)
