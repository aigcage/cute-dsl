"""Trace grouped work and the FP16 tensor views selected by each worker on CPU."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TensorView:
    base: int
    shape: tuple[int, int]
    stride: tuple[int, int]

    def address(self, row: int, column: int) -> int:
        assert 0 <= row < self.shape[0] and 0 <= column < self.shape[1]
        return self.base + 2 * (row * self.stride[0] + column * self.stride[1])


def main():
    bm, bn, bk = 128, 128, 64
    groups = (
        ((128, 256, 64), (0x10000000, 0x20000000, 0x30000000)),
        ((128, 384, 128), (0x40000000, 0x50000000, 0x60000000)),
    )
    work = []
    for group, ((m, n, k), _) in enumerate(groups):
        work.extend((group, m_tile, n_tile, k // bk)
                    for n_tile in range(n // bn) for m_tile in range(m // bm))

    traces = []
    for worker in range(2):
        trace = []
        last_group = None
        for work_id in range(worker, len(work), 2):
            group, m_tile, n_tile, k_tiles = work[work_id]
            changed = group != last_group
            if changed:
                (m, n, k), (a_base, b_base, c_base) = groups[group]
                a = TensorView(a_base, (m, k), (k, 1))
                b = TensorView(b_base, (n, k), (k, 1))
                c = TensorView(c_base, (m, n), (n, 1))
                last_group = group

            m_start, n_start = m_tile * bm, n_tile * bn
            a_starts = [a.address(m_start, stage * bk) for stage in range(k_tiles)]
            b_starts = [b.address(n_start, stage * bk) for stage in range(k_tiles)]
            c_start = c.address(m_start, n_start)
            print(
                f"worker {worker} work {work_id} group {group} "
                f"{'update' if changed else 'reuse'}: "
                f"A={list(map(hex, a_starts))}, B={list(map(hex, b_starts))}, "
                f"C={c_start:#x}"
            )
            trace.append((work_id, group, changed))
            if work_id == 3:
                assert a_starts == [0x40000000, 0x40000080]
                assert b_starts == [0x50008000, 0x50008080]
                assert c_start == 0x60000100
        traces.append(trace)

    assert traces == [[(0, 0, True), (2, 1, True), (4, 1, False)],
                      [(1, 0, True), (3, 1, True)]]
    print("PASS: group switches, descriptor reuse and work 3 addresses")


if __name__ == "__main__":
    main()
