"""Compare rank-local GEMM partials and two AllReduce partitions on CPU."""


def matmul(a, b):
    columns = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in columns] for row in a]


def reduce_rows(partials, start, stop):
    return [
        [sum(local[m][n] for local in partials) for n in range(len(partials[0][m]))]
        for m in range(start, stop)
    ]


def main():
    # A is split along columns and B along rows. Each rank produces 2 x 2.
    a_by_rank = [[[1], [2]], [[5], [6]]]
    b_by_rank = [[[3, 4]], [[7, 8]]]
    partials = [matmul(a, b) for a, b in zip(a_by_rank, b_by_rank)]
    assert partials == [[[3, 4], [6, 8]], [[35, 40], [42, 48]]]

    rank_count = len(partials)
    m = len(partials[0])
    assert m % rank_count == 0
    rows_per_rank = m // rank_count

    # Simple AllReduce: every rank reduces the full output locally.
    simple_outputs = [reduce_rows(partials, 0, m) for _ in range(rank_count)]

    # Two-shot: each rank reduces its own rows, then sends them to all ranks.
    owned_rows = [
        reduce_rows(partials, rank * rows_per_rank, (rank + 1) * rows_per_rank)
        for rank in range(rank_count)
    ]
    two_shot_outputs = [
        [row for shard in owned_rows for row in shard] for _ in range(rank_count)
    ]

    dense_a = [a0 + a1 for a0, a1 in zip(*a_by_rank)]
    dense_b = [row for local_b in b_by_rank for row in local_b]
    expected = matmul(dense_a, dense_b)
    assert expected == [[38, 44], [48, 56]]
    assert simple_outputs == two_shot_outputs == [expected] * rank_count
    print(f"partials={partials} owned_rows={owned_rows} result_on_each_rank={expected}")


if __name__ == "__main__":
    main()
