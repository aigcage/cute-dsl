"""Check MLA page lookup and split-KV merge for one query and head on CPU."""

import math


def paged_rows(pages, page_table, start, stop):
    page_size = len(pages[0])
    for token in range(start, stop):
        logical_page, offset = divmod(token, page_size)
        yield pages[page_table[logical_page]][offset]


def tile_splits(length, tile_size, split_count):
    tile_count = (length + tile_size - 1) // tile_size
    tiles_per_split = (tile_count + split_count - 1) // split_count
    for split in range(split_count):
        start = min(length, split * tiles_per_split * tile_size)
        stop = min(length, (split + 1) * tiles_per_split * tile_size)
        yield start, stop


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def split_partial(query_latent, query_rope, rows, scale):
    if not rows:
        return (0.0,) * len(query_latent), -math.inf

    log2_scale = scale * math.log2(math.e)
    scores = [
        log2_scale * (dot(query_latent, latent) + dot(query_rope, rope))
        for latent, rope in rows
    ]
    maximum = max(scores)
    weights = [2.0 ** (score - maximum) for score in scores]
    total = sum(weights)
    output = tuple(
        sum(weight * latent[d] for weight, (latent, _) in zip(weights, rows)) / total
        for d in range(len(query_latent))
    )
    return output, maximum + math.log2(total)


def merge_partials(partials):
    maximum = max(lse for _, lse in partials)
    if maximum == -math.inf:
        return (0.0,) * len(partials[0][0]), maximum

    weights = [2.0 ** (lse - maximum) for _, lse in partials]
    total = sum(weights)
    output = tuple(
        sum(weight * partial[d] for weight, (partial, _) in zip(weights, partials)) / total
        for d in range(len(partials[0][0]))
    )
    return output, maximum + math.log2(total)


def main():
    # Each row in a physical page contains (latent vector, RoPE vector).
    pages = [
        [((1, 1), (1,)), ((-1, 3), (1,))],
        [((0, 2), (1,)), ((100, 100), (100,))],
        [((1, 2), (-1,)), ((0, 1), (1,))],
    ]
    page_table = [2, 0, 1]
    query_latent = (1, 0)
    query_rope = (1,)
    scale = math.log(2)
    length = 5

    expected_rows = [pages[2][0], pages[2][1], pages[0][0], pages[0][1], pages[1][0]]
    assert list(paged_rows(pages, page_table, 0, length)) == expected_rows
    assert list(tile_splits(length, 2, 2)) == [(0, 4), (4, 5)]

    for split_count in (1, 2, 4):
        partials = [
            split_partial(
                query_latent,
                query_rope,
                list(paged_rows(pages, page_table, start, stop)),
                scale,
            )
            for start, stop in tile_splits(length, 2, split_count)
        ]
        output, lse = merge_partials(partials)
        # Scores in base 2 are [0, 1, 2, 0, 1]. Weight sum = 10.
        assert all(math.isclose(got, want) for got, want in zip(output, (0.4, 1.5)))
        assert math.isclose(lse, math.log2(10))
        if split_count == 4:
            assert partials[-1][1] == -math.inf
        print(f"splits={split_count} O=({output[0]:.9g}, {output[1]:.9g}) LSE2={lse:.9f}")


if __name__ == "__main__":
    main()
