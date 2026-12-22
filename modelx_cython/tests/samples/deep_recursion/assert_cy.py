from DeepRecursion_nomx_cy import mx_model


space = mx_model.Space1

# Cold calls run on the default thread stack. Read the other phases and
# revisit older months after the retimed closing phase drains.
assert space.foo(100_000) == 100_000
assert space.closing(50_000) == 75_002.5
assert space.closing(100_000) == 150_002.0
assert space.stock(100_000) == 150_002.0
assert space.closing(0) == 2.5
assert space.seed(100_000) == 0.5
assert space.future(8) == 2
assert space.derived(8) == 3

for index in (-1, 100_001):
    try:
        space.closing(index)
    except IndexError:
        pass
    else:
        raise AssertionError(f"Accepted out-of-range index {index}")


class Override(type(space)):
    def stock(self, i):
        return 42.0

    def future(self, i):
        return 200


assert Override(mx_model).closing(0) == 42.5
assert Override(mx_model).derived(8) == 201

# A cold mixed-direction query would require 100,001 recursive frames.
assert space.reserve(0) == 100_001 * 50_002
assert space.reserve(99_999) == 200_003
assert space.capital(55_555) == 55_557
