from DeepRecursion_nomx import mx_model

mx_model.Space1.foo(10)
mx_model.Space1.closing(10)
mx_model.Space1.derived(8)

# Warm the forward series before sampling the reverse recurrence.
for i in range(100_001):
    mx_model.Space1.capital(i)
mx_model.Space1.reserve(99_998)
