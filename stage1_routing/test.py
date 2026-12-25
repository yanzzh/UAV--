q = int(input())
on = set()
effective = 0
ignored = 0
for _ in range(q):
    op, x = input().split()
    x = int(x)
    if op == "ON":
        if x in on:
            ignored += 1
        else:
            on.add(x)
            effective += 1
    elif op == "OFF":
        if x in on:
            on.remove(x)
            effective += 1
        else:
            ignored += 1

    else:  # FLIP
        if x in on:
            on.remove(x)
        else:
            on.add(x)
        effective += 1

print(len(on), effective, ignored)