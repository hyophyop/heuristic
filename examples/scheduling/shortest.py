def solve(jobs):
    return sorted(range(len(jobs)), key=jobs.__getitem__)
