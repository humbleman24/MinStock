import concurrent.futures

def process(x):
    return x*x

with concurrent.futures.ProcessPoolExecutor() as executor:
    results = list(executor.map(process, [1,2,3]))
print(results)
