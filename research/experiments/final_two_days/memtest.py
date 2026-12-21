import sys, time, resource, zipfile, pandas as pd
def peak(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
def rss(): return int(open("/proc/self/statm").read().split()[1]) * 4096 / 1e9
z = sys.argv[1]; raw = zipfile.ZipFile(z).infolist()[0].file_size / 1e9; b = peak(); t = time.time(); d = pd.read_csv(z); print(f"raw {raw:.2f} GB | before {b:.2f} GB | read_csv peak {peak():.2f} GB in {time.time() - t:.0f}s | held afterwards {rss():.2f} GB | ratio {(peak() - b) / raw:.2f} | string size {d.curves.str.len().sum() / 1e9:.2f} G chars, longest well {d.curves.str.len().max() / 1e6:.0f} MB", flush=True)
