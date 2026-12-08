import glob
import numpy as np

def read_file_values(file_path):
    res = []
    print(file_path)
    with open(file_path, "r", encoding="utf-8", errors="ignores") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            # last token should be the cos_sim value
            res.append(float(parts[-1]))
    return np.asarray(res, dtype=np.float32)



if __name__ == "__main__":
    paths = glob.glob("/mnt/sde1/xiaoqianruan/ZeroShape2/data/clip_similarity_results_bucket/*.txt")
    all_vals = []
    for path in paths:
        vals = read_file_values(path)
        if vals.size == 0:
            continue
        all_vals.append(vals)
        print(f"{path.split('/')[-1]}: n={vals.size}, avg={vals.mean():.6f}")

    if len(all_vals) == 0:
        print("No values found.")
    else:
        all_vals = np.concatenate(all_vals, axis=0)
        print(f"\nTOTAL n={all_vals.size}")
        print(f"OVERALL avg cos_sim={all_vals.mean():.6f}")